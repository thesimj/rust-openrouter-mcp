use std::borrow::Cow;
use std::collections::BTreeMap;

use rmcp::{
    ErrorData, handler::server::wrapper::Parameters, model::CallToolResult, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::decision_gen;
use crate::openrouter::{DecisionQuestion, DecisionsBody, NoulCriteria};
use crate::server::provider::ProviderRoutingArgs;
use crate::server::result::{invalid_params_from, json_text_result};
use crate::server::schema::{de_lenient, scalarize_nullable};

use super::OpenRouterServer;

const NOUL_CRITERIA_SHAPE: &str =
    "noul criteria, when given, must be an object with exactly the keys \"true\" and \"false\"";

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Guidance(pub Value);

impl JsonSchema for Guidance {
    fn schema_name() -> Cow<'static, str> {
        "Guidance".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "anyOf": [
                {"type": "string"},
                {"type": "object", "additionalProperties": true},
                {"type": "array"}
            ]
        })
    }
}

impl<'de> Deserialize<'de> for Guidance {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        match Value::deserialize(d)? {
            v @ (Value::String(_) | Value::Object(_) | Value::Array(_)) => Ok(Guidance(v)),
            other => Err(D::Error::custom(format!(
                "expected a string, an object or an array, got {other}"
            ))),
        }
    }
}

/// `Null` means absent: `Option<Criteria>` would render a nullable `anyOf`, which clients reject.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Criteria(pub Value);

impl Default for Criteria {
    fn default() -> Self {
        Criteria(Value::Null)
    }
}

impl JsonSchema for Criteria {
    fn schema_name() -> Cow<'static, str> {
        "Criteria".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({
            "anyOf": [
                {"type": "object", "additionalProperties": true},
                {"type": "array"}
            ]
        })
    }
}

impl<'de> Deserialize<'de> for Criteria {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let parsed = match Value::deserialize(d)? {
            Value::Null => Value::Null,
            Value::String(s) if s.trim().is_empty() => Value::Null,
            Value::String(s) => serde_json::from_str(&s)
                .map_err(|e| D::Error::custom(format!("invalid JSON in criteria string: {e}")))?,
            other => other,
        };
        match parsed {
            Value::Null | Value::Object(_) | Value::Array(_) => Ok(Criteria(parsed)),
            other => Err(D::Error::custom(format!(
                "criteria must be an object or an array, got {other}"
            ))),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct QuestionArgs {
    /// "noul" (true/false), "choice" (one label), "score" (graded scale) or "box"
    /// (locate a target in an image in state).
    #[serde(rename = "type")]
    pub kind: String,
    /// What to decide, e.g. "Is the customer reporting a defect?"; for box, the
    /// target to find.
    pub instructions: Guidance,
    /// noul: optional {"true": ..., "false": ...} with both keys. choice: required
    /// {label: description or null}, up to 255 labels. score: required array of 2
    /// to 10 levels, lowest first. box: omit.
    #[serde(default)]
    pub criteria: Criteria,
}

impl QuestionArgs {
    fn into_question(self, name: &str) -> Result<DecisionQuestion, ErrorData> {
        let invalid =
            |msg: String| ErrorData::invalid_params(format!("questions[{name:?}]: {msg}"), None);
        let kind = self.kind.trim().to_ascii_lowercase();
        let instructions = self.instructions.0;
        match kind.as_str() {
            "noul" => {
                let criteria = match self.criteria.0 {
                    Value::Null => None,
                    Value::Object(mut m) => {
                        let taken = (m.remove("true"), m.remove("false"));
                        match taken {
                            (Some(when_true), Some(when_false)) if m.is_empty() => {
                                Some(NoulCriteria {
                                    when_true,
                                    when_false,
                                })
                            }
                            _ => return Err(invalid(NOUL_CRITERIA_SHAPE.into())),
                        }
                    }
                    _ => return Err(invalid(NOUL_CRITERIA_SHAPE.into())),
                };
                Ok(DecisionQuestion::Noul {
                    instructions,
                    criteria,
                })
            }
            "choice" => match self.criteria.0 {
                Value::Object(m) => Ok(DecisionQuestion::Choice {
                    instructions,
                    criteria: m.into_iter().collect::<BTreeMap<_, _>>(),
                }),
                _ => Err(invalid(
                    "choice requires criteria: an object mapping each label to its description \
                     (or null)"
                        .into(),
                )),
            },
            "score" => match self.criteria.0 {
                Value::Array(levels) => Ok(DecisionQuestion::Score {
                    instructions,
                    criteria: levels,
                }),
                _ => Err(invalid(
                    "score requires criteria: an array of levels, lowest first".into(),
                )),
            },
            "box" => match self.criteria.0 {
                Value::Null => Ok(DecisionQuestion::Box { instructions }),
                _ => Err(invalid(
                    "box takes no criteria: `instructions` describes the target to find".into(),
                )),
            },
            other => Err(invalid(format!(
                "type must be one of \"noul\", \"choice\", \"score\", \"box\" (got {other:?})"
            ))),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct MakeDecisionsArgs {
    /// Decisions model id, e.g. "typesafe/jev-1.14" (box needs 1.14 or later), or
    /// the alias "~typesafe/jev-latest" (the tilde is required).
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// What to judge: a string, a JSON object (not JSON text) or an array. Images
    /// go in an array as {"type": "image_url", "image_url": {"url":
    /// "data:image/png;base64,..."}} parts; a box question needs one.
    pub state: Guidance,
    /// Questions keyed by names you choose (the model never sees them); each
    /// answer comes back under its name.
    #[serde(deserialize_with = "de_lenient")]
    pub questions: BTreeMap<String, QuestionArgs>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

#[tool_router(router = decisions_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Ask a decisions model (TypeSafe Jev) typed questions about a `state` and \
        get calibrated probabilities, not text. Synchronous and fast (~250 ms): use it for \
        routing, classification, triage or checking another model's answer. These models \
        cannot be used with chat_completion. Find models: list_models \
        output_modalities=decisions (not in the default list). Answer per question type: \
        noul {noul: P(true), confidence}; choice {choice, confidence, probabilities: {label: p}}; score \
        {score: float over level indexes, confidence, legend: {index: level}, probabilities: \
        {index: p}}; box {box: {top, bottom, left, right} as fractions of image height and \
        width, confidence}; {type: \"refusal\"} when the model declines one question. \
        Example: {\"state\": {\"ticket\": \"Blank page after Pay\"}, \
        \"questions\": {\"is_bug\": {\"type\": \"noul\", \"instructions\": \"Is this a software \
        defect?\"}, \"team\": {\"type\": \"choice\", \"instructions\": \"Which team owns it?\", \
        \"criteria\": {\"payments\": \"Billing\", \"frontend\": \"UI\"}}, \"urgency\": {\"type\": \
        \"score\", \"instructions\": \"How urgent?\", \"criteria\": [\"Can wait\", \"This week\", \
        \"Blocking now\"]}}}. Returns JSON: model, id, provider, answers {name: answer}, usage \
        {input_tokens, output_tokens, cost}, generation_id. Billed on input tokens only.",
        annotations(
            title = "Make Decisions",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    pub(crate) async fn make_decisions(
        &self,
        Parameters(args): Parameters<MakeDecisionsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let questions = args
            .questions
            .into_iter()
            .map(|(name, q)| q.into_question(&name).map(|q| (name, q)))
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let body = DecisionsBody {
            model: args.model,
            state: args.state.0,
            questions,
            provider: args.provider.into_routing()?,
        };
        decision_gen::validate(&body).map_err(|e| invalid_params_from(&e))?;

        let outcome = decision_gen::decide(&self.client, &body).await;
        self.finish_text_call(
            &body.model,
            outcome,
            |r| r.cost,
            |r| json_text_result(&r.to_json()),
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::schema::schema_json;
    use crate::server::test_support::{server_for, tool_result_json};
    use rmcp::model::ErrorCode;
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn args(v: Value) -> Parameters<MakeDecisionsArgs> {
        Parameters(serde_json::from_value(v).unwrap())
    }

    fn triage() -> Value {
        json!({
            "model": "typesafe/jev-1.13",
            "state": {"customer_tier": "enterprise", "ticket": "Blank screen after Pay."},
            "questions": {
                "is_bug": {
                    "type": "noul",
                    "instructions": "Is the customer reporting a software defect?",
                    "criteria": {
                        "true": "The customer describes broken or unexpected product behavior.",
                        "false": "The customer is asking a question or requesting a feature."
                    }
                },
                "team": {
                    "type": "choice",
                    "instructions": "Which team should own this ticket?",
                    "criteria": {"payments": "Checkout or billing.", "frontend": null}
                },
                "urgency": {
                    "type": "score",
                    "instructions": "How urgent is this ticket?",
                    "criteria": ["Can wait", "This week", "Blocking revenue now"]
                }
            },
            "provider": {"order": ["typesafe"]}
        })
    }

    #[tokio::test]
    async fn make_decisions_forwards_the_body_and_returns_typed_answers() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/alpha/decisions"))
            .and(body_partial_json(json!({
                "model": "typesafe/jev-1.13",
                "state": {"customer_tier": "enterprise", "ticket": "Blank screen after Pay."},
                "questions": {
                    "is_bug": {
                        "type": "noul",
                        "instructions": "Is the customer reporting a software defect?",
                        "criteria": {
                            "true": "The customer describes broken or unexpected product behavior.",
                            "false": "The customer is asking a question or requesting a feature."
                        }
                    },
                    "team": {
                        "type": "choice",
                        "instructions": "Which team should own this ticket?",
                        "criteria": {"payments": "Checkout or billing.", "frontend": null}
                    },
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this ticket?",
                        "criteria": ["Can wait", "This week", "Blocking revenue now"]
                    }
                },
                "provider": {"order": ["typesafe"]}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-dec-header")
                    .set_body_json(json!({
                        "id": "gen-dec",
                        "model": "typesafe/jev-1.13-20260917",
                        "provider": "TypeSafe",
                        "answers": {
                            "is_bug": {"type": "noul", "noul": 0.96},
                            "team": {"type": "choice", "choice": "payments", "confidence": 0.75,
                                     "probabilities": {"payments": 0.84, "frontend": 0.16}},
                            "urgency": {"type": "score", "score": 1.99, "confidence": 0.99,
                                        "legend": {"0": "Can wait", "1": "This week", "2": "Blocking revenue now"},
                                        "probabilities": {"0": 0.0, "1": 0.01, "2": 0.99}}
                        },
                        "usage": {"input_tokens": 476, "output_tokens": 70, "cost": 0.000019992}
                    })),
            )
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server.make_decisions(args(triage())).await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["model"], "typesafe/jev-1.13-20260917");
        assert_eq!(v["id"], "gen-dec");
        assert_eq!(v["provider"], "TypeSafe");
        assert_eq!(
            v["answers"]["is_bug"],
            json!({"type": "noul", "noul": 0.96})
        );
        assert_eq!(v["answers"]["team"]["choice"], "payments");
        assert_eq!(v["answers"]["team"]["probabilities"]["payments"], 0.84);
        assert_eq!(v["answers"]["urgency"]["score"], 1.99);
        assert_eq!(
            v["answers"]["urgency"]["legend"]["2"],
            "Blocking revenue now"
        );
        assert_eq!(
            v["usage"],
            json!({"input_tokens": 476, "output_tokens": 70, "cost": 0.000019992})
        );
        assert_eq!(v["generation_id"], "gen-dec-header");

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["text_generations"], 1);
        assert_eq!(stats["actual_cost_usd"], 0.00002);
        assert_eq!(stats["unknown_cost_count"], 0);
        assert_eq!(stats["by_model"]["typesafe/jev-1.13"]["requests"], 1);
    }

    #[tokio::test]
    async fn make_decisions_forwards_coerced_arguments_and_returns_the_answers() {
        let image_state = json!([
            "Product photo from the listing:",
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        ]);
        let cases = [
            (
                "stringified questions and criteria, string state kept, no provider",
                json!({
                    "model": "m",
                    "state": "{\"looks\": \"like json\"}",
                    "questions": "{\"q\": {\"type\": \"Choice\", \"instructions\": \"Pick\", \
                                  \"criteria\": \"{\\\"a\\\": \\\"A\\\", \\\"b\\\": \\\"B\\\"}\"}}"
                }),
                json!({
                    "state": "{\"looks\": \"like json\"}",
                    "questions": {"q": {"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": "B"}}}
                }),
                json!({"q": {"type": "choice", "choice": "a"}}),
            ),
            (
                "provider options",
                json!({
                    "model": "typesafe/jev-1.14",
                    "state": "text",
                    "questions": {"q": {"type": "noul", "instructions": "Is it?"}},
                    "provider": {"only": ["typesafe"], "options": {"typesafe": {"k": 1}}}
                }),
                json!({
                    "provider": {"only": ["typesafe"], "options": {"typesafe": {"k": 1}}}
                }),
                json!({"q": {"type": "noul", "noul": 0.5}}),
            ),
            (
                "box question about an image state",
                json!({
                    "model": "typesafe/jev-1.14",
                    "state": image_state,
                    "questions": {
                        "product": {"type": "Box", "instructions": "the product in the listing photo"}
                    }
                }),
                json!({
                    "state": image_state,
                    "questions": {
                        "product": {"type": "box", "instructions": "the product in the listing photo"}
                    }
                }),
                json!({
                    "product": {
                        "type": "box",
                        "box": {"top": 0.49, "bottom": 0.89, "left": 0.58, "right": 0.96},
                        "confidence": 0.93
                    }
                }),
            ),
        ];
        for (case, input, want_sent, answers) in cases {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/api/alpha/decisions"))
                .and(body_partial_json(&want_sent))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "model": "m",
                    "answers": answers,
                    "usage": {"input_tokens": 3, "output_tokens": 1}
                })))
                .mount(&mock)
                .await;
            let res = server_for(mock.uri())
                .make_decisions(args(input))
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let v = tool_result_json(&res);
            assert_eq!(v["answers"], answers, "{case}");
            assert!(v["usage"]["cost"].is_null(), "{case}: {v}");
            let sent: Value =
                serde_json::from_slice(&mock.received_requests().await.unwrap()[0].body).unwrap();
            assert_eq!(
                sent.get("provider"),
                want_sent.get("provider"),
                "{case}: {sent}"
            );
        }
    }

    #[tokio::test]
    async fn make_decisions_rejects_bad_shapes_before_any_call() {
        let mock = MockServer::start().await;
        let server = server_for(mock.uri());
        let call = |questions: Value| {
            server.make_decisions(args(json!({
                "model": "m", "state": "text", "questions": questions
            })))
        };

        let cases: [(Value, &str); 9] = [
            (json!({}), "at least one question"),
            (
                json!({"q": {"type": "maybe", "instructions": "x"}}),
                "\"noul\", \"choice\", \"score\", \"box\"",
            ),
            (
                json!({"q": {"type": "box", "instructions": "x", "criteria": ["a", "b"]}}),
                "box takes no criteria",
            ),
            (
                json!({"q": {"type": "box", "instructions": " "}}),
                "instructions must not be blank",
            ),
            (
                json!({"q": {"type": "noul", "instructions": "x", "criteria": {"yes": "y"}}}),
                "exactly the keys \"true\" and \"false\"",
            ),
            (
                json!({"q": {"type": "choice", "instructions": "x"}}),
                "choice requires criteria",
            ),
            (
                json!({"q": {"type": "score", "instructions": "x", "criteria": {"a": 1}}}),
                "score requires criteria",
            ),
            (
                json!({"q": {"type": "score", "instructions": "x", "criteria": ["one"]}}),
                "at least two levels",
            ),
            (
                json!({"q": {"type": "noul", "instructions": "  "}}),
                "instructions must not be blank",
            ),
        ];
        for (questions, needle) in cases {
            let err = call(questions.clone()).await.unwrap_err();
            assert_eq!(err.code, ErrorCode::INVALID_PARAMS, "{questions}");
            assert!(err.message.contains(needle), "{questions}: {}", err.message);
            assert!(
                err.message.contains("questions[\"q\"]") || needle.contains("at least one"),
                "{}",
                err.message
            );
        }

        let err = server
            .make_decisions(args(json!({
                "model": "m", "state": "  ", "questions": {"q": {"type": "noul", "instructions": "x"}}
            })))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::INVALID_PARAMS);
        assert!(err.message.contains("state"), "{}", err.message);

        let err = server
            .make_decisions(args(json!({
                "model": "m", "state": "text",
                "questions": {"q": {"type": "noul", "instructions": "x"}},
                "provider": {"sort": "cheapest"}
            })))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::INVALID_PARAMS);
        assert!(err.message.contains("sort"), "{}", err.message);

        assert_eq!(mock.received_requests().await.unwrap().len(), 0);
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 0);
    }

    #[test]
    fn guidance_and_criteria_reject_scalars() {
        let err = serde_json::from_value::<MakeDecisionsArgs>(json!({
            "model": "m", "state": 42, "questions": {}
        }))
        .unwrap_err();
        assert!(
            err.to_string().contains("string, an object or an array"),
            "{err}"
        );

        let err = serde_json::from_value::<QuestionArgs>(json!({
            "type": "score", "instructions": "x", "criteria": "not json"
        }))
        .unwrap_err();
        assert!(
            err.to_string().contains("invalid JSON in criteria"),
            "{err}"
        );

        let err = serde_json::from_value::<QuestionArgs>(json!({
            "type": "score", "instructions": "x", "criteria": 7
        }))
        .unwrap_err();
        assert!(err.to_string().contains("object or an array"), "{err}");

        for criteria in [json!(null), json!("  ")] {
            let q: QuestionArgs = serde_json::from_value(json!({
                "type": "noul", "instructions": "x", "criteria": criteria
            }))
            .unwrap();
            assert!(q.criteria.0.is_null());
        }
        let q: QuestionArgs =
            serde_json::from_value(json!({"type": "noul", "instructions": "x"})).unwrap();
        assert!(q.criteria.0.is_null());
    }

    #[tokio::test]
    async fn make_decisions_surfaces_upstream_errors_and_counts_the_failure() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/alpha/decisions"))
            .respond_with(ResponseTemplate::new(402).set_body_string("insufficient credits"))
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let err = server.make_decisions(args(triage())).await.unwrap_err();
        assert_eq!(err.code, ErrorCode::INTERNAL_ERROR);
        assert!(err.message.contains("402"), "got: {}", err.message);
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 1);
        assert_eq!(stats["requests_failed"], 1);
    }

    #[test]
    fn schema_requires_state_and_questions_and_carries_typed_unions() {
        let schema = schema_json::<MakeDecisionsArgs>();
        let required: Vec<&str> = schema["required"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        for name in ["model", "state", "questions"] {
            assert!(required.contains(&name), "{required:?}");
        }
        assert!(!required.contains(&"provider"), "{required:?}");
        assert_eq!(
            schema["properties"]["state"]["$ref"],
            json!("#/$defs/Guidance")
        );
        assert_eq!(
            schema["$defs"]["Guidance"]["anyOf"],
            json!([
                {"type": "string"},
                {"type": "object", "additionalProperties": true},
                {"type": "array"}
            ])
        );
        assert_eq!(
            schema["properties"]["questions"]["additionalProperties"]["$ref"],
            json!("#/$defs/QuestionArgs")
        );
        let question = &schema["$defs"]["QuestionArgs"];
        let q_required = question["required"].as_array().unwrap();
        assert!(q_required.contains(&json!("type")), "{q_required:?}");
        assert!(
            q_required.contains(&json!("instructions")),
            "{q_required:?}"
        );
        assert!(!q_required.contains(&json!("criteria")), "{q_required:?}");
        assert_eq!(
            question["properties"]["criteria"]["$ref"],
            json!("#/$defs/Criteria")
        );
        assert!(question["properties"]["criteria"].get("default").is_none());
        assert_eq!(
            schema["$defs"]["Criteria"]["anyOf"],
            json!([{"type": "object", "additionalProperties": true}, {"type": "array"}])
        );
    }
}
