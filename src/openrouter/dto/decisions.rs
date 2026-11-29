use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::provider::ProviderRouting;

#[derive(Debug, Serialize)]
pub struct DecisionsBody {
    pub model: String,
    pub state: Value,
    pub questions: BTreeMap<String, DecisionQuestion>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderRouting>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionQuestion {
    Noul {
        instructions: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        instructions: Value,
        criteria: BTreeMap<String, Value>,
    },
    Score {
        instructions: Value,
        criteria: Vec<Value>,
    },
    Box {
        instructions: Value,
    },
}

/// OpenRouter requires both keys when noul criteria are given.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NoulCriteria {
    #[serde(rename = "true")]
    pub when_true: Value,
    #[serde(rename = "false")]
    pub when_false: Value,
}

#[derive(Debug, Deserialize)]
pub struct DecisionsResponse {
    pub id: Option<String>,
    pub model: Option<String>,
    pub provider: Option<String>,
    #[serde(default)]
    pub answers: BTreeMap<String, DecisionAnswer>,
    pub usage: Option<DecisionsUsage>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum DecisionAnswer {
    Noul {
        noul: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
    },
    Choice {
        choice: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        probabilities: Option<BTreeMap<String, f64>>,
    },
    Score {
        score: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        legend: Option<BTreeMap<String, Value>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        probabilities: Option<BTreeMap<String, f64>>,
    },
    Box {
        #[serde(rename = "box")]
        edges: BoxEdges,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
    },
    Refusal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxEdges {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

#[derive(Debug, Default, Deserialize)]
pub struct DecisionsUsage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cost: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::ProviderRouting;
    use serde_json::json;

    pub(crate) fn spec_request() -> Value {
        json!({
            "model": "typesafe/jev-1.13",
            "questions": {
                "is_bug": {
                    "criteria": {
                        "false": "The customer is asking a question or requesting a feature.",
                        "true": "The customer describes broken or unexpected product behavior."
                    },
                    "instructions": "Is the customer reporting a software defect?",
                    "type": "noul"
                },
                "team": {
                    "criteria": {
                        "account": "Login, permissions, or profile issues.",
                        "frontend": "Rendering, layout, or browser compatibility issues.",
                        "payments": "Checkout, billing, or payment processing issues."
                    },
                    "instructions": "Which team should own this ticket?",
                    "type": "choice"
                },
                "urgency": {
                    "criteria": [
                        "Can wait for the next release",
                        "Should be fixed this week",
                        "Blocking revenue right now"
                    ],
                    "instructions": "How urgent is this ticket?",
                    "type": "score"
                }
            },
            "state": {
                "customer_tier": "enterprise",
                "ticket": "My checkout page shows a blank screen after I click Pay. I have tried two browsers."
            }
        })
    }

    pub(crate) fn spec_response() -> Value {
        json!({
            "answers": {
                "is_bug": { "noul": 0.96, "type": "noul" },
                "team": {
                    "choice": "payments",
                    "confidence": 0.75,
                    "probabilities": { "account": 0, "frontend": 0.16, "payments": 0.84 },
                    "type": "choice"
                },
                "urgency": {
                    "confidence": 0.99,
                    "legend": {
                        "0": "Can wait for the next release",
                        "1": "Should be fixed this week",
                        "2": "Blocking revenue right now"
                    },
                    "probabilities": { "0": 0, "1": 0.01, "2": 0.99 },
                    "score": 1.99,
                    "type": "score"
                }
            },
            "id": "gen-dec-1789738314-X5e5eKGQdvR9rblyX250",
            "model": "typesafe/jev-1.13-20260917",
            "provider": "TypeSafe",
            "usage": { "cost": 0.000019992, "input_tokens": 476, "output_tokens": 70 }
        })
    }

    #[test]
    fn request_matches_the_documented_wire_shape() {
        let mut questions = BTreeMap::new();
        questions.insert(
            "is_bug".to_string(),
            DecisionQuestion::Noul {
                instructions: json!("Is the customer reporting a software defect?"),
                criteria: Some(NoulCriteria {
                    when_true: json!(
                        "The customer describes broken or unexpected product behavior."
                    ),
                    when_false: json!("The customer is asking a question or requesting a feature."),
                }),
            },
        );
        questions.insert(
            "team".to_string(),
            DecisionQuestion::Choice {
                instructions: json!("Which team should own this ticket?"),
                criteria: [
                    ("account", "Login, permissions, or profile issues."),
                    (
                        "frontend",
                        "Rendering, layout, or browser compatibility issues.",
                    ),
                    (
                        "payments",
                        "Checkout, billing, or payment processing issues.",
                    ),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_string(), json!(v)))
                .collect(),
            },
        );
        questions.insert(
            "urgency".to_string(),
            DecisionQuestion::Score {
                instructions: json!("How urgent is this ticket?"),
                criteria: vec![
                    json!("Can wait for the next release"),
                    json!("Should be fixed this week"),
                    json!("Blocking revenue right now"),
                ],
            },
        );
        let body = DecisionsBody {
            model: "typesafe/jev-1.13".into(),
            state: spec_request()["state"].clone(),
            questions: questions.clone(),
            provider: None,
        };
        assert_eq!(serde_json::to_value(&body).unwrap(), spec_request());

        let parsed: BTreeMap<String, DecisionQuestion> =
            serde_json::from_value(spec_request()["questions"].clone()).unwrap();
        assert_eq!(parsed, questions);

        let routed = DecisionsBody {
            provider: Some(ProviderRouting {
                order: vec!["typesafe".into()],
                ..Default::default()
            }),
            ..body
        };
        assert_eq!(
            serde_json::to_value(&routed).unwrap()["provider"],
            json!({"order": ["typesafe"]})
        );
    }

    #[test]
    fn questions_round_trip_their_wire_shape() {
        let cases = [
            (
                "box",
                DecisionQuestion::Box {
                    instructions: json!("the product in the listing photo"),
                },
                json!({"type": "box", "instructions": "the product in the listing photo"}),
            ),
            (
                "structured instructions without criteria",
                DecisionQuestion::Noul {
                    instructions: json!({"what": "Is it spam?", "examples": ["buy now"]}),
                    criteria: None,
                },
                json!({"type": "noul", "instructions": {"what": "Is it spam?", "examples": ["buy now"]}}),
            ),
            (
                "choice with a null criterion",
                DecisionQuestion::Choice {
                    instructions: json!("Pick"),
                    criteria: [
                        ("a".to_string(), json!("A")),
                        ("b".to_string(), Value::Null),
                    ]
                    .into_iter()
                    .collect(),
                },
                json!({"type": "choice", "instructions": "Pick", "criteria": {"a": "A", "b": null}}),
            ),
        ];
        for (case, question, wire) in cases {
            assert_eq!(serde_json::to_value(&question).unwrap(), wire, "{case}");
            assert_eq!(
                serde_json::from_value::<DecisionQuestion>(wire).unwrap(),
                question,
                "{case}"
            );
        }
    }

    #[test]
    fn response_parses_the_documented_example() {
        let r: DecisionsResponse = serde_json::from_value(spec_response()).unwrap();
        assert_eq!(
            r.id.as_deref(),
            Some("gen-dec-1789738314-X5e5eKGQdvR9rblyX250")
        );
        assert_eq!(r.model.as_deref(), Some("typesafe/jev-1.13-20260917"));
        assert_eq!(r.provider.as_deref(), Some("TypeSafe"));
        assert_eq!(
            r.answers["is_bug"],
            DecisionAnswer::Noul {
                noul: 0.96,
                confidence: None
            }
        );
        match &r.answers["team"] {
            DecisionAnswer::Choice {
                choice,
                confidence,
                probabilities,
            } => {
                assert_eq!(choice, "payments");
                assert_eq!(*confidence, Some(0.75));
                assert_eq!(probabilities.as_ref().unwrap()["account"], 0.0);
                assert_eq!(probabilities.as_ref().unwrap()["payments"], 0.84);
            }
            other => panic!("expected choice, got {other:?}"),
        }
        match &r.answers["urgency"] {
            DecisionAnswer::Score {
                score,
                confidence,
                legend,
                probabilities,
            } => {
                assert_eq!(*score, 1.99);
                assert_eq!(*confidence, Some(0.99));
                assert_eq!(legend.as_ref().unwrap()["2"], "Blocking revenue right now");
                assert_eq!(probabilities.as_ref().unwrap()["2"], 0.99);
            }
            other => panic!("expected score, got {other:?}"),
        }
        let usage = r.usage.unwrap();
        assert_eq!(usage.input_tokens, Some(476));
        assert_eq!(usage.output_tokens, Some(70));
        assert_eq!(usage.cost, Some(0.000019992));

        assert_eq!(
            serde_json::to_value(&r.answers["team"]).unwrap(),
            json!({
                "type": "choice",
                "choice": "payments",
                "confidence": 0.75,
                "probabilities": {"account": 0.0, "frontend": 0.16, "payments": 0.84}
            })
        );
    }

    #[test]
    fn response_answers_round_trip_refusal_noul_confidence_box_and_bare_choice() {
        let answers = json!({
            "declined": {"type": "refusal"},
            "is_bug": {"type": "noul", "noul": 0.9, "confidence": 0.8},
            "product": {
                "type": "box",
                "box": {"top": 0.49, "bottom": 0.89, "left": 0.58, "right": 0.96},
                "confidence": 0.93
            },
            "ok": {"type": "choice", "choice": "yes"}
        });
        let r: DecisionsResponse =
            serde_json::from_value(json!({"model": "typesafe/jev-1.14", "answers": answers}))
                .unwrap();
        assert_eq!(serde_json::to_value(&r.answers).unwrap(), answers);
        assert_eq!(
            r.answers["product"],
            DecisionAnswer::Box {
                edges: BoxEdges {
                    top: 0.49,
                    bottom: 0.89,
                    left: 0.58,
                    right: 0.96
                },
                confidence: Some(0.93),
            }
        );
        assert_eq!(
            r.answers["ok"],
            DecisionAnswer::Choice {
                choice: "yes".into(),
                confidence: None,
                probabilities: None
            }
        );
        assert!(r.usage.is_none());
        assert!(r.id.is_none());
    }
}
