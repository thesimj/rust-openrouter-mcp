use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::collections::BTreeMap;

use crate::openrouter::{DecisionAnswer, DecisionQuestion, DecisionsBody, OpenRouterClient};

#[derive(Debug)]
pub struct DecideResult {
    pub model: String,
    pub id: Option<String>,
    pub provider: Option<String>,
    pub answers: BTreeMap<String, DecisionAnswer>,
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
}

impl DecideResult {
    pub fn to_json(&self) -> Value {
        json!({
            "model": self.model,
            "id": self.id,
            "provider": self.provider,
            "answers": self.answers,
            "usage": {
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cost": self.cost,
            },
            "generation_id": self.generation_id,
        })
    }
}

pub fn validate(body: &DecisionsBody) -> Result<()> {
    check_state(&body.state)?;
    if body.questions.is_empty() {
        bail!("questions must contain at least one question");
    }
    for (name, question) in &body.questions {
        if name.trim().is_empty() {
            bail!("every question needs a non-blank name (key)");
        }
        check_question(name, question)?;
    }
    Ok(())
}

fn check_state(state: &Value) -> Result<()> {
    check_guidance("state", state)?;
    match state {
        Value::Object(m) if m.is_empty() => bail!("state must not be an empty object"),
        Value::Array(a) if a.is_empty() => bail!("state must not be an empty array"),
        _ => Ok(()),
    }
}

fn check_guidance(what: &str, guidance: &Value) -> Result<()> {
    match guidance {
        Value::String(s) if s.trim().is_empty() => bail!("{what} must not be blank"),
        Value::String(_) | Value::Object(_) | Value::Array(_) => Ok(()),
        other => bail!("{what} must be a string, an object or an array, got {other}"),
    }
}

fn check_question(name: &str, question: &DecisionQuestion) -> Result<()> {
    let field = |f: &str| format!("questions[{name:?}].{f}");
    match question {
        DecisionQuestion::Noul {
            instructions,
            criteria,
        } => {
            check_guidance(&field("instructions"), instructions)?;
            if let Some(c) = criteria {
                check_guidance(&field("criteria.true"), &c.when_true)?;
                check_guidance(&field("criteria.false"), &c.when_false)?;
            }
        }
        DecisionQuestion::Choice {
            instructions,
            criteria,
        } => {
            check_guidance(&field("instructions"), instructions)?;
            if criteria.is_empty() {
                bail!(
                    "{} must map at least one label to its description",
                    field("criteria")
                );
            }
            for (label, guidance) in criteria {
                if label.trim().is_empty() {
                    bail!("{} has a blank label", field("criteria"));
                }
                if !guidance.is_null() {
                    check_guidance(&field(&format!("criteria[{label:?}]")), guidance)?;
                }
            }
        }
        DecisionQuestion::Score {
            instructions,
            criteria,
        } => {
            check_guidance(&field("instructions"), instructions)?;
            if criteria.len() < 2 {
                bail!(
                    "{} must list at least two levels, lowest first",
                    field("criteria")
                );
            }
            for (i, guidance) in criteria.iter().enumerate() {
                check_guidance(&field(&format!("criteria[{i}]")), guidance)?;
            }
        }
        DecisionQuestion::Box { instructions } => {
            check_guidance(&field("instructions"), instructions)?;
        }
    }
    Ok(())
}

pub async fn decide(client: &OpenRouterClient, body: &DecisionsBody) -> Result<DecideResult> {
    let (reply, generation_id) = client.decisions(body).await?;
    let usage = reply.usage.unwrap_or_default();
    let receipt = crate::billing::Receipt {
        cost: usage.cost,
        generation_id: generation_id.clone(),
    };
    if reply.answers.is_empty() {
        return Err(receipt.attach(anyhow::anyhow!("model returned no answers")));
    }
    Ok(DecideResult {
        model: reply.model.unwrap_or_else(|| body.model.clone()),
        id: reply.id,
        provider: reply.provider,
        answers: reply.answers,
        input_tokens: usage.input_tokens,
        output_tokens: usage.output_tokens,
        cost: usage.cost,
        generation_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::{NoulCriteria, OpenRouterClient};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn noul(instructions: &str) -> DecisionQuestion {
        DecisionQuestion::Noul {
            instructions: json!(instructions),
            criteria: None,
        }
    }

    fn choice(labels: &[(&str, Value)]) -> DecisionQuestion {
        DecisionQuestion::Choice {
            instructions: json!("Which one?"),
            criteria: labels
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
        }
    }

    fn score(levels: &[&str]) -> DecisionQuestion {
        DecisionQuestion::Score {
            instructions: json!("How much?"),
            criteria: levels.iter().map(|l| json!(l)).collect(),
        }
    }

    fn request(questions: &[(&str, DecisionQuestion)]) -> DecisionsBody {
        DecisionsBody {
            model: "typesafe/jev-1.13".into(),
            state: json!({"ticket": "checkout is blank"}),
            questions: questions
                .iter()
                .map(|(k, q)| (k.to_string(), q.clone()))
                .collect(),
            provider: None,
        }
    }

    #[test]
    fn validate_accepts_valid_bodies_and_names_each_invalid_part() {
        let with_state = |state: Value| DecisionsBody {
            state,
            ..request(&[("q", noul("Is it a bug?"))])
        };
        let noul_with = |instructions: Value, when_false: Value| DecisionQuestion::Noul {
            instructions,
            criteria: Some(NoulCriteria {
                when_true: json!("yes"),
                when_false,
            }),
        };
        let valid = [
            (
                "object state",
                with_state(json!({"ticket": "checkout is blank"})),
            ),
            ("text state", with_state(json!("plain text is fine"))),
            ("array state", with_state(json!(["a", {"b": 1}]))),
            (
                "structured noul instructions",
                request(&[("q", noul_with(json!({"what": "Is it spam?"}), json!("no")))]),
            ),
            (
                "choice with a null description",
                request(&[("q", choice(&[("a", Value::Null), ("b", json!("B"))]))]),
            ),
            (
                "two score levels",
                request(&[("q", score(&["low", "high"]))]),
            ),
        ];
        for (case, body) in valid {
            validate(&body).unwrap_or_else(|e| panic!("{case}: {e:#}"));
        }
        let scalar = "string, an object or an array";
        let invalid: [(&str, DecisionsBody, &[&str]); 15] = [
            ("blank state", with_state(json!("   ")), &["state", "blank"]),
            (
                "empty object state",
                with_state(json!({})),
                &["state", "empty object"],
            ),
            (
                "empty array state",
                with_state(json!([])),
                &["state", "empty array"],
            ),
            ("number state", with_state(json!(42)), &["state", scalar]),
            ("bool state", with_state(json!(true)), &["state", scalar]),
            ("null state", with_state(Value::Null), &["state", scalar]),
            ("no questions", request(&[]), &["at least one question"]),
            (
                "blank question name",
                request(&[(" ", noul("x"))]),
                &["non-blank name"],
            ),
            (
                "blank instructions",
                request(&[("q", noul("  "))]),
                &["questions[\"q\"].instructions", "blank"],
            ),
            (
                "blank noul false criterion",
                request(&[("q", noul_with(json!("x"), json!("")))]),
                &["criteria.false"],
            ),
            (
                "choice without labels",
                request(&[("q", choice(&[]))]),
                &["at least one label"],
            ),
            (
                "blank choice label",
                request(&[("q", choice(&[(" ", json!("a"))]))]),
                &["blank label"],
            ),
            (
                "blank choice description",
                request(&[("q", choice(&[("a", json!(""))]))]),
                &["criteria[\"a\"]"],
            ),
            (
                "one score level",
                request(&[("q", score(&["only"]))]),
                &["at least two levels"],
            ),
            (
                "blank score level",
                request(&[("q", score(&["low", " "]))]),
                &["criteria[1]"],
            ),
        ];
        for (case, body, needles) in invalid {
            let err = validate(&body).unwrap_err().to_string();
            for needle in needles {
                assert!(err.contains(needle), "{case}: {err}");
            }
        }
    }

    #[tokio::test]
    async fn decide_reports_empty_answers_with_the_receipt() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/api/alpha/decisions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-empty")
                    .set_body_json(json!({"model": "m", "answers": {}, "usage": {"cost": 0.0}})),
            )
            .mount(&mock)
            .await;
        let client = OpenRouterClient::with_base_url(mock.uri(), "test-key");
        let err = decide(&client, &request(&[("q", noul("x"))]))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("no answers"), "got: {err}");
        let receipt = crate::billing::Receipt::from_error(&err).expect("receipt kept");
        assert_eq!(receipt.generation_id.as_deref(), Some("gen-empty"));
        assert_eq!(receipt.cost, Some(0.0));
    }
}
