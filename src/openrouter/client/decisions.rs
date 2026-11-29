use anyhow::Result;

use crate::openrouter::{DecisionsBody, DecisionsResponse, OpenRouterClient};

/// Outside `/api/v1`, so it hangs off `api_root`, not `base_url`.
const DECISIONS_PATH: &str = "/api/alpha/decisions";

impl OpenRouterClient {
    pub async fn decisions(
        &self,
        req: &DecisionsBody,
    ) -> Result<(DecisionsResponse, Option<String>)> {
        let rb = self
            .http
            .post(format!("{}{DECISIONS_PATH}", self.api_root()))
            .bearer_auth(&self.api_key)
            .json(req);
        let (body, header_id): (DecisionsResponse, _) =
            self.send_json_receipted(rb, DECISIONS_PATH).await?;
        let generation_id = header_id.or_else(|| body.id.clone());
        Ok((body, generation_id))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::openrouter::{DecisionAnswer, DecisionQuestion, DecisionsBody, ProviderRouting};

    fn request() -> DecisionsBody {
        DecisionsBody {
            model: "typesafe/jev-1.13".into(),
            state: json!({"ticket": "blank screen after Pay"}),
            questions: [(
                "is_bug".to_string(),
                DecisionQuestion::Noul {
                    instructions: json!("Is this a defect?"),
                    criteria: None,
                },
            )]
            .into_iter()
            .collect(),
            provider: Some(ProviderRouting {
                order: vec!["typesafe".into()],
                ..Default::default()
            }),
        }
    }

    #[tokio::test]
    async fn decisions_posts_to_the_alpha_path_and_prefers_the_header_id_over_the_body_id() {
        for (case, header_id, want_id) in [
            ("header id", Some("gen-header"), "gen-header"),
            ("body id fallback", None, "gen-dec-body"),
        ] {
            let server = MockServer::start().await;
            let mut template = ResponseTemplate::new(200).set_body_json(json!({
                "id": "gen-dec-body",
                "model": "typesafe/jev-1.13-20260917",
                "provider": "TypeSafe",
                "answers": {"is_bug": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 12, "output_tokens": 3, "cost": 0.0000005}
            }));
            if let Some(id) = header_id {
                template = template.insert_header("x-generation-id", id);
            }
            Mock::given(method("POST"))
                .and(path("/api/alpha/decisions"))
                .and(body_partial_json(json!({
                    "model": "typesafe/jev-1.13",
                    "state": {"ticket": "blank screen after Pay"},
                    "questions": {"is_bug": {"type": "noul", "instructions": "Is this a defect?"}},
                    "provider": {"order": ["typesafe"]}
                })))
                .respond_with(template)
                .mount(&server)
                .await;

            let client =
                crate::openrouter::OpenRouterClient::with_base_url(server.uri(), "test-key");
            let (body, generation_id) = client
                .decisions(&request())
                .await
                .unwrap_or_else(|e| panic!("{case}: {e:#}"));
            assert_eq!(generation_id.as_deref(), Some(want_id), "{case}");
            assert_eq!(
                body.answers["is_bug"],
                DecisionAnswer::Noul {
                    noul: 0.9,
                    confidence: None
                },
                "{case}"
            );
            assert_eq!(body.usage.unwrap().cost, Some(0.0000005), "{case}");
            assert_eq!(body.provider.as_deref(), Some("TypeSafe"), "{case}");
        }
    }
}
