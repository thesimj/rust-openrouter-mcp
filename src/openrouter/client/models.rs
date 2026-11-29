use anyhow::{Context, Result};
use reqwest::Method;
use serde_json::Value;

use crate::openrouter::{ModelsQuery, ModelsResponse, OpenRouterClient, model_path, unwrap_data};

impl OpenRouterClient {
    /// Sends output_modalities=all: /models defaults to text-only and would miss non-text models.
    pub async fn model_input_modalities(&self, model_id: &str) -> Result<Vec<String>> {
        let query = ModelsQuery {
            q: Some(model_id.to_string()),
            output_modalities: Some("all".to_string()),
            ..Default::default()
        };
        let model = self
            .list_models_page(&query)
            .await?
            .data
            .into_iter()
            .find(|m| m.id == model_id)
            .with_context(|| format!("model '{model_id}' not found on OpenRouter"))?;
        Ok(model
            .architecture
            .map(|a| a.input_modalities)
            .unwrap_or_default())
    }

    pub async fn list_models_page(&self, query: &ModelsQuery) -> Result<ModelsResponse> {
        let rb = self.request(Method::GET, "/models").query(query);
        self.send_json(rb, "/models").await
    }

    pub async fn describe_model(&self, model_id: &str) -> Result<Value> {
        let path = format!("/models/{}/endpoints", model_path(model_id)?);
        let rb = self.request(Method::GET, &path);
        let body = self.send_json(rb, &path).await?;
        Ok(unwrap_data(body))
    }

    pub async fn video_model_detail(&self, model_id: &str) -> Result<Option<Value>> {
        let rb = self.request(Method::GET, "/videos/models");
        let mut body: Value = self.send_json(rb, "/videos/models").await?;
        let found = match body.get_mut("data").map(Value::take) {
            Some(Value::Array(models)) => models
                .into_iter()
                .find(|m| m.get("id").and_then(Value::as_str) == Some(model_id)),
            _ => None,
        };
        Ok(found)
    }

    pub async fn image_model_detail(&self, model_id: &str) -> Result<Option<Value>> {
        let path = format!("/images/models/{}/endpoints", model_path(model_id)?);
        let rb = self.request(Method::GET, &path);
        let resp = self.send_response(rb, &path).await?;
        if resp.status() == reqwest::StatusCode::NOT_FOUND {
            return Ok(None);
        }
        let body = resp.checked(&path).await?.decode(&path).await?;
        Ok(Some(unwrap_data(body)))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param, query_param_is_missing};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::openrouter::{ModelsQuery, OpenRouterClient};

    #[tokio::test]
    async fn model_detail_paths_encode_the_id_segments() {
        let server = MockServer::start().await;
        for expected in [
            "/models/author/slug:free/endpoints",
            "/models/author/odd%3Fid%23x%20y/endpoints",
            "/images/models/author/odd%3Fid%23x%20y/endpoints",
        ] {
            Mock::given(method("GET"))
                .and(path(expected))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": {}})))
                .expect(1)
                .mount(&server)
                .await;
        }
        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        client.describe_model("author/slug:free").await.unwrap();
        client.describe_model("author/odd?id#x y").await.unwrap();
        let detail = client
            .image_model_detail("author/odd?id#x y")
            .await
            .unwrap();
        assert!(detail.is_some());
        for id in ["a/../../key", "./x", "a//b"] {
            assert!(client.describe_model(id).await.is_err(), "{id}");
        }
    }

    #[tokio::test]
    async fn list_models_omits_unset_filters_and_a_false_zdr() {
        let server = MockServer::start().await;
        let mut mock = Mock::given(method("GET")).and(path("/models"));
        for name in [
            "q",
            "output_modalities",
            "input_modalities",
            "supported_parameters",
            "sort",
            "context",
            "category",
            "providers",
            "model_authors",
            "arch",
            "min_price",
            "max_price",
            "min_output_price",
            "max_output_price",
            "zdr",
            "region",
            "distillable",
            "min_age_days",
            "max_age_days",
            "limit",
            "offset",
            "min_intelligence_index",
            "max_intelligence_index",
            "min_tool_success_rate",
            "max_tool_success_rate",
        ] {
            mock = mock.and(query_param_is_missing(name));
        }
        mock.respond_with(ResponseTemplate::new(200).set_body_json(json!({ "data": [] })))
            .expect(1)
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let query = ModelsQuery {
            zdr: Some(false),
            ..Default::default()
        };
        client.list_models_page(&query).await.unwrap();
    }

    #[tokio::test]
    async fn requests_advertise_gzip_support() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({ "data": [] })))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        client
            .list_models_page(&ModelsQuery::default())
            .await
            .unwrap();

        let requests = server.received_requests().await.unwrap();
        let encodings = requests[0].headers.get("accept-encoding");
        let sent = encodings
            .expect("accept-encoding is sent")
            .to_str()
            .unwrap();
        assert!(sent.contains("gzip"), "got: {sent}");
    }

    #[tokio::test]
    async fn model_input_modalities_matches_the_exact_id_or_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .and(query_param("output_modalities", "all"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    {"id": "google/gemini-2.5-flash-lite", "architecture": {"input_modalities": ["text"]}},
                    {"id": "google/gemini-2.5-flash", "architecture": {"input_modalities": ["text", "image"]}}
                ]
            })))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let mods = client
            .model_input_modalities("google/gemini-2.5-flash")
            .await
            .unwrap();
        assert_eq!(mods, vec!["text".to_string(), "image".to_string()]);

        let err = client
            .model_input_modalities("missing/model")
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not found"), "got: {err}");

        let requests = server.received_requests().await.unwrap();
        let queries: Vec<_> = requests
            .iter()
            .map(|r| {
                r.url
                    .query_pairs()
                    .find(|(k, _)| k == "q")
                    .map(|(_, v)| v.into_owned())
            })
            .collect();
        assert_eq!(
            queries,
            vec![
                Some("google/gemini-2.5-flash".to_string()),
                Some("missing/model".to_string())
            ]
        );
    }
}
