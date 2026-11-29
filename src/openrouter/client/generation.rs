use anyhow::Result;
use reqwest::Method;
use serde_json::Value;

use crate::openrouter::{OpenRouterClient, unwrap_data};

impl OpenRouterClient {
    pub async fn get_generation(&self, generation_id: &str) -> Result<Value> {
        let rb = self
            .request(Method::GET, "/generation")
            .query(&[("id", generation_id)]);
        Ok(unwrap_data(self.send_json(rb, "/generation").await?))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::openrouter::OpenRouterClient;

    #[tokio::test]
    async fn get_generation_sends_id_query_param_and_unwraps_data() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/generation"))
            .and(query_param("id", "gen-abc"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "id": "gen-abc",
                    "total_cost": 0.0042,
                    "provider_name": "OpenAI",
                    "native_tokens_prompt": 12,
                    "native_tokens_completion": 30,
                    "latency": 812,
                    "generation_time": 1_530,
                    "api_type": "chat.completions"
                }
            })))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let record = client.get_generation("gen-abc").await.unwrap();
        assert_eq!(record["id"], "gen-abc");
        assert_eq!(record["total_cost"], 0.0042);
        assert_eq!(record["provider_name"], "OpenAI");
        assert_eq!(record["api_type"], "chat.completions");
    }
}
