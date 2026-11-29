use anyhow::Result;
use reqwest::Method;

use crate::openrouter::{Credits, CreditsResponse, KeyInfo, KeyInfoResponse, OpenRouterClient};

impl OpenRouterClient {
    pub async fn get_key_info(&self) -> Result<KeyInfo> {
        let rb = self.request(Method::GET, "/key");
        let parsed: KeyInfoResponse = self.send_json(rb, "/key").await?;
        Ok(parsed.data)
    }

    pub async fn get_credits(&self) -> Result<Credits> {
        let rb = self.request(Method::GET, "/credits");
        let parsed: CreditsResponse = self.send_json(rb, "/credits").await?;
        Ok(parsed.data.with_remaining())
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use crate::openrouter::OpenRouterClient;

    #[tokio::test]
    async fn get_key_info_sends_attribution_headers_and_parses_the_live_shape() {
        let server = MockServer::start().await;
        let member_budget = json!({
            "budget_id": null,
            "guardrail_id": "0df9e665-d932-5740-b2c7-b52af166bc11",
            "include_byok": false,
            "limit_usd": 50,
            "remaining_usd": 17.5,
            "reset_interval": "weekly",
            "resets_at": "2026-10-12T00:00:00.000Z",
            "scope": "member",
            "spend_usd": 32.5
        });
        Mock::given(method("GET"))
            .and(path("/key"))
            .and(header(
                "HTTP-Referer",
                "https://github.com/thesimj/rust-openrouter-mcp",
            ))
            .and(header("X-OpenRouter-Title", "rust-openrouter-mcp"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "label": "sk-or-v1-813...ca1",
                    "creator_user_id": "user_39wcop8",
                    "is_free_tier": false,
                    "is_provisioning_key": false,
                    "is_management_key": false,
                    "limit": null,
                    "limit_reset": null,
                    "limit_remaining": null,
                    "expires_at": null,
                    "usage": 63.17,
                    "usage_daily": 3.25,
                    "usage_weekly": 10.28,
                    "usage_monthly": 10.46,
                    "byok_usage": 0,
                    "byok_usage_daily": 0,
                    "rate_limit": { "requests": -1, "interval": "10s", "note": "deprecated" },
                    "budgets": [member_budget],
                    "effective_budget": member_budget
                }
            })))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let info = client.get_key_info().await.unwrap();
        assert_eq!(info.label.as_deref(), Some("sk-or-v1-813...ca1"));
        assert_eq!(info.creator_user_id.as_deref(), Some("user_39wcop8"));
        assert_eq!(info.is_free_tier, Some(false));
        assert_eq!(info.is_management_key, Some(false));
        assert!(info.limit.is_none(), "null limit -> no key limit");
        assert!(info.limit_remaining.is_none());
        assert_eq!(info.usage, Some(63.17));
        assert_eq!(info.usage_monthly, Some(10.46));
        assert_eq!(info.byok_usage, Some(0.0));
        let rl = info.rate_limit.unwrap();
        assert_eq!(rl.requests, Some(-1));
        assert_eq!(rl.interval.as_deref(), Some("10s"));

        assert_eq!(info.budgets.as_ref().map(Vec::len), Some(1));
        let effective = info.effective_budget.unwrap();
        assert_eq!(effective.scope.as_deref(), Some("member"));
        assert_eq!(effective.limit_usd, Some(50.0));
        assert_eq!(effective.spend_usd, Some(32.5));
        assert_eq!(effective.remaining_usd, Some(17.5));
        assert_eq!(effective.reset_interval.as_deref(), Some("weekly"));
        assert_eq!(
            effective.resets_at.as_deref(),
            Some("2026-10-12T00:00:00.000Z")
        );
        assert_eq!(effective.include_byok, Some(false));
    }

    #[tokio::test]
    async fn get_key_info_errors_on_non_success_status() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/key"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "bad-key");
        let err = client.get_key_info().await.unwrap_err();
        assert!(err.to_string().contains("401"), "got: {err}");
    }
}
