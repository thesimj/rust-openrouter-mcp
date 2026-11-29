use rmcp::{
    ErrorData, RoleServer,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock},
    service::RequestContext,
    tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::server::result::{
    client_wants_inline_previews, internal_error_from, job_call_result, json_text_result,
};
use crate::server::schema::{RequireFields, de_bool, scalarize_nullable};

use super::OpenRouterServer;

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct GetResultArgs {
    pub task_id: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = RequireFields(&["confirm"]))]
pub(crate) struct ResetUsageStatsArgs {
    /// Must be true.
    #[serde(default, deserialize_with = "de_bool")]
    pub confirm: bool,
}

#[tool_router(router = account_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Poll a generate_image or generate_video job by the task_id it \
        returned. Returns status pending|completed|failed. Completed: the result the \
        generating tool would have returned (paths, dimensions or resolution, manifest; video \
        adds cost). Failed: status \"failed\" with an `error`; the lookup itself is not a tool \
        error. Tasks live in this server process's memory: lost on restart, and a finished \
        task is dropped after 1 hour or when more than 256 are kept.",
        annotations(
            title = "Get Job Result",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    async fn get_result(
        &self,
        Parameters(args): Parameters<GetResultArgs>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let inline_previews = client_wants_inline_previews(&context);
        self.run_get_result(args.task_id, inline_previews).await
    }

    pub(crate) async fn run_get_result(
        &self,
        task_id: String,
        inline_previews: bool,
    ) -> Result<CallToolResult, ErrorData> {
        match self.tasks.snapshot(&task_id) {
            Some(snap) => job_call_result(&task_id, &snap, inline_previews).await,
            None => Err(ErrorData::invalid_params(
                format!(
                    "unknown task_id \"{task_id}\" (tasks are in-memory per server process and lost on restart)"
                ),
                None,
            )),
        }
    }

    #[tool(
        description = "Info on the API key in use (GET /api/v1/key): label, creator_user_id, \
        usage in USD (total, daily, weekly, monthly), the key's own limit and limit_remaining \
        (null = no limit of its own), `budgets` (guardrail, workspace and key layers, each \
        with limit_usd, spend_usd, remaining_usd, resets_at), `effective_budget` (the layer \
        that blocks first; remaining_usd <= 0 refuses requests until resets_at), byok_usage, \
        is_free_tier, is_management_key. Plus `credits` (GET /api/v1/credits): account-wide \
        total_credits, total_usage and remaining across all keys. /credits needs a management \
        key; with an ordinary key `credits` holds an `error`. Per-request cost: \
        get_generation.",
        annotations(
            title = "Get Account Info",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn get_account(&self) -> Result<CallToolResult, ErrorData> {
        let (key_res, credits_res) =
            tokio::join!(self.client.get_key_info(), self.client.get_credits());
        let info = key_res.map_err(|e| internal_error_from(&e))?;

        let mut body = serde_json::to_value(&info)
            .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
        if let serde_json::Value::Object(map) = &mut body {
            let credits = match credits_res {
                Ok(c) => serde_json::to_value(c)
                    .map_err(|e| ErrorData::internal_error(e.to_string(), None))?,
                Err(e) => serde_json::json!({ "error": format!("{e:#}") }),
            };
            map.insert("credits".to_string(), credits);
        }

        json_text_result(&body)
    }

    #[tool(
        description = "Usage counters for this server process, in memory (reset on restart): \
        version, started_at, uptime_seconds, requests_total, requests_failed, image, video and \
        audio generation and file counts, text_generations, actual_cost_usd (sum of reported \
        usage.cost), unknown_cost_count (calls with no reported cost), by_model. \
        text_generations counts only successful describe_image, chat_completion, \
        transcribe_audio, embed_text, rerank_documents and make_decisions calls; the media \
        *_generations count attempts; get_generation lookups count only in requests_total. \
        Key credits and budgets: get_account.",
        annotations(
            title = "Get Usage Stats",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = false
        )
    )]
    pub(crate) async fn get_usage_stats(&self) -> Result<CallToolResult, ErrorData> {
        json_text_result(&self.stats.snapshot())
    }

    #[tool(
        description = "Zero this process's usage stats and restart the uptime clock. Requires \
        confirm=true.",
        annotations(
            title = "Reset Usage Stats",
            read_only_hint = false,
            destructive_hint = true,
            idempotent_hint = true,
            open_world_hint = false
        )
    )]
    async fn reset_usage_stats(
        &self,
        Parameters(args): Parameters<ResetUsageStatsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        if !args.confirm {
            return Err(ErrorData::invalid_params(
                "reset_usage_stats requires confirm=true (this clears all usage counters)"
                    .to_string(),
                None,
            ));
        }
        self.stats.reset();
        Ok(CallToolResult::success(vec![ContentBlock::text(
            "usage stats reset".to_string(),
        )]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::audio::GenerateAudioArgs;
    use crate::server::models::ListModelsArgs;
    use crate::server::test_support::{server_for, tool_result_json};
    use crate::server::video::GenerateVideoArgs;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn reset_usage_stats_requires_confirm() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let err = server
            .reset_usage_stats(Parameters(ResetUsageStatsArgs { confirm: false }))
            .await
            .unwrap_err();
        assert!(err.message.contains("confirm=true"));

        let res = server.get_usage_stats().await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["requests_total"], 0);
        assert_eq!(v["images_generated"], 0);
    }

    #[tokio::test]
    async fn get_result_unknown_task_errors() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let err = server
            .run_get_result("nope".to_string(), true)
            .await
            .unwrap_err();
        assert!(err.message.contains("unknown task_id"));
    }

    #[tokio::test]
    async fn get_account_tool_returns_key_json() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "label": "sk-or-v1-x",
                    "creator_user_id": "user_42",
                    "usage": 1.5,
                    "limit": null,
                    "is_free_tier": false
                }
            })))
            .mount(&mock)
            .await;
        Mock::given(method("GET"))
            .and(path("/credits"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": { "total_credits": 130.0, "total_usage": 110.04 }
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server.get_account().await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["label"], "sk-or-v1-x");
        assert_eq!(v["creator_user_id"], "user_42");
        assert_eq!(v["usage"], 1.5);
        assert!(v["limit"].is_null());
        assert_eq!(v["credits"]["total_credits"], 130.0);
        assert_eq!(v["credits"]["total_usage"], 110.04);
        assert_eq!(v["credits"]["remaining"], 130.0 - 110.04);
    }

    #[tokio::test]
    async fn get_account_shows_the_blocking_budget_and_tolerates_a_credits_failure() {
        let mock = MockServer::start().await;
        let workspace_budget = json!({
            "scope": "workspace", "guardrail_id": null, "budget_id": "b1",
            "limit_usd": 10, "spend_usd": 10, "remaining_usd": 0,
            "reset_interval": "monthly", "resets_at": "2026-11-01T00:00:00.000Z",
            "include_byok": false
        });
        Mock::given(method("GET"))
            .and(path("/key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": {
                    "label": "sk-or-v1-x", "limit": null,
                    "budgets": [workspace_budget], "effective_budget": workspace_budget
                }
            })))
            .mount(&mock)
            .await;
        Mock::given(method("GET"))
            .and(path("/credits"))
            .respond_with(ResponseTemplate::new(403))
            .mount(&mock)
            .await;

        let res = server_for(mock.uri()).get_account().await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["label"], "sk-or-v1-x");
        assert!(v["limit"].is_null());
        assert_eq!(v["effective_budget"]["scope"], "workspace");
        assert_eq!(v["effective_budget"]["remaining_usd"], 0.0);
        assert_eq!(v["budgets"][0]["resets_at"], "2026-11-01T00:00:00.000Z");
        assert!(v["credits"]["error"].is_string());
    }

    #[tokio::test]
    async fn get_account_reports_the_cause_of_a_decode_failure() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .mount(&mock)
            .await;
        let err = server_for(mock.uri()).get_account().await.unwrap_err();
        assert!(err.message.contains("expected"), "got: {}", err.message);

        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": {}})))
            .mount(&mock)
            .await;
        Mock::given(method("GET"))
            .and(path("/credits"))
            .respond_with(ResponseTemplate::new(200).set_body_string("not json"))
            .mount(&mock)
            .await;
        let res = server_for(mock.uri()).get_account().await.unwrap();
        let credits_error = tool_result_json(&res)["credits"]["error"].to_string();
        assert!(credits_error.contains("expected"), "got: {credits_error}");
    }

    #[test]
    fn other_tools_accept_stringified_scalars() {
        let lm: ListModelsArgs = serde_json::from_value(json!({ "all": "true" })).unwrap();
        assert!(lm.all);
        let reset: ResetUsageStatsArgs =
            serde_json::from_value(json!({ "confirm": "false" })).unwrap();
        assert!(!reset.confirm);
        let vid: GenerateVideoArgs = serde_json::from_value(json!({
            "model": "m", "prompt": "p", "with_audio": "true", "duration": "8", "output": "o.mp4",
        }))
        .unwrap();
        assert_eq!(vid.with_audio, Some(true));
        assert_eq!(vid.duration, Some(8));
        let aud: GenerateAudioArgs = serde_json::from_value(json!({
            "model": "m", "speed": "1.5", "output": "o.mp3",
        }))
        .unwrap();
        assert_eq!(aud.speed, Some(1.5));
    }
}
