use rmcp::{
    ErrorData,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock},
    tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::openrouter::{Model, ModelsQuery, ModelsResponse};
use crate::pricing::{attach_pricing_human, humanize_pricing, models_to_json};
use crate::server::result::{internal_error_from, json_text_result};
use crate::server::schema::{
    de_bool, de_opt_bool, de_opt_f64, de_opt_uint, non_blank, scalarize_nullable,
};

use super::OpenRouterServer;

const DEFAULT_MODEL_LIMIT: usize = 20;
const DEFAULT_SORT: &str = "top-weekly";

struct FilteredModels {
    models: Vec<Model>,
    total: usize,
}

impl FilteredModels {
    fn truncated(&self) -> usize {
        self.total - self.models.len()
    }
}

fn apply_filters(mut models: Vec<Model>, search: Option<&str>, all: bool) -> FilteredModels {
    if let Some(needle) = search {
        models.retain(|m| matches_search(m, needle));
    }
    let total = models.len();
    if !all {
        models.truncate(DEFAULT_MODEL_LIMIT);
    }
    FilteredModels { models, total }
}

fn matches_search(model: &Model, needle: &str) -> bool {
    let needle = needle.to_lowercase();
    let has = |s: Option<&str>| s.is_some_and(|s| s.to_lowercase().contains(&needle));
    model.id.to_lowercase().contains(&needle)
        || has(model.name.as_deref())
        || has(model.description.as_deref())
}

fn pagination_note(page: &ModelsResponse) -> Option<String> {
    let total = page.total_count?;
    let mut note =
        format!("server total_count: {total} models match this query before limit/offset");
    if let Some(next) = page.links.as_ref().and_then(|l| l.next.as_deref()) {
        note.push_str(&format!("; next page: {next}"));
    }
    Some(note)
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct ListModelsArgs {
    /// Server-side search by name or slug, e.g. "claude".
    #[serde(default)]
    pub query: Option<String>,
    /// Local case-insensitive filter on id, name and description; runs after the
    /// server-side filters, before the 20-row cap.
    #[serde(default)]
    pub search: Option<String>,
    /// Comma-separated output modalities, or "all".
    #[serde(default)]
    pub output_modalities: Option<String>,
    /// Comma-separated: text, image, audio, file, video.
    #[serde(default)]
    pub input_modalities: Option<String>,
    /// Comma-separated API parameters the model must support, e.g.
    /// "tools,structured_outputs,reasoning".
    #[serde(default)]
    pub supported_parameters: Option<String>,
    /// One of: pricing-low-to-high, pricing-high-to-low, context-high-to-low,
    /// throughput-high-to-low, latency-low-to-high, most-popular, top-weekly, newest,
    /// design-arena-elo-high-to-low, or <index>-high-to-low for intelligence,
    /// legal, finance-and-accounting, healthcare-and-medical, engineering,
    /// economics, cyber, multilingual, openness, strategy-and-ops, decision
    /// (benchmark sorts put unscored models last).
    /// Default top-weekly.
    #[serde(default)]
    pub sort: Option<String>,
    /// Minimum context length in tokens.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub min_context: Option<u64>,
    /// One of: programming, roleplay, marketing, marketing/seo, technology, science,
    /// translation, legal, finance, health, trivia, academia.
    #[serde(default)]
    pub category: Option<String>,
    /// Comma-separated hosting provider names, e.g. "OpenAI,Anthropic".
    #[serde(default)]
    pub providers: Option<String>,
    /// Comma-separated author slugs, e.g. "openai,anthropic".
    #[serde(default)]
    pub model_authors: Option<String>,
    /// Model family, e.g. "GPT", "Claude", "Llama".
    #[serde(default)]
    pub arch: Option<String>,
    /// Minimum prompt price, $ per million tokens.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub min_price: Option<f64>,
    /// Maximum prompt price, $ per million tokens.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub max_price: Option<f64>,
    /// Minimum completion price, $ per million tokens.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub min_output_price: Option<f64>,
    /// Maximum completion price, $ per million tokens.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub max_output_price: Option<f64>,
    /// true = only zero-data-retention endpoints; false does not exclude them.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub zdr: Option<bool>,
    /// Endpoint data region: "eu" or "us".
    #[serde(default)]
    pub region: Option<String>,
    /// true = only distillable models, false = exclude them.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub distillable: Option<bool>,
    /// Minimum days since the model was added.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub min_age_days: Option<u64>,
    /// Maximum days since the model was added.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub max_age_days: Option<u64>,
    /// Server-side page size (API default 500; omit limit and offset for the full
    /// list). The header reports total_count for paging.
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 1, max = 1000))]
    pub limit: Option<u64>,
    /// Server-side records to skip.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub offset: Option<u64>,
    /// Minimum Artificial Analysis intelligence index.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub min_intelligence_index: Option<f64>,
    /// Maximum Artificial Analysis intelligence index.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub max_intelligence_index: Option<f64>,
    /// Minimum tool-calling success rate, a fraction in [0, 1].
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub min_tool_success_rate: Option<f64>,
    /// Maximum tool-calling success rate, a fraction in [0, 1].
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub max_tool_success_rate: Option<f64>,
    /// Return every match instead of the first 20.
    #[serde(default, deserialize_with = "de_bool")]
    pub all: bool,
}

impl ListModelsArgs {
    fn into_query(self) -> ModelsQuery {
        ModelsQuery {
            q: self.query,
            output_modalities: self.output_modalities,
            input_modalities: self.input_modalities,
            supported_parameters: self.supported_parameters,
            sort: Some(self.sort.unwrap_or_else(|| DEFAULT_SORT.to_string())),
            context: self.min_context,
            category: self.category,
            providers: self.providers,
            model_authors: self.model_authors,
            arch: self.arch,
            min_price: self.min_price,
            max_price: self.max_price,
            min_output_price: self.min_output_price,
            max_output_price: self.max_output_price,
            zdr: self.zdr,
            region: self.region,
            distillable: self.distillable,
            min_age_days: self.min_age_days,
            max_age_days: self.max_age_days,
            limit: self.limit,
            offset: self.offset,
            min_intelligence_index: self.min_intelligence_index,
            max_intelligence_index: self.max_intelligence_index,
            min_tool_success_rate: self.min_tool_success_rate,
            max_tool_success_rate: self.max_tool_success_rate,
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct DescribeModelArgs {
    /// Exact model id, author/slug.
    pub model: String,
}

#[tool_router(router = models_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "List OpenRouter models with capabilities (modalities, context length, \
        reasoning efforts, TTS voices, knowledge_cutoff, expiration_date) and pricing in $/M \
        tokens. Filters and sorts run server-side. By default: text-output models only, first \
        20 rows (all=true for every match). Pick output_modalities by job: text, image, video, \
        speech (text-to-speech), transcription (speech-to-text), audio (music), embeddings, \
        rerank, decisions (make_decisions); \"all\" for every model. For one model's endpoints \
        and video/image pricing use describe_model.",
        annotations(
            title = "List OpenRouter Models",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn list_models(
        &self,
        Parameters(mut args): Parameters<ListModelsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let search = non_blank(args.search.take());
        let all = args.all;
        let query = args.into_query();

        let page = self
            .client
            .list_models_page(&query)
            .await
            .map_err(|e| internal_error_from(&e))?;
        let pagination = pagination_note(&page);

        let filtered = apply_filters(page.data, search.as_deref(), all);

        let models = models_to_json(&filtered.models)
            .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
        let mut json = serde_json::to_string_pretty(&models)
            .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
        if filtered.truncated() > 0 {
            json = format!(
                "// showing {} of {} models; set \"all\": true to get the rest\n{}",
                filtered.models.len(),
                filtered.total,
                json
            );
        }
        if let Some(note) = pagination {
            json = format!("// {note}\n{json}");
        }

        Ok(CallToolResult::success(vec![ContentBlock::text(json)]))
    }

    #[tool(
        description = "Full JSON detail for one model by exact id (e.g. \
        \"anthropic/claude-opus-4.7\"; find ids with list_models). Fails on an unknown id. \
        Returns the model record (description, architecture, tokenizer, context_length, \
        knowledge_cutoff, benchmarks) and per-provider endpoints (pricing, uptime, status, \
        quantization, max tokens, supported parameters). Video models add a \"video\" block \
        with the real pricing_skus and supported resolutions/durations/sizes (their token \
        pricing is 0). Image models add a best-effort \"image\" block (supported_parameters, \
        allowed_passthrough_parameters, pricing). Zero-priced audio-output (music) models add \
        an \"audio_pricing_note\": they bill a flat fee per track.",
        annotations(
            title = "Describe OpenRouter Model",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn describe_model(
        &self,
        Parameters(args): Parameters<DescribeModelArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let model = args.model.trim();
        if model.is_empty() {
            return Err(ErrorData::invalid_params(
                "model is required (an exact id, e.g. \"anthropic/claude-opus-4.7\")".to_string(),
                None,
            ));
        }

        let detail = enriched_model_detail(&self.client, model)
            .await
            .map_err(|e| internal_error_from(&e))?;
        json_text_result(&detail)
    }
}

const AUDIO_PRICING_NOTE: &str = "token pricing is 0 for this audio-output model: it bills a \
    flat fee per generated track, stated only in its description (e.g. \"$0.04 per clip\"); \
    the actual charge is reported after the call as usage.cost (generate_music returns it \
    as cost_usd)";

fn outputs(detail: &Value, modality: &str) -> bool {
    detail["architecture"]["output_modalities"]
        .as_array()
        .is_some_and(|m| m.iter().any(|v| v == modality))
}

async fn enriched_model_detail(
    client: &crate::openrouter::OpenRouterClient,
    model: &str,
) -> anyhow::Result<Value> {
    let mut detail = client.describe_model(model).await?;

    if outputs(&detail, "video") {
        match client.video_model_detail(model).await {
            Ok(Some(mut video)) => {
                if let Some(human) = video.get("pricing_skus").and_then(humanize_pricing) {
                    video["pricing_skus_human"] = human;
                }
                detail["video"] = video;
            }
            Ok(None) => {}
            Err(e) => {
                detail["video_pricing_error"] =
                    Value::String(format!("could not fetch /videos/models: {e:#}"));
            }
        }
    }

    if outputs(&detail, "image") {
        match client.image_model_detail(model).await {
            Ok(Some(mut image)) => {
                if let Some(endpoints) = image.get_mut("endpoints").and_then(Value::as_array_mut) {
                    for ep in endpoints {
                        crate::pricing::attach_image_pricing_human(ep);
                    }
                }
                detail["image"] = image;
            }
            Ok(None) => {}
            Err(e) => {
                detail["image_pricing_error"] =
                    Value::String(format!("could not fetch /images/models: {e:#}"));
            }
        }
    }

    if outputs(&detail, "audio") && crate::pricing::is_zero_priced(&detail["pricing"]) {
        detail["audio_pricing_note"] = Value::String(AUDIO_PRICING_NOTE.to_string());
    }

    attach_pricing_human(&mut detail);
    if let Some(endpoints) = detail.get_mut("endpoints").and_then(Value::as_array_mut) {
        for ep in endpoints {
            attach_pricing_human(ep);
        }
    }
    Ok(detail)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json};
    use rmcp::handler::server::wrapper::Parameters;
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn models(n: usize) -> Vec<Model> {
        (0..n)
            .map(|i| Model {
                id: format!("model-{i}"),
                ..Default::default()
            })
            .collect()
    }

    #[test]
    fn apply_filters_searches_first_then_caps_unless_all() {
        for (case, n, search, all, want_len, want_total) in [
            ("over the cap", 25, None, false, DEFAULT_MODEL_LIMIT, 25),
            ("all lifts the cap", 25, None, true, 25, 25),
            ("under the cap", 3, None, false, 3, 3),
            ("search before the cap", 30, Some("model-2"), false, 11, 11),
            (
                "case-insensitive search still capped",
                25,
                Some("MODEL-"),
                false,
                DEFAULT_MODEL_LIMIT,
                25,
            ),
        ] {
            let filtered = apply_filters(models(n), search, all);
            assert_eq!(filtered.models.len(), want_len, "{case}");
            assert_eq!(filtered.total, want_total, "{case}");
            assert_eq!(filtered.truncated(), want_total - want_len, "{case}");
            if let Some(needle) = search {
                assert!(
                    filtered.models.iter().all(|m| matches_search(m, needle)),
                    "{case}"
                );
            }
        }
    }

    #[test]
    fn matches_search_checks_id_name_and_description_case_insensitively() {
        let model = Model {
            id: "openai/gpt-audio-mini".to_string(),
            name: Some("OpenAI: GPT Audio Mini".to_string()),
            description: Some("A cost-efficient audio model.".to_string()),
            ..Default::default()
        };
        assert!(matches_search(&model, "OPENAI"));
        assert!(matches_search(&model, "audio mini"));
        assert!(matches_search(&model, "cost-efficient"));
        assert!(!matches_search(&model, "anthropic"));
    }

    #[test]
    fn pagination_note_reports_total_count_and_next_link() {
        let none: ModelsResponse = serde_json::from_str(r#"{"data": []}"#).unwrap();
        assert!(pagination_note(&none).is_none());

        let last: ModelsResponse =
            serde_json::from_str(r#"{"data": [], "total_count": 546, "links": {"next": null}}"#)
                .unwrap();
        assert_eq!(
            pagination_note(&last).as_deref(),
            Some("server total_count: 546 models match this query before limit/offset")
        );

        let more: ModelsResponse = serde_json::from_str(
            r#"{"data": [], "total_count": 546,
                "links": {"next": "/api/v1/models?offset=20&limit=20"}}"#,
        )
        .unwrap();
        assert_eq!(
            pagination_note(&more).as_deref(),
            Some(
                "server total_count: 546 models match this query before limit/offset; \
                 next page: /api/v1/models?offset=20&limit=20"
            )
        );
    }

    #[tokio::test]
    async fn list_models_search_trims_and_treats_blank_as_no_filter() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "openai/gpt"}, {"id": "anthropic/claude"}]
            })))
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let ids = |result: &rmcp::model::CallToolResult| -> Vec<String> {
            tool_result_json(result)
                .as_array()
                .unwrap()
                .iter()
                .map(|m| m["id"].as_str().unwrap().to_string())
                .collect()
        };

        let padded = server
            .list_models(Parameters(ListModelsArgs {
                search: Some("  claude ".into()),
                ..Default::default()
            }))
            .await
            .unwrap();
        assert_eq!(ids(&padded), vec!["anthropic/claude"]);

        let blank = server
            .list_models(Parameters(ListModelsArgs {
                search: Some("   ".into()),
                ..Default::default()
            }))
            .await
            .unwrap();
        assert_eq!(ids(&blank), vec!["openai/gpt", "anthropic/claude"]);
    }

    #[tokio::test]
    async fn list_models_tool_forwards_every_filter_by_its_documented_name() {
        let mock = MockServer::start().await;
        let expected: &[(&str, &str)] = &[
            ("q", "openai"),
            ("output_modalities", "image,text"),
            ("input_modalities", "text,image"),
            ("supported_parameters", "tools"),
            ("context", "128000"),
            ("category", "programming"),
            ("providers", "OpenAI,Anthropic"),
            ("model_authors", "openai,anthropic"),
            ("arch", "Claude"),
            ("min_price", "0.5"),
            ("max_price", "2.5"),
            ("min_output_price", "1.5"),
            ("max_output_price", "10.5"),
            ("zdr", "true"),
            ("region", "eu"),
            ("distillable", "false"),
            ("min_age_days", "7"),
            ("max_age_days", "365"),
            ("limit", "50"),
            ("offset", "100"),
            ("min_intelligence_index", "40.5"),
            ("max_intelligence_index", "70.5"),
            ("min_tool_success_rate", "0.9"),
            ("max_tool_success_rate", "0.99"),
            ("sort", "intelligence-high-to-low"),
        ];
        let mut m = Mock::given(method("GET")).and(path("/models"));
        for (name, value) in expected {
            m = m.and(wiremock::matchers::query_param(*name, *value));
        }
        m.respond_with(ResponseTemplate::new(200).set_body_json(json!({ "data": [] })))
            .expect(1)
            .mount(&mock)
            .await;

        let args: ListModelsArgs = serde_json::from_value(json!({
            "query": "openai",
            "output_modalities": "image,text",
            "input_modalities": "text,image",
            "supported_parameters": "tools",
            "min_context": "128000",
            "category": "programming",
            "providers": "OpenAI,Anthropic",
            "model_authors": "openai,anthropic",
            "arch": "Claude",
            "min_price": 0.5,
            "max_price": "2.5",
            "min_output_price": 1.5,
            "max_output_price": "10.5",
            "zdr": "true",
            "region": "eu",
            "distillable": false,
            "min_age_days": "7",
            "max_age_days": 365,
            "limit": 50,
            "offset": "100",
            "min_intelligence_index": 40.5,
            "max_intelligence_index": "70.5",
            "min_tool_success_rate": 0.9,
            "max_tool_success_rate": "0.99",
            "sort": "intelligence-high-to-low"
        }))
        .unwrap();
        let server = server_for(mock.uri());
        server.list_models(Parameters(args)).await.unwrap();
    }

    #[tokio::test]
    async fn list_models_tool_reports_server_total_count_when_present() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"id": "openai/gpt"}],
                "total_count": 546,
                "links": {"next": "/api/v1/models?offset=1&limit=1"}
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let result = server
            .list_models(Parameters(ListModelsArgs {
                limit: Some(1),
                ..Default::default()
            }))
            .await
            .unwrap();
        let v = serde_json::to_value(&result).unwrap();
        let text = v["content"][0]["text"].as_str().unwrap();
        let header = text.lines().next().unwrap();
        assert!(header.starts_with("// "), "got: {header}");
        assert!(header.contains("total_count: 546"), "got: {header}");
        assert!(
            header.contains("next page: /api/v1/models?offset=1&limit=1"),
            "got: {header}"
        );
        assert!(text.contains("openai/gpt"));
    }

    #[tokio::test]
    async fn list_models_compact_row_surfaces_capabilities_only_when_present() {
        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    {
                        "id": "openai/gpt-5.6-sol",
                        "reasoning": {
                            "mandatory": true,
                            "supported_efforts": ["high", "medium", "low"],
                            "default_effort": "medium"
                        },
                        "expiration_date": "2027-03-01",
                        "knowledge_cutoff": "2026-01-31",
                        "supported_voices": null
                    },
                    {
                        "id": "hexgrad/kokoro-82m",
                        "supported_voices": ["af_heart", "af_bella"],
                        "expiration_date": null,
                        "knowledge_cutoff": null
                    },
                    { "id": "provider/plain" }
                ]
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let result = server
            .list_models(Parameters(ListModelsArgs::default()))
            .await
            .unwrap();
        let rows = tool_result_json(&result);

        let reasoning = &rows[0];
        assert_eq!(reasoning["reasoning"]["supported_efforts"][0], "high");
        assert_eq!(reasoning["reasoning"]["mandatory"], true);
        assert_eq!(reasoning["expiration_date"], "2027-03-01");
        assert_eq!(reasoning["knowledge_cutoff"], "2026-01-31");
        assert!(reasoning.get("supported_voices").is_none());

        let speech = &rows[1];
        assert_eq!(speech["supported_voices"], json!(["af_heart", "af_bella"]));
        assert!(speech.get("expiration_date").is_none());
        assert!(speech.get("knowledge_cutoff").is_none());

        let plain = rows[2].as_object().unwrap();
        for key in [
            "reasoning",
            "supported_voices",
            "expiration_date",
            "knowledge_cutoff",
        ] {
            assert!(!plain.contains_key(key), "plain row leaked {key}");
        }
    }

    #[tokio::test]
    async fn describe_model_tool_flags_zero_priced_audio_output_models() {
        for (id, pricing, expect_note) in [
            (
                "google/lyria-3-clip-preview",
                json!({"prompt": "0", "completion": "0"}),
                true,
            ),
            (
                "openai/gpt-audio",
                json!({"prompt": "0.0000025", "completion": "0.00001", "audio_output": "0.000064"}),
                false,
            ),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path(format!("/models/{id}/endpoints")))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": {
                        "id": id,
                        "architecture": {"output_modalities": ["text", "audio"]},
                        "pricing": pricing,
                        "endpoints": [{"provider_name": "P", "pricing": pricing}]
                    }
                })))
                .mount(&mock)
                .await;
            let result = server_for(mock.uri())
                .describe_model(Parameters(DescribeModelArgs {
                    model: id.to_string(),
                }))
                .await
                .unwrap();
            let detail = tool_result_json(&result);
            let note = detail.get("audio_pricing_note").and_then(Value::as_str);
            assert_eq!(note.is_some(), expect_note, "{id}: {detail}");
            if let Some(note) = note {
                assert!(note.contains("per generated track"), "{note}");
                assert!(note.contains("cost_usd"), "{note}");
            }
            assert!(detail.get("video").is_none());
            assert!(detail.get("image").is_none());
        }
    }

    #[tokio::test]
    async fn describe_model_tool_requires_model_id() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let err = server
            .describe_model(Parameters(DescribeModelArgs {
                model: "   ".to_string(),
            }))
            .await
            .unwrap_err();
        assert!(err.message.contains("model is required"));
    }

    #[tokio::test]
    async fn model_tools_surface_upstream_status_and_decode_failures() {
        for (case, response, needle) in [
            ("server error", ResponseTemplate::new(500), "500"),
            ("unknown id", ResponseTemplate::new(404), "404"),
            (
                "undecodable body",
                ResponseTemplate::new(200).set_body_string("not json"),
                "expected",
            ),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("GET"))
                .respond_with(response)
                .mount(&mock)
                .await;
            let server = server_for(mock.uri());
            let listed = server
                .list_models(Parameters(ListModelsArgs::default()))
                .await
                .unwrap_err();
            let described = server
                .describe_model(Parameters(DescribeModelArgs {
                    model: "test/model".to_string(),
                }))
                .await
                .unwrap_err();
            for err in [listed, described] {
                assert!(err.message.contains(needle), "{case}: {}", err.message);
            }
        }
    }

    #[tokio::test]
    async fn describe_model_merges_video_and_image_detail_and_reports_fetch_failures() {
        for (case, video_status, image_status) in [
            ("both found", 200, 200),
            ("video list fails", 500, 200),
            ("image endpoint absent", 200, 404),
            ("image endpoint fails", 200, 500),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/models/test/multimodal/endpoints"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": {
                        "id": "test/multimodal",
                        "architecture": {"output_modalities": ["video", "image"]},
                        "pricing": {"prompt": "0.000001"},
                        "custom_field": "preserved",
                        "endpoints": [{"provider_name": "Seed", "pricing": {"prompt": "0.000002"}}]
                    }
                })))
                .expect(1)
                .mount(&mock)
                .await;
            Mock::given(method("GET"))
                .and(path("/videos/models"))
                .respond_with(ResponseTemplate::new(video_status).set_body_json(json!({
                    "data": [
                        {"id": "other/model", "pricing_skus": {"generate": "0.50"}},
                        {"id": "test/multimodal", "pricing_skus": {"video_tokens": "0.000007"}}
                    ]
                })))
                .expect(1)
                .mount(&mock)
                .await;
            Mock::given(method("GET"))
                .and(path("/images/models/test/multimodal/endpoints"))
                .respond_with(ResponseTemplate::new(image_status).set_body_json(json!({
                    "data": {"endpoints": [{
                        "supported_parameters": ["quality", "output_format"],
                        "pricing": [{"billable": "output_image", "unit": "token", "cost_usd": 0.00003}]
                    }]}
                })))
                .expect(1)
                .mount(&mock)
                .await;
            let result = server_for(mock.uri())
                .describe_model(Parameters(DescribeModelArgs {
                    model: "test/multimodal".into(),
                }))
                .await
                .unwrap();
            let detail = tool_result_json(&result);
            assert_eq!(detail["custom_field"], "preserved", "{case}");
            assert_eq!(detail["pricing"]["prompt"], "0.000001", "{case}");
            assert!(detail["pricing_human"].is_object(), "{case}");
            assert_eq!(detail["endpoints"][0]["provider_name"], "Seed", "{case}");
            assert_eq!(
                detail["endpoints"][0]["pricing_human"]["prompt"], "$2/M tokens",
                "{case}"
            );

            if video_status == 200 {
                assert_eq!(
                    detail["video"]["pricing_skus"],
                    json!({"video_tokens": "0.000007"}),
                    "{case}"
                );
                assert!(detail.get("video_pricing_error").is_none(), "{case}");
            } else {
                assert!(
                    detail["video_pricing_error"]
                        .as_str()
                        .unwrap()
                        .contains("/videos/models"),
                    "{case}"
                );
                assert!(detail.get("video").is_none(), "{case}");
            }

            match image_status {
                200 => {
                    let endpoint = &detail["image"]["endpoints"][0];
                    assert_eq!(endpoint["supported_parameters"][0], "quality", "{case}");
                    assert_eq!(endpoint["pricing"][0]["cost_usd"], 0.00003, "{case}");
                    assert_eq!(
                        endpoint["pricing_human"][0], "output_image: $30/M tokens",
                        "{case}"
                    );
                    assert!(detail.get("image_pricing_error").is_none(), "{case}");
                }
                404 => {
                    assert!(detail.get("image").is_none(), "{case}");
                    assert!(detail.get("image_pricing_error").is_none(), "{case}");
                }
                _ => {
                    assert!(detail.get("image").is_none(), "{case}");
                    assert!(
                        detail["image_pricing_error"]
                            .as_str()
                            .unwrap()
                            .contains("/images/models"),
                        "{case}"
                    );
                }
            }
        }
    }
}
