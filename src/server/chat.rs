use std::collections::BTreeMap;

use rmcp::{
    ErrorData,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock},
    tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use crate::chat_gen;
use crate::image_gen;
use crate::openrouter::{JsonSchemaSpec, PdfOptions, Plugin, ResponseFormat, WebSearchOptions};
use crate::server::provider::ProviderRoutingArgs;
use crate::server::schema::{
    RequireFields, clean_list, de_lenient, de_opt_bool, de_opt_f64, de_opt_uint, non_blank,
    require_text, scalarize_nullable,
};

use super::OpenRouterServer;
use super::image::{ImageInput, check_image_input, resolve_image_inputs};
use super::media::{
    AudioInput, FileInput, InputKind, VideoInput, check_audio_input, check_count, check_file_input,
    check_video_input, resolve_audio_inputs, resolve_file_inputs, resolve_video_inputs,
};

const PDF_ENGINES: [&str; 3] = ["mistral-ocr", "cloudflare-ai", "native"];

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = RequireFields(&["prompt"]))]
pub(crate) struct ChatCompletionArgs {
    /// Chat model id, e.g. "openai/gpt-5.4".
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// The user message.
    #[serde(default)]
    pub prompt: Option<String>,
    /// System message.
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default)]
    pub images: Vec<ImageInput>,
    /// Longest-side cap in px for input images (default 1536).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(max = 4096))]
    pub max_image_dimension: Option<u32>,
    /// Documents such as PDFs (20 MiB each); see pdf_engine.
    #[serde(default)]
    pub files: Vec<FileInput>,
    /// Audio clips (25 MiB each).
    #[serde(default)]
    pub audio: Vec<AudioInput>,
    #[serde(default)]
    pub videos: Vec<VideoInput>,
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub temperature: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub max_tokens: Option<u64>,
    /// Provider support varies.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub seed: Option<u64>,
    /// Nucleus sampling cutoff, (0, 1].
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub top_p: Option<f64>,
    /// Provider support varies.
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 1))]
    pub top_k: Option<u32>,
    /// Up to 4 stop sequences.
    #[serde(default)]
    pub stop: Vec<String>,
    /// -2 to 2.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub frequency_penalty: Option<f64>,
    /// -2 to 2.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub presence_penalty: Option<f64>,
    /// "low", "medium", "high", "xhigh" or "max" (model support varies).
    #[serde(default)]
    pub verbosity: Option<String>,
    /// true = reply as a JSON object; the prompt should still ask for JSON.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub json_mode: Option<bool>,
    /// JSON Schema the reply must match (strict); a top-level "title" names it.
    /// Check supported_parameters for "structured_outputs".
    #[serde(default, deserialize_with = "de_lenient")]
    pub json_schema: BTreeMap<String, serde_json::Value>,
    /// OpenRouter web search plugin.
    #[serde(default, deserialize_with = "de_lenient")]
    pub web_search: WebSearchArgs,
    /// PDF parser for files: "mistral-ocr" (OCR, paid per page), "cloudflare-ai"
    /// (free, text PDFs) or "native" (the model's own file input).
    #[serde(default)]
    pub pdf_engine: Option<String>,
    /// "max", "xhigh", "high", "medium", "low", "minimal" or "none"; omit for the
    /// model default. Accepted values vary (reasoning.supported_efforts in
    /// describe_model). Reasoning bills as output tokens.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Reasoning token budget, for models that take one instead of an effort.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub reasoning_max_tokens: Option<u64>,
    /// true = reason, but leave the reasoning text out of the result.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub reasoning_exclude: Option<bool>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct WebSearchArgs {
    /// true = attach with defaults. Any other field also attaches it; false with
    /// other fields set is an error.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub enabled: Option<bool>,
    /// "native", "exa", "firecrawl", "parallel" or "perplexity"; default native
    /// when the model has one, else exa.
    #[serde(default)]
    pub engine: Option<String>,
    /// Plugin mode, e.g. "auto".
    #[serde(default)]
    pub mode: Option<String>,
    /// Results fed to the model (upstream default 5).
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub max_results: Option<u32>,
    /// Text that introduces the results to the model.
    #[serde(default)]
    pub search_prompt: Option<String>,
    /// Only these domains; wildcards like "*.substack.com" work.
    #[serde(default)]
    pub include_domains: Vec<String>,
    /// Never these domains. Only Exa accepts both lists at once.
    #[serde(default)]
    pub exclude_domains: Vec<String>,
    /// "low", "medium" or "high"; affects price.
    #[serde(default)]
    pub search_context_size: Option<String>,
}

impl WebSearchArgs {
    pub(crate) fn into_wire(self) -> Result<(Option<Plugin>, Option<WebSearchOptions>), ErrorData> {
        let engine = non_blank(self.engine);
        let mode = non_blank(self.mode);
        let search_prompt = non_blank(self.search_prompt);
        let include_domains = clean_list(self.include_domains);
        let exclude_domains = clean_list(self.exclude_domains);
        let search_context_size = non_blank(self.search_context_size);
        let any_set = engine.is_some()
            || mode.is_some()
            || self.max_results.is_some()
            || search_prompt.is_some()
            || !include_domains.is_empty()
            || !exclude_domains.is_empty()
            || search_context_size.is_some();
        match self.enabled {
            Some(false) if any_set => {
                return Err(ErrorData::invalid_params(
                    "web_search.enabled is false but other web_search fields are set; \
                     drop them or set enabled to true",
                    None,
                ));
            }
            Some(false) => return Ok((None, None)),
            None if !any_set => return Ok((None, None)),
            _ => {}
        }
        let plugin = Plugin::Web {
            engine,
            mode,
            max_results: self.max_results,
            search_prompt,
            include_domains,
            exclude_domains,
        };
        let options = search_context_size.map(|search_context_size| WebSearchOptions {
            search_context_size,
        });
        Ok((Some(plugin), options))
    }
}

pub(crate) fn response_format(
    json_mode: Option<bool>,
    json_schema: BTreeMap<String, serde_json::Value>,
) -> Result<Option<ResponseFormat>, ErrorData> {
    if json_schema.is_empty() {
        return Ok(json_mode
            .unwrap_or(false)
            .then_some(ResponseFormat::JsonObject));
    }
    if json_mode == Some(true) {
        return Err(ErrorData::invalid_params(
            "json_mode and json_schema are mutually exclusive: json_schema already asks \
             for structured JSON output",
            None,
        ));
    }
    let name = json_schema
        .get("title")
        .and_then(|t| t.as_str())
        .map(schema_name)
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "response".to_string());
    Ok(Some(ResponseFormat::JsonSchema {
        json_schema: JsonSchemaSpec {
            name,
            strict: true,
            schema: serde_json::Value::Object(json_schema.into_iter().collect()),
        },
    }))
}

const MAX_SCHEMA_NAME_CHARS: usize = 64;

/// OpenRouter accepts only `[A-Za-z0-9_-]{1,64}` as `json_schema.name`.
fn schema_name(title: &str) -> String {
    title
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .take(MAX_SCHEMA_NAME_CHARS)
        .collect()
}

pub(crate) fn file_parser_plugin(pdf_engine: Option<String>) -> Result<Option<Plugin>, ErrorData> {
    let Some(engine) = non_blank(pdf_engine).map(|e| e.to_ascii_lowercase()) else {
        return Ok(None);
    };
    if !PDF_ENGINES.contains(&engine.as_str()) {
        return Err(ErrorData::invalid_params(
            format!(
                "pdf_engine must be one of {}; got {engine:?}",
                PDF_ENGINES.join(", ")
            ),
            None,
        ));
    }
    Ok(Some(Plugin::FileParser {
        pdf: PdfOptions { engine },
    }))
}

/// OpenRouter documents `reasoning.effort` and `reasoning.max_tokens` as mutually exclusive.
fn check_reasoning(effort: Option<&str>, max_tokens: Option<u64>) -> Result<(), ErrorData> {
    if effort.is_some() && max_tokens.is_some() {
        return Err(ErrorData::invalid_params(
            "reasoning_effort and reasoning_max_tokens are mutually exclusive; pass one",
            None,
        ));
    }
    Ok(())
}

fn typed_annotation(raw: &serde_json::Value) -> serde_json::Value {
    if raw["type"] != "url_citation" {
        return raw.clone();
    }
    let citation = &raw["url_citation"];
    let mut out = json!({"type": "url_citation"});
    for key in ["url", "title", "content", "start_index", "end_index"] {
        if let Some(v) = citation.get(key).filter(|v| !v.is_null()) {
            out[key] = v.clone();
        }
    }
    out
}

fn result_meta(result: &chat_gen::ChatResult) -> Option<String> {
    let reasoning = result
        .reasoning
        .as_deref()
        .map(str::trim)
        .filter(|r| !r.is_empty());
    let truncated = result.finish_reason.as_deref().is_some_and(|f| f != "stop");
    if result.generation_id.is_none()
        && reasoning.is_none()
        && result.annotations.is_empty()
        && !truncated
    {
        return None;
    }
    let mut meta = json!({});
    if let Some(id) = &result.generation_id {
        meta["generation_id"] = json!(id);
    }
    if let Some(r) = reasoning {
        meta["reasoning"] = json!(r);
    }
    if !result.annotations.is_empty() {
        meta["annotations"] = json!(
            result
                .annotations
                .iter()
                .map(typed_annotation)
                .collect::<Vec<_>>()
        );
    }
    if let Some(f) = &result.finish_reason {
        meta["finish_reason"] = json!(f);
    }
    if result.prompt_tokens.is_some() || result.completion_tokens.is_some() {
        meta["usage"] = json!({});
        if let Some(p) = result.prompt_tokens {
            meta["usage"]["prompt_tokens"] = json!(p);
        }
        if let Some(c) = result.completion_tokens {
            meta["usage"]["completion_tokens"] = json!(c);
        }
    }
    serde_json::to_string_pretty(&meta).ok()
}

#[tool_router(router = chat_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Send one prompt to any OpenRouter chat model and return its text reply \
        (synchronous). Use it to hand a sub-task to a different model than the host. Find \
        models: list_models; for media input add input_modalities=image|file|audio|video. \
        Requires model and prompt. Not together: json_mode and json_schema; reasoning_effort \
        and reasoning_max_tokens. Media inputs (images, files, audio, videos; up to 16 per \
        list) follow the prompt in that order. Each kind is rejected only when the catalog says \
        the model does not accept it; unknown capabilities pass. Decisions models (TypeSafe \
        Jev) cannot be used here; use make_decisions. Returns the reply text, then a JSON \
        block with generation_id and, when present, reasoning, annotations (web citations: \
        url, title, content, start_index, end_index), finish_reason (\"length\" = truncated) \
        and prompt/completion token counts.",
        annotations(
            title = "Chat Completion",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn chat_completion(
        &self,
        Parameters(args): Parameters<ChatCompletionArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let prompt = require_text(
            "chat_completion",
            "text",
            "prompt (the user message)",
            args.prompt,
        )?;

        let reasoning_effort = non_blank(args.reasoning_effort);
        check_reasoning(reasoning_effort.as_deref(), args.reasoning_max_tokens)?;
        let response_format = response_format(args.json_mode, args.json_schema)?;
        let (web_plugin, web_search_options) = args.web_search.into_wire()?;
        let pdf_plugin = file_parser_plugin(args.pdf_engine)?;
        let plugins: Vec<Plugin> = web_plugin.into_iter().chain(pdf_plugin).collect();
        let provider = args.provider.into_routing()?;

        check_inputs(InputKind::Image, &args.images, check_image_input)?;
        check_inputs(InputKind::File, &args.files, check_file_input)?;
        check_inputs(InputKind::Audio, &args.audio, check_audio_input)?;
        check_inputs(InputKind::Video, &args.videos, check_video_input)?;
        let present_kinds: Vec<InputKind> = [
            (InputKind::Image, args.images.is_empty()),
            (InputKind::File, args.files.is_empty()),
            (InputKind::Audio, args.audio.is_empty()),
            (InputKind::Video, args.videos.is_empty()),
        ]
        .into_iter()
        .filter_map(|(kind, empty)| (!empty).then_some(kind))
        .collect();
        if !present_kinds.is_empty() {
            let modalities = self.input_modalities(&args.model).await;
            for kind in present_kinds {
                check_modality(&args.model, &modalities, kind)?;
            }
        }
        let images = resolve_image_inputs(args.images).await?;
        let files = resolve_file_inputs(args.files).await?;
        let audio = resolve_audio_inputs(args.audio).await?;
        let videos = resolve_video_inputs(args.videos).await?;
        let max_dim = if images.is_empty() {
            0
        } else {
            image_gen::resolve_max_dimension(args.max_image_dimension)
        };

        let system = non_blank(args.system);
        let verbosity = non_blank(args.verbosity);
        let outcome = chat_gen::complete(
            &self.client,
            chat_gen::ChatInputs {
                model: &args.model,
                system: system.as_deref(),
                prompt: &prompt,
                temperature: args.temperature,
                max_tokens: args.max_tokens,
                images: &images,
                max_image_dimension: max_dim,
                files,
                audio,
                videos,
                reasoning_effort: reasoning_effort.as_deref(),
                reasoning_max_tokens: args.reasoning_max_tokens,
                reasoning_exclude: args.reasoning_exclude,
                seed: args.seed,
                top_p: args.top_p,
                top_k: args.top_k,
                stop: &args.stop,
                frequency_penalty: args.frequency_penalty,
                presence_penalty: args.presence_penalty,
                verbosity: verbosity.as_deref(),
                response_format,
                plugins,
                web_search_options,
                provider,
            },
        )
        .await;
        let decisions_model = outcome.as_ref().is_err_and(is_decisions_model_rejection);
        self.finish_chat_call(&args.model, outcome)
            .await
            .map_err(|mut err| {
                if decisions_model {
                    err.message = format!(
                        "{} Use the make_decisions tool for this model.",
                        err.message
                    )
                    .into();
                }
                err
            })
    }

    pub(crate) async fn finish_chat_call(
        &self,
        model: &str,
        outcome: anyhow::Result<chat_gen::ChatResult>,
    ) -> Result<CallToolResult, ErrorData> {
        self.finish_text_call(
            model,
            outcome,
            |r| r.cost,
            |result| {
                let meta = result_meta(&result);
                let mut blocks = vec![ContentBlock::text(result.text)];
                blocks.extend(meta.map(ContentBlock::text));
                Ok(CallToolResult::success(blocks))
            },
        )
        .await
    }

    async fn input_modalities(&self, model: &str) -> Vec<String> {
        if let Some(cached) = self.model_caps.lock().await.get(model).cloned() {
            return cached;
        }
        let modalities = self
            .client
            .model_input_modalities(model)
            .await
            .unwrap_or_default();
        if !modalities.is_empty() {
            self.model_caps
                .lock()
                .await
                .insert(model.to_string(), modalities.clone());
        }
        modalities
    }
}

fn check_inputs<T>(
    kind: InputKind,
    inputs: &[T],
    check: fn(&T) -> Result<(), ErrorData>,
) -> Result<(), ErrorData> {
    check_count(kind, inputs.len())?;
    inputs.iter().try_for_each(check)
}

fn check_modality(model: &str, modalities: &[String], kind: InputKind) -> Result<(), ErrorData> {
    let noun = kind.noun();
    if !modalities.is_empty() && !modalities.iter().any(|m| m == noun) {
        return Err(ErrorData::invalid_params(
            format!(
                "model '{model}' does not accept {noun} input (input modalities: [{}]). \
                 Use list_models with input_modalities={noun} to find a model that does.",
                modalities.join(", ")
            ),
            None,
        ));
    }
    Ok(())
}

/// OpenRouter's 400 for a decisions model on /chat/completions says "decisions model".
fn is_decisions_model_rejection(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<crate::openrouter::HttpFailure>()
        .is_some_and(|failure| {
            failure.status == reqwest::StatusCode::BAD_REQUEST
                && failure
                    .body
                    .to_ascii_lowercase()
                    .contains("decisions model")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json, valid_png_b64};
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn args(model: &str, prompt: &str) -> ChatCompletionArgs {
        ChatCompletionArgs {
            model: model.to_string(),
            prompt: Some(prompt.to_string()),
            ..Default::default()
        }
    }

    fn one_image() -> Vec<ImageInput> {
        vec![ImageInput {
            path: None,
            url: None,
            base64: Some(valid_png_b64()),
            label: None,
        }]
    }

    async fn mock_chat(expected: serde_json::Value) -> MockServer {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(expected))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "ok"}}]
            })))
            .mount(&mock)
            .await;
        mock
    }

    async fn sent_body(args: ChatCompletionArgs) -> serde_json::Value {
        let mock = mock_chat(serde_json::json!({})).await;
        server_for(mock.uri())
            .chat_completion(Parameters(args))
            .await
            .unwrap();
        mock.received_requests().await.unwrap()[0]
            .body_json()
            .unwrap()
    }

    async fn mock_model_modalities(mock: &MockServer, id: &str, input_modalities: &[&str]) {
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{
                    "id": id,
                    "architecture": { "input_modalities": input_modalities }
                }]
            })))
            .mount(mock)
            .await;
    }

    #[tokio::test]
    async fn chat_completion_returns_model_text() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "model": "openai/gpt-5.4",
                "temperature": 0.5,
                "max_tokens": 64,
                "messages": [
                    {"role": "system", "content": "be terse"},
                    {"role": "user", "content": "say hi"}
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "hello back"}, "finish_reason": "stop"}],
                "usage": {"cost": 0.0012, "prompt_tokens": 5, "completion_tokens": 2}
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server
            .chat_completion(Parameters(ChatCompletionArgs {
                system: Some("be terse".to_string()),
                temperature: Some(0.5),
                max_tokens: Some(64),
                ..args("openai/gpt-5.4", "say hi")
            }))
            .await
            .unwrap();
        let v = serde_json::to_value(&res).unwrap();
        assert_eq!(v["content"][0]["text"], "hello back");
        assert_eq!(v["content"].as_array().unwrap().len(), 1, "{v}");

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["text_generations"], 1);
    }

    #[tokio::test]
    async fn chat_completion_forwards_request_controls() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        });
        let cases = [
            (
                "defaults send no optional controls",
                serde_json::json!({}),
                serde_json::json!({
                    "reasoning": null, "seed": null, "top_p": null, "top_k": null, "stop": null,
                    "frequency_penalty": null, "presence_penalty": null, "verbosity": null,
                    "response_format": null, "plugins": null, "web_search_options": null,
                    "provider": null
                }),
            ),
            (
                "reasoning effort none",
                serde_json::json!({"reasoning_effort": "none"}),
                serde_json::json!({"reasoning": {"effort": "none"}}),
            ),
            (
                "reasoning effort high",
                serde_json::json!({"reasoning_effort": "high"}),
                serde_json::json!({"reasoning": {"effort": "high"}}),
            ),
            (
                "reasoning budget and exclude",
                serde_json::json!({"reasoning_max_tokens": 2000, "reasoning_exclude": true}),
                serde_json::json!({"reasoning": {"max_tokens": 2000, "exclude": true}}),
            ),
            (
                "sampling controls",
                serde_json::json!({
                    "seed": 42, "top_p": 0.9, "top_k": 40, "stop": ["END", "STOP"],
                    "frequency_penalty": 0.5, "presence_penalty": -0.25, "verbosity": "low"
                }),
                serde_json::json!({
                    "seed": 42, "top_p": 0.9, "top_k": 40, "stop": ["END", "STOP"],
                    "frequency_penalty": 0.5, "presence_penalty": -0.25, "verbosity": "low"
                }),
            ),
            (
                "whitespace stop sequences kept, empty ones dropped",
                serde_json::json!({"stop": ["\n", "", "\n\n"]}),
                serde_json::json!({"stop": ["\n", "\n\n"]}),
            ),
            (
                "provider routing with a stringified bool",
                serde_json::json!({"provider": {
                    "order": ["anthropic", "google-vertex"], "allow_fallbacks": "false"
                }}),
                serde_json::json!({"provider": {
                    "order": ["anthropic", "google-vertex"], "allow_fallbacks": false
                }}),
            ),
            (
                "provider options",
                serde_json::json!({"provider": {
                    "only": ["openai"], "options": {"openai": {"max_tokens": 50}}
                }}),
                serde_json::json!({"provider": {
                    "only": ["openai"], "options": {"openai": {"max_tokens": 50}}
                }}),
            ),
            (
                "json_schema",
                serde_json::json!({"json_schema": schema}),
                serde_json::json!({"response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "response", "strict": true, "schema": schema}
                }}),
            ),
            (
                "json_schema title names the format",
                serde_json::json!({"json_schema": {"title": "Answer", "type": "object"}}),
                serde_json::json!({"response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "Answer", "strict": true,
                        "schema": {"title": "Answer", "type": "object"}
                    }
                }}),
            ),
            (
                "json_mode",
                serde_json::json!({"json_mode": true}),
                serde_json::json!({"response_format": {"type": "json_object"}}),
            ),
            (
                "json_mode off",
                serde_json::json!({"json_mode": false}),
                serde_json::json!({"response_format": null}),
            ),
            (
                "web search with options",
                serde_json::json!({"web_search": {
                    "engine": "exa", "max_results": "3",
                    "include_domains": ["example.com", " "],
                    "search_context_size": "high"
                }}),
                serde_json::json!({
                    "plugins": [{
                        "id": "web", "engine": "exa", "max_results": 3,
                        "include_domains": ["example.com"]
                    }],
                    "web_search_options": {"search_context_size": "high"}
                }),
            ),
            (
                "web search enabled without options",
                serde_json::json!({"web_search": {"enabled": true}}),
                serde_json::json!({"plugins": [{"id": "web"}], "web_search_options": null}),
            ),
            (
                "pdf engine is normalized",
                serde_json::json!({"pdf_engine": " Mistral-OCR "}),
                serde_json::json!({"plugins": [
                    {"id": "file-parser", "pdf": {"engine": "mistral-ocr"}}
                ]}),
            ),
            (
                "pdf engine follows the web plugin",
                serde_json::json!({"pdf_engine": "native", "web_search": {"enabled": true}}),
                serde_json::json!({"plugins": [
                    {"id": "web"}, {"id": "file-parser", "pdf": {"engine": "native"}}
                ]}),
            ),
        ];
        for (case, extra, want) in cases {
            let mut input = serde_json::json!({"model": "m", "prompt": "hi"});
            for (key, value) in extra.as_object().unwrap() {
                input[key] = value.clone();
            }
            let body = sent_body(serde_json::from_value(input).unwrap()).await;
            for (key, value) in want.as_object().unwrap() {
                if value.is_null() {
                    assert!(body.get(key).is_none(), "{case}: {key} leaked into {body}");
                } else {
                    assert_eq!(&body[key], value, "{case}: {key}");
                }
            }
        }
    }

    #[tokio::test]
    async fn chat_completion_rejects_invalid_arguments_before_any_call() {
        let cases: [(&str, serde_json::Value, &[&str]); 7] = [
            (
                "blank prompt",
                serde_json::json!({"prompt": "   "}),
                &["prompt", "no defaults"],
            ),
            (
                "reasoning effort with a reasoning budget",
                serde_json::json!({"reasoning_effort": "high", "reasoning_max_tokens": 2000}),
                &["reasoning_effort", "reasoning_max_tokens"],
            ),
            (
                "unsupported provider sort",
                serde_json::json!({"provider": {"sort": "cheapest"}}),
                &["sort"],
            ),
            (
                "json_mode with json_schema",
                serde_json::json!({"json_mode": true, "json_schema": {"type": "object"}}),
                &["json_mode", "json_schema"],
            ),
            (
                "web search options while disabled",
                serde_json::json!({"web_search": {"enabled": false, "engine": "exa"}}),
                &["enabled"],
            ),
            (
                "unknown pdf engine",
                serde_json::json!({"pdf_engine": "tesseract"}),
                &["pdf_engine", "mistral-ocr"],
            ),
            (
                "file without data",
                serde_json::json!({"files": [{"filename": "a.pdf"}]}),
                &["exactly one of"],
            ),
        ];
        let mock = MockServer::start().await;
        let server = server_for(mock.uri());
        for (case, extra, needles) in cases {
            let mut input = serde_json::json!({"model": "m", "prompt": "hi"});
            for (key, value) in extra.as_object().unwrap() {
                input[key] = value.clone();
            }
            let err = server
                .chat_completion(Parameters(serde_json::from_value(input).unwrap()))
                .await
                .unwrap_err();
            for needle in needles {
                assert!(err.message.contains(needle), "{case}: {}", err.message);
            }
        }
        assert!(mock.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn json_schema_name_is_made_valid_from_the_title() {
        let name = |title: serde_json::Value| {
            let schema = BTreeMap::from([("title".to_string(), title)]);
            match response_format(None, schema).unwrap() {
                Some(ResponseFormat::JsonSchema { json_schema }) => json_schema.name,
                other => panic!("expected a json_schema format, got {other:?}"),
            }
        };
        assert_eq!(name(serde_json::json!("Weather Report")), "Weather_Report");
        assert_eq!(name(serde_json::json!("math-answer_2")), "math-answer_2");
        assert_eq!(name(serde_json::json!("x".repeat(80))).len(), 64);
        assert_eq!(name(serde_json::json!("  ")), "response");
        assert_eq!(name(serde_json::json!(42)), "response");
    }

    #[tokio::test]
    async fn chat_completion_points_a_decisions_model_at_make_decisions() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({"model": "typesafe/jev-1.13"})))
            .respond_with(ResponseTemplate::new(400).set_body_json(serde_json::json!({
                "error": {"code": 400, "message": "typesafe/jev-1.13 is a decisions model and cannot be used with the chat/completions endpoint."}
            })))
            .mount(&mock)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(400).set_body_string("bad request"))
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let err = server
            .chat_completion(Parameters(args("typesafe/jev-1.13", "hi")))
            .await
            .unwrap_err();
        assert!(err.message.contains("decisions model"), "{}", err.message);
        assert!(err.message.contains("make_decisions"), "{}", err.message);
        let err = server
            .chat_completion(Parameters(args("other/model", "hi")))
            .await
            .unwrap_err();
        assert!(!err.message.contains("make_decisions"), "{}", err.message);
    }

    #[tokio::test]
    async fn chat_completion_reports_metadata_after_the_text() {
        let cases = [
            (
                "plain reply",
                "gen-plain",
                serde_json::json!({
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
                }),
                "ok",
                serde_json::json!({"generation_id": "gen-plain", "finish_reason": "stop"}),
            ),
            (
                "reasoning, annotations and truncation",
                "gen-c1",
                serde_json::json!({
                    "choices": [{
                        "finish_reason": "length",
                        "message": {
                            "content": "The answer",
                            "reasoning": "Let me think.",
                            "annotations": [
                                {"type": "url_citation", "url_citation": {
                                    "url": "https://example.com/a", "title": "A", "content": "snippet",
                                    "start_index": 0, "end_index": 3, "extra": "dropped"
                                }},
                                {"type": "file", "file": {"hash": "abc"}}
                            ]
                        }
                    }],
                    "usage": {"cost": 0.01, "prompt_tokens": 12, "completion_tokens": 34}
                }),
                "The answer",
                serde_json::json!({
                    "generation_id": "gen-c1",
                    "reasoning": "Let me think.",
                    "finish_reason": "length",
                    "usage": {"prompt_tokens": 12, "completion_tokens": 34},
                    "annotations": [
                        {
                            "type": "url_citation", "url": "https://example.com/a", "title": "A",
                            "content": "snippet", "start_index": 0, "end_index": 3
                        },
                        {"type": "file", "file": {"hash": "abc"}}
                    ]
                }),
            ),
        ];
        for (case, generation_id, reply, text, want_meta) in cases {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-generation-id", generation_id)
                        .set_body_json(reply),
                )
                .mount(&mock)
                .await;
            let res = server_for(mock.uri())
                .chat_completion(Parameters(args("m", "hi")))
                .await
                .unwrap();
            let v = serde_json::to_value(&res).unwrap();
            assert_eq!(v["content"][0]["text"], text, "{case}");
            let meta: serde_json::Value =
                serde_json::from_str(v["content"][1]["text"].as_str().unwrap()).unwrap();
            assert_eq!(meta, want_meta, "{case}");
        }
    }

    #[test]
    fn chat_completion_is_annotated_read_only() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let tool = server
            .tool_router
            .list_all()
            .into_iter()
            .find(|t| t.name == "chat_completion")
            .expect("chat_completion is registered");
        assert_eq!(tool.annotations.and_then(|a| a.read_only_hint), Some(true));
    }

    #[tokio::test]
    async fn chat_completion_sends_an_image_unless_the_model_is_known_text_only() {
        let cases = [
            (
                "vision model",
                "google/gemini-2.5-flash",
                serde_json::json!({
                    "id": "google/gemini-2.5-flash",
                    "architecture": {"input_modalities": ["text", "image"]}
                }),
            ),
            (
                "unknown modalities",
                "obscure/vision-model",
                serde_json::json!({"id": "obscure/vision-model"}),
            ),
            (
                "capability lookup misses",
                "google/gemini-2.5-flash:nitro",
                serde_json::json!({
                    "id": "some/other-model",
                    "architecture": {"input_modalities": ["text"]}
                }),
            ),
        ];
        for (case, model, catalog_entry) in cases {
            let mock = MockServer::start().await;
            Mock::given(method("GET"))
                .and(path("/models"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({"data": [catalog_entry]})),
                )
                .mount(&mock)
                .await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(body_partial_json(serde_json::json!({
                    "model": model,
                    "messages": [
                        {"role": "user", "content": [
                            {"type": "text"},
                            {"type": "image_url"}
                        ]}
                    ]
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "choices": [{"message": {"content": "a tiny blue square"}}]
                })))
                .mount(&mock)
                .await;
            let res = server_for(mock.uri())
                .chat_completion(Parameters(ChatCompletionArgs {
                    images: one_image(),
                    ..args(model, "what is this?")
                }))
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let v = serde_json::to_value(&res).unwrap();
            assert_eq!(v["content"][0]["text"], "a tiny blue square", "{case}");
        }
    }

    async fn mock_omni_model(mock: &MockServer, id: &str) {
        mock_model_modalities(mock, id, &["text", "image", "file", "audio", "video"]).await;
    }

    #[tokio::test]
    async fn chat_completion_sends_file_audio_and_video_parts_in_order() {
        let mock = MockServer::start().await;
        mock_omni_model(&mock, "google/gemini-2.5-pro").await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "summarize"},
                    {"type": "image_url"},
                    {"type": "file", "file": {"filename": "doc.pdf"}},
                    {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}},
                    {"type": "video_url", "video_url": {
                        "url": "https://example.com/v.mp4", "processing": "agentic"}}
                ]}]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "done"}}]
            })))
            .mount(&mock)
            .await;
        let pdf_b64 =
            base64::Engine::encode(&base64::engine::general_purpose::STANDARD, b"%PDF-1.4 fake");
        let args: ChatCompletionArgs = serde_json::from_value(serde_json::json!({
            "model": "google/gemini-2.5-pro",
            "prompt": "summarize",
            "images": [{"base64": valid_png_b64()}],
            "files": [{"base64": pdf_b64, "filename": "doc.pdf"}],
            "audio": [{"base64": "data:audio/mp3;base64,QUJD"}],
            "videos": [{"url": "https://example.com/v.mp4", "processing": "agentic"}]
        }))
        .unwrap();
        let res = server_for(mock.uri())
            .chat_completion(Parameters(args))
            .await
            .unwrap();
        assert_eq!(
            serde_json::to_value(&res).unwrap()["content"][0]["text"],
            "done"
        );
        let sent: serde_json::Value = mock
            .received_requests()
            .await
            .unwrap()
            .iter()
            .find(|r| r.url.path() == "/chat/completions")
            .unwrap()
            .body_json()
            .unwrap();
        let parts = sent["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 5, "{parts:?}");
        assert!(
            parts[2]["file"]["file_data"]
                .as_str()
                .unwrap()
                .starts_with("data:application/pdf;base64,"),
            "{}",
            parts[2]
        );
    }

    #[tokio::test]
    async fn chat_completion_checks_all_inputs_before_one_catalog_lookup() {
        let mock = MockServer::start().await;
        mock_model_modalities(&mock, "text/only", &["text"]).await;
        let server = server_for(mock.uri());
        let malformed: ChatCompletionArgs = serde_json::from_value(serde_json::json!({
            "model": "text/only", "prompt": "hi",
            "images": [{"base64": valid_png_b64()}],
            "files": [{"filename": "a.pdf"}]
        }))
        .unwrap();
        let err = server
            .chat_completion(Parameters(malformed))
            .await
            .unwrap_err();
        assert!(err.message.contains("exactly one of"), "{}", err.message);
        assert!(mock.received_requests().await.unwrap().is_empty());

        let mock = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "id": "obscure/model" }]
            })))
            .expect(1)
            .mount(&mock)
            .await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "choices": [{"message": {"content": "ok"}}]
            })))
            .mount(&mock)
            .await;
        let all_kinds: ChatCompletionArgs = serde_json::from_value(serde_json::json!({
            "model": "obscure/model", "prompt": "hi",
            "images": [{"base64": valid_png_b64()}],
            "files": [{"base64": "JVBERi0=", "filename": "a.pdf"}],
            "audio": [{"base64": "QUJD", "format": "mp3"}],
            "videos": [{"url": "https://example.com/v.mp4"}]
        }))
        .unwrap();
        server_for(mock.uri())
            .chat_completion(Parameters(all_kinds))
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn chat_completion_gates_each_input_modality() {
        let mock = MockServer::start().await;
        mock_model_modalities(&mock, "openai/gpt-5.4", &["text"]).await;
        let server = server_for(mock.uri());
        let cases = [
            (
                serde_json::json!({"images": [{"base64": valid_png_b64()}]}),
                "image",
            ),
            (
                serde_json::json!({"files": [{"base64": "JVBERi0=", "filename": "a.pdf"}]}),
                "file",
            ),
            (
                serde_json::json!({"audio": [{"base64": "QUJD", "format": "mp3"}]}),
                "audio",
            ),
            (
                serde_json::json!({"videos": [{"url": "https://example.com/v.mp4"}]}),
                "video",
            ),
        ];
        for (extra, kind) in cases {
            let mut v = serde_json::json!({"model": "openai/gpt-5.4", "prompt": "hi"});
            for (k, val) in extra.as_object().unwrap() {
                v[k] = val.clone();
            }
            let args: ChatCompletionArgs = serde_json::from_value(v).unwrap();
            let err = server.chat_completion(Parameters(args)).await.unwrap_err();
            assert!(
                err.message
                    .contains(&format!("does not accept {kind} input")),
                "{kind}: {}",
                err.message
            );
            assert!(
                err.message.contains(&format!("input_modalities={kind}")),
                "{kind}: {}",
                err.message
            );
        }
        assert!(
            mock.received_requests()
                .await
                .unwrap()
                .iter()
                .all(|r| r.url.path() == "/models")
        );
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["text_generations"], 0);
    }

    #[test]
    fn nested_blocks_are_optional_refs_and_json_schema_is_an_open_object() {
        let schema = crate::server::schema::schema_json::<ChatCompletionArgs>();
        assert_eq!(
            schema["properties"]["web_search"]["$ref"],
            serde_json::json!("#/$defs/WebSearchArgs")
        );
        assert_eq!(
            schema["properties"]["provider"]["$ref"],
            serde_json::json!("#/$defs/ProviderRoutingArgs")
        );
        for (field, def) in [
            ("images", "ImageInput"),
            ("files", "FileInput"),
            ("audio", "AudioInput"),
            ("videos", "VideoInput"),
        ] {
            let prop = &schema["properties"][field];
            assert_eq!(prop["type"], "array", "{field}: {prop}");
            assert_eq!(
                prop["items"]["$ref"],
                serde_json::json!(format!("#/$defs/{def}")),
                "{field}: {prop}"
            );
            assert!(schema["$defs"][def].is_object(), "{def} missing");
        }
        assert_eq!(schema["properties"]["json_schema"]["type"], "object");
        assert_eq!(
            schema["properties"]["json_schema"]["additionalProperties"],
            true
        );
        let required = schema["required"].as_array().cloned().unwrap_or_default();
        for name in ["web_search", "provider", "json_schema", "stop"] {
            assert!(!required.contains(&serde_json::json!(name)), "{required:?}");
        }
        crate::server::schema::assert_client_safe_schema(&schema, "ChatCompletionArgs");
    }
}
