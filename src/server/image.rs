use rmcp::{
    ErrorData, RoleServer, handler::server::wrapper::Parameters, model::CallToolResult,
    service::RequestContext, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use crate::image_gen::{self, GenerateRequest};
use crate::server::naming;
use crate::server::provider::{ImageProviderArgs, ProviderRoutingArgs};
use crate::server::result::{
    DEFAULT_WAIT_SECONDS, attach_warnings_errors, client_wants_inline_previews,
    invalid_params_from, resolve_wait_seconds,
};
use crate::server::schema::{
    AtLeastOneOf, de_lenient, de_opt_f64, de_opt_uint, non_blank, require_all, scalarize_nullable,
};
use crate::tasks::TaskKind;

use super::OpenRouterServer;
use super::media;

/// Exactly one of path, url, or base64.
#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = AtLeastOneOf(&["path", "url", "base64"]))]
pub(crate) struct ImageInput {
    /// Local file (png/jpeg/webp/gif/svg).
    #[serde(default)]
    pub path: Option<String>,
    /// HTTP(S) URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Data URL or raw base64.
    #[serde(default)]
    pub base64: Option<String>,
    /// Reference name shown to the model (ignored by chat_completion).
    #[serde(default)]
    pub label: Option<String>,
}

pub(crate) fn check_image_input(img: &ImageInput) -> Result<(), ErrorData> {
    media::check_exactly_one(
        media::InputKind::Image,
        img.path.as_deref(),
        img.url.as_deref(),
        img.base64.as_deref(),
    )
}

async fn resolve_image_input(img: ImageInput) -> Result<image_gen::InputImage, ErrorData> {
    let label = img.label;
    let resolved = media::resolve_source(
        media::InputKind::Image,
        img.path,
        img.url,
        img.base64,
        crate::resources::MAX_IMAGE_BYTES,
    )
    .await?;
    Ok(match resolved {
        media::Resolved::Path(p) => image_gen::InputImage::from_path(p, label),
        media::Resolved::Bytes(b) => image_gen::InputImage::inline(b.bytes, b.name, label),
    })
}

pub(crate) async fn resolve_image_inputs(
    images: Vec<ImageInput>,
) -> Result<Vec<image_gen::InputImage>, ErrorData> {
    media::check_count(media::InputKind::Image, images.len())?;
    let mut total = 0usize;
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        let input = resolve_image_input(img).await?;
        if let image_gen::ImageSource::Inline { bytes, .. } = &input.source {
            total += bytes.len();
            if total > crate::resources::MAX_IMAGE_TOTAL_BYTES {
                return Err(ErrorData::invalid_params(
                    format!(
                        "input images exceed {} MiB in total",
                        crate::resources::MAX_IMAGE_TOTAL_BYTES / (1024 * 1024)
                    ),
                    None,
                ));
            }
        }
        out.push(input);
    }
    Ok(out)
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct GenerateImageArgs {
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Image description, or the edit instruction when `images` is given.
    pub prompt: String,
    /// E.g. "1:1", "16:9", "9:16", "4:3", "3:2", "21:9".
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    /// Resolution tier, not pixels: "512" (or "0.5K"), "768", "1K", "1.5K", "2K", "4K", or "8K".
    #[serde(default)]
    pub image_size: Option<String>,
    /// Pixels as "WIDTHxHEIGHT" (e.g. "2048x2048") or a tier (e.g. "2K").
    #[serde(default)]
    pub size: Option<String>,
    /// Provider support varies.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub seed: Option<u64>,
    /// Images to edit or condition on (max 16).
    #[serde(default)]
    pub images: Vec<ImageInput>,
    /// Longest-side cap in px for input images (default 1536; env OPENROUTER_IMAGE_MAX_DIMENSION).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(max = 4096))]
    pub max_image_dimension: Option<u32>,
    /// Parallel seed-stepped variants (default 1), saved as <output>-var-<seed>-<index> with one manifest.
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 1, max = 16))]
    pub variants: Option<usize>,
    /// Seconds to wait before returning a pending task_id (default 10).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 1, max = 60))]
    pub wait_seconds: Option<u64>,
    /// Save path; omit for an auto-named file in OPENROUTER_MCP_OUTPUT_DIR. Base name for variants.
    #[serde(default)]
    pub output: Option<String>,
    /// "auto", "low", "medium", "high", "xhigh", or "max".
    #[serde(default)]
    pub quality: Option<String>,
    /// "png", "jpeg", "webp", "svg", or "gif" (animation, select models).
    #[serde(default)]
    pub output_format: Option<String>,
    /// "auto", "transparent", or "opaque".
    #[serde(default)]
    pub background: Option<String>,
    /// webp/jpeg only.
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 0, max = 100))]
    pub output_compression: Option<u32>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ImageProviderArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct DescribeImageArgs {
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Images to describe (max 16).
    #[schemars(length(min = 1))]
    pub images: Vec<ImageInput>,
    /// Instruction or question; defaults to a detailed description.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Longest-side cap in px for input images (default 1536).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(max = 4096))]
    pub max_image_dimension: Option<u32>,
    /// "max", "xhigh", "high", "medium", "low", "minimal", or "none"; per-model support is in reasoning.supported_efforts (list_models/describe_model).
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub system: Option<String>,
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub temperature: Option<f64>,
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub max_tokens: Option<u64>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

fn image_job_result_json(
    summary: &image_gen::JobSummary,
    aspect_ratio: Option<&str>,
    image_size: Option<&str>,
) -> serde_json::Value {
    let images: Vec<_> = summary
        .images
        .iter()
        .map(|img| {
            json!({
                "path": img.path.to_string_lossy(),
                "seed": img.seed,
                "width": img.dimensions.map(|(width, _)| width),
                "height": img.dimensions.map(|(_, height)| height),
                "aspect_ratio": aspect_ratio,
                "image_size": image_size,
                "actual_aspect_ratio": img.check.as_ref().map(|check| &check.actual_aspect_ratio),
                "actual_image_size": img.check.as_ref().map(|check| check.actual_image_size),
            })
        })
        .collect();
    let mut result = json!({
        "ok": true,
        "model": summary.model,
        "images": images,
        "manifest": summary.manifest_path.to_string_lossy(),
    });
    attach_warnings_errors(&mut result, &summary.warnings, &summary.errors);
    result
}

#[tool_router(router = image_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Generate or edit images with an OpenRouter image model (e.g. \
        google/gemini-3.1-flash-image-preview) and save them. Find models: list_models \
        output_modalities=image. Required: model, prompt, and geometry with no default: either \
        `size` alone, or both aspect_ratio and image_size. A pixel `size` (\"WIDTHxHEIGHT\") with \
        aspect_ratio or image_size is rejected (OpenRouter returns 400 for it). To edit, pass \
        `images`; the prompt becomes the edit instruction. If the job outlasts wait_seconds it \
        returns status \"pending\" with a task_id; poll get_result. quality, output_format, \
        background and output_compression pass through and support varies by model; the saved \
        extension follows the returned bytes, not output_format. Returns saved paths, \
        width/height, requested vs actual aspect_ratio/image_size, seeds, the sidecar manifest \
        path (cost, generation_id) and mismatch warnings. To analyze an existing image use \
        describe_image.",
        annotations(
            title = "Generate Image",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn generate_image(
        &self,
        Parameters(args): Parameters<GenerateImageArgs>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let inline_previews = client_wants_inline_previews(&context);
        self.run_generate(args, inline_previews).await
    }

    pub(crate) async fn run_generate(
        &self,
        args: GenerateImageArgs,
        inline_previews: bool,
    ) -> Result<CallToolResult, ErrorData> {
        let args = GenerateImageArgs {
            aspect_ratio: non_blank(args.aspect_ratio),
            image_size: non_blank(args.image_size),
            size: non_blank(args.size),
            quality: non_blank(args.quality),
            output_format: non_blank(args.output_format),
            background: non_blank(args.background),
            ..args
        };
        if args.size.is_none() {
            let mut missing: Vec<&str> = Vec::new();
            if args.aspect_ratio.is_none() {
                missing.push("aspect_ratio (e.g. \"1:1\", \"16:9\", \"9:16\")");
            }
            if args.image_size.is_none() {
                missing.push("image_size (e.g. \"1K\", \"2K\", \"4K\")");
            }
            require_all("generate_image", "image", &missing)?;
        }
        image_gen::check_size_conflict(
            args.size.as_deref(),
            args.image_size.as_deref(),
            args.aspect_ratio.as_deref(),
        )
        .map_err(|e| invalid_params_from(&e))?;
        let provider = args.provider.into_image_provider()?;

        let Some(reservation) = self.tasks.reserve(TaskKind::Image) else {
            return Ok(Self::admission_error());
        };
        let aspect_ratio = args.aspect_ratio.clone();
        let image_size = args.image_size.clone();
        let size = args.size.clone();
        let images = resolve_image_inputs(args.images).await?;
        let req = GenerateRequest {
            model: args.model.clone(),
            prompt: args.prompt,
            aspect_ratio: args.aspect_ratio,
            image_size: args.image_size,
            seed: args.seed,
            images,
            max_image_dimension: image_gen::resolve_max_dimension(args.max_image_dimension),
            quality: args.quality,
            output_format: args.output_format,
            background: args.background,
            output_compression: args.output_compression.map(|c| c.min(100)),
            size: args.size,
            provider,
        };

        let variants = args.variants.unwrap_or(1).clamp(1, 16);
        let wait = resolve_wait_seconds(args.wait_seconds, DEFAULT_WAIT_SECONDS);
        let mut config: Vec<&str> = Vec::new();
        if let Some(a) = &aspect_ratio {
            config.push(a);
        }
        if let Some(s) = &image_size {
            config.push(s);
        }
        if let Some(s) = &size {
            config.push(s);
        }
        let base = naming::resolve_output_base(
            args.output,
            naming::MediaKind::Image,
            &args.model,
            &config,
            args.seed,
        );
        let model = args.model;
        let variants_u64 = variants as u64;

        self.spawn_reserved_job_and_wait(
            reservation,
            wait,
            inline_previews,
            move |ctx| async move {
                match image_gen::run_job(&ctx.client, &req, variants, &base).await {
                    Ok(summary) => {
                        ctx.stats.record_image_job(
                            &model,
                            variants_u64,
                            summary.images.len() as u64,
                            &summary.billing,
                        );
                        if summary.images.is_empty() {
                            return Err(format!(
                                "all {variants} variant(s) failed: {}",
                                summary.errors.join("; ")
                            ));
                        }
                        Ok(image_job_result_json(
                            &summary,
                            aspect_ratio.as_deref(),
                            image_size.as_deref(),
                        ))
                    }
                    Err(e) => {
                        ctx.stats
                            .record_image_job(&model, variants_u64, 0, &Default::default());
                        Err(format!("{e:#}"))
                    }
                }
            },
        )
        .await
    }

    #[tool(
        description = "Describe or answer a question about images with a vision model (image \
        in, text out; e.g. google/gemini-2.5-flash). Find models: list_models \
        input_modalities=image. ImageInput labels are shown to the model; images are downscaled \
        before sending. Returns the model text as content block 0, then a JSON block with \
        generation_id and, when present, reasoning, finish_reason and token counts. For JSON \
        schemas, web search or other media use chat_completion; to create or edit images use \
        generate_image.",
        annotations(
            title = "Describe Image",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn describe_image(
        &self,
        Parameters(args): Parameters<DescribeImageArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        if args.images.is_empty() {
            return Err(ErrorData::invalid_params(
                "describe_image requires at least one image".to_string(),
                None,
            ));
        }
        let model = args.model.clone();
        let provider = args.provider.into_routing()?;
        let req = image_gen::DescribeRequest {
            model: args.model,
            prompt: non_blank(args.prompt)
                .unwrap_or_else(|| "Describe this image in detail.".to_string()),
            images: resolve_image_inputs(args.images).await?,
            max_image_dimension: image_gen::resolve_max_dimension(args.max_image_dimension),
            reasoning_effort: non_blank(args.reasoning_effort),
            system: non_blank(args.system),
            temperature: args.temperature,
            max_tokens: args.max_tokens,
            provider,
        };
        let outcome = image_gen::describe_image(&self.client, &req).await;
        self.finish_chat_call(&model, outcome).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json, valid_png_b64};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn generate_image_runs_async_and_get_result_fetches_it() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/images"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "created": 1748372400,
                "data": [{ "b64_json": valid_png_b64() }],
                "usage": { "cost": 0.04 }
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let out = std::env::temp_dir().join("openrouter-mcp-async-test.png");
        let args = GenerateImageArgs {
            model: "m".to_string(),
            prompt: "p".to_string(),
            aspect_ratio: Some("1:1".to_string()),
            image_size: Some("1K".to_string()),
            seed: Some(5),
            images: vec![],
            max_image_dimension: None,
            variants: None,
            wait_seconds: Some(30),
            output: Some(out.to_string_lossy().into_owned()),
            quality: None,
            output_format: None,
            background: None,
            output_compression: None,
            size: None,
            provider: Default::default(),
        };
        let res = server.run_generate(args, true).await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["status"], "completed");
        assert_eq!(v["kind"], "image");
        assert!(v["images"][0]["path"].is_string());
        let task_id = v["task_id"].as_str().unwrap().to_string();

        let full = serde_json::to_value(&res).unwrap();
        let img_block = full["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["type"] == "image")
            .expect("an image content block is present");
        assert_eq!(img_block["mimeType"], "image/png");
        assert!(!img_block["data"].as_str().unwrap().is_empty());

        let res2 = server.run_get_result(task_id.clone(), true).await.unwrap();
        let v2 = tool_result_json(&res2);
        assert_eq!(v2["status"], "completed");
        assert_eq!(v2["task_id"], task_id);
        let full2 = serde_json::to_value(&res2).unwrap();
        assert!(
            full2["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["type"] == "image"),
            "get_result also returns the inline preview"
        );

        let res_cli = server.run_get_result(task_id.clone(), false).await.unwrap();
        let full_cli = serde_json::to_value(&res_cli).unwrap();
        assert!(
            !full_cli["content"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["type"] == "image"),
            "no inline preview when the client doesn't want it"
        );
    }

    #[tokio::test]
    async fn generate_image_rejects_invalid_arguments_before_http() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let invalid_images: Vec<_> = (0..17).map(|_| json!({"base64": "invalid!"})).collect();
        let cases = [
            (
                "tier and ratio missing",
                json!({}),
                &["aspect_ratio", "image_size", "no defaults"][..],
            ),
            (
                "blank tier and ratio",
                json!({"aspect_ratio": "  ", "image_size": ""}),
                &["aspect_ratio", "image_size"][..],
            ),
            (
                "blank size",
                json!({"size": "  "}),
                &["aspect_ratio", "image_size"][..],
            ),
            (
                "pixel size with tier",
                json!({"size": "2048x2048", "image_size": "2K"}),
                &["size", "image_size", "400"][..],
            ),
            (
                "pixel size with ratio",
                json!({"size": "1024x768", "aspect_ratio": "4:3"}),
                &["aspect_ratio"][..],
            ),
            (
                "more than 16 images",
                json!({"aspect_ratio": "1:1", "image_size": "1K", "images": invalid_images}),
                &["at most 16"][..],
            ),
            (
                "bad provider options",
                json!({"aspect_ratio": "1:1", "image_size": "1K", "provider": {"options": {"acme": true}}}),
                &["acme"][..],
            ),
        ];
        for (case, extra, want) in cases {
            let mut raw = json!({"model": "m", "prompt": "p", "output": "out.png"});
            raw.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let args: GenerateImageArgs = serde_json::from_value(raw).unwrap();
            let err = server.run_generate(args, true).await.unwrap_err();
            assert_eq!(err.code, rmcp::model::ErrorCode::INVALID_PARAMS, "{case}");
            for word in want {
                assert!(err.message.contains(word), "{case}: {}", err.message);
            }
        }
    }

    #[tokio::test]
    async fn generate_image_forwards_output_knobs_size_and_provider() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/images"))
            .and(wiremock::matchers::body_partial_json(json!({
                "model": "black-forest-labs/flux.2-pro",
                "quality": "medium",
                "output_format": "webp",
                "background": "opaque",
                "output_compression": 50,
                "size": "2048x2048",
                "provider": {
                    "order": ["black-forest-labs"],
                    "options": {"black-forest-labs": {"steps": 28, "guidance": 3.5}}
                }
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "b64_json": valid_png_b64(), "media_type": "image/webp" }]
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let out = std::env::temp_dir().join("openrouter-mcp-provider-test.png");
        let args: GenerateImageArgs = serde_json::from_value(json!({
            "model": "black-forest-labs/flux.2-pro",
            "prompt": "p",
            "size": "2048x2048",
            "quality": "medium",
            "output_format": "webp",
            "background": "opaque",
            "output_compression": 50,
            "wait_seconds": 30,
            "output": out.to_string_lossy(),
            "provider": {
                "order": ["black-forest-labs"],
                "options": {"black-forest-labs": {"steps": 28, "guidance": 3.5}}
            }
        }))
        .unwrap();
        let res = server.run_generate(args, false).await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["status"], "completed", "got: {v}");
        let body: serde_json::Value =
            serde_json::from_slice(&mock.received_requests().await.unwrap()[0].body).unwrap();
        assert!(body.get("resolution").is_none(), "got: {body}");
        assert!(body.get("aspect_ratio").is_none(), "got: {body}");
        assert!(
            v["images"][0]["path"].as_str().unwrap().ends_with(".png"),
            "got: {v}"
        );
        let warnings = v["warnings"].as_array().expect("a warning is present");
        assert!(
            warnings
                .iter()
                .any(|w| w.as_str().unwrap().contains("image/webp")
                    && w.as_str().unwrap().contains("image/png")),
            "got: {warnings:?}"
        );
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(v["manifest"].as_str().unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(manifest["size"], "2048x2048");
        assert_eq!(manifest["provider"]["order"], json!(["black-forest-labs"]));
    }

    #[tokio::test]
    async fn describe_image_treats_blank_strings_as_unset() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{"message": {"content": "a square"}}]
            })))
            .mount(&mock)
            .await;
        let args: DescribeImageArgs = serde_json::from_value(json!({
            "model": "m",
            "images": [{"base64": valid_png_b64()}],
            "prompt": " ",
            "system": "",
            "reasoning_effort": "  "
        }))
        .unwrap();
        server_for(mock.uri())
            .describe_image(rmcp::handler::server::wrapper::Parameters(args))
            .await
            .unwrap();
        let body: serde_json::Value = mock.received_requests().await.unwrap()[0]
            .body_json()
            .unwrap();
        assert!(body.get("reasoning").is_none(), "sent: {body}");
        let messages = body["messages"].as_array().unwrap();
        assert_eq!(messages.len(), 1, "no system message: {body}");
        assert!(
            body.to_string().contains("Describe this image in detail."),
            "default prompt: {body}"
        );
    }

    #[tokio::test]
    async fn describe_image_forwards_system_sampling_and_provider() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_partial_json(json!({
                "messages": [{"role": "system", "content": "be brief"}, {"role": "user"}],
                "temperature": 0.2,
                "max_tokens": 50,
                "provider": {"order": ["google-vertex"], "zdr": true}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-desc")
                    .set_body_json(json!({
                        "choices": [{"message": {"content": "a square"}}],
                        "usage": {"prompt_tokens": 9, "completion_tokens": 2}
                    })),
            )
            .mount(&mock)
            .await;
        let args: DescribeImageArgs = serde_json::from_value(json!({
            "model": "google/gemini-2.5-flash",
            "images": [{"base64": valid_png_b64()}],
            "system": "be brief",
            "temperature": "0.2",
            "max_tokens": 50,
            "provider": {"order": ["google-vertex"], "zdr": "true"}
        }))
        .unwrap();
        let res = server_for(mock.uri())
            .describe_image(rmcp::handler::server::wrapper::Parameters(args))
            .await
            .unwrap();
        let v = serde_json::to_value(&res).unwrap();
        assert_eq!(v["content"][0]["text"], "a square");
        let meta: serde_json::Value =
            serde_json::from_str(v["content"][1]["text"].as_str().unwrap()).unwrap();
        assert_eq!(meta["generation_id"], "gen-desc");
        assert_eq!(meta["usage"]["prompt_tokens"], 9);

        let bad: DescribeImageArgs = serde_json::from_value(json!({
            "model": "m", "images": [{"base64": valid_png_b64()}],
            "provider": {"sort_partition": "model"}
        }))
        .unwrap();
        let err = server_for("http://127.0.0.1:9".to_string())
            .describe_image(rmcp::handler::server::wrapper::Parameters(bad))
            .await
            .unwrap_err();
        assert!(
            err.message.contains("sort_partition"),
            "got: {}",
            err.message
        );
    }

    #[test]
    fn generate_image_args_parse_stringified_native_and_absent_scalars() {
        for (case, extra, want) in [
            (
                "stringified",
                json!({"seed": "42", "variants": "2"}),
                (Some(42), Some(2)),
            ),
            (
                "native",
                json!({"seed": 7, "variants": 3}),
                (Some(7), Some(3)),
            ),
            ("null and absent", json!({"seed": null}), (None, None)),
        ] {
            let mut raw = json!({"model": "m", "prompt": "p", "output": "o.png"});
            raw.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            let args: GenerateImageArgs = serde_json::from_value(raw).unwrap();
            assert_eq!((args.seed, args.variants), want, "{case}");
        }

        let err = serde_json::from_value::<GenerateImageArgs>(json!({
            "model": "m", "prompt": "p", "seed": "not-a-number", "output": "o.png",
        }))
        .unwrap_err();
        assert!(err.to_string().contains("integer"), "got: {err}");
    }
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[tokio::test]
    async fn rejects_excess_jobs_before_decoding_inputs() {
        let server = super::super::test_support::server_for("http://127.0.0.1:9".into());
        let reservations: Vec<_> = (0..32)
            .map(|_| server.tasks.reserve(TaskKind::Image).unwrap())
            .collect();
        let args: GenerateImageArgs = serde_json::from_value(json!({
            "model":"test", "prompt":"test", "aspect_ratio":"1:1", "image_size":"1K",
            "images":[{"base64":"invalid!"}]
        }))
        .unwrap();
        let result = server.run_generate(args, false).await.unwrap();
        assert_eq!(result.is_error, Some(true));
        assert!(
            serde_json::to_string(&result)
                .unwrap()
                .contains("pending generation jobs")
        );
        drop(reservations);
        assert!(server.tasks.reserve(TaskKind::Image).is_some());
    }

    #[tokio::test]
    async fn invalid_preparation_releases_job_reservation() {
        let server = super::super::test_support::server_for("http://127.0.0.1:9".into());
        let args: GenerateImageArgs = serde_json::from_value(json!({
            "model":"test", "prompt":"test", "aspect_ratio":"1:1", "image_size":"1K",
            "images":[{"base64":"invalid!"}]
        }))
        .unwrap();
        assert!(server.run_generate(args, false).await.is_err());
        let reservations: Vec<_> = (0..32)
            .map(|_| server.tasks.reserve(TaskKind::Image).unwrap())
            .collect();
        assert_eq!(reservations.len(), 32);
    }
}
