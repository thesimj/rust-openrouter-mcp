use std::path::PathBuf;

use rmcp::{
    ErrorData, RoleServer, handler::server::wrapper::Parameters, model::CallToolResult,
    service::RequestContext, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use crate::image_gen;
use crate::server::media::{self, InputKind};
use crate::server::naming;
use crate::server::provider::VideoProviderArgs;
use crate::server::result::{
    DEFAULT_VIDEO_WAIT_SECONDS, attach_warnings_errors, client_wants_inline_previews,
    resolve_wait_seconds,
};
use crate::server::schema::{
    RequireFields, de_lenient, de_opt_bool, de_opt_f64, de_opt_uint, non_blank, require_all,
    scalarize_nullable,
};
use crate::tasks::TaskKind;
use crate::video_gen::{self, MediaReference, VideoGenRequest, VideoInput};

use super::OpenRouterServer;

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = RequireFields(&["duration", "with_audio"]))]
pub(crate) struct GenerateVideoArgs {
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    #[serde(default)]
    pub prompt: Option<String>,
    /// Clip length in seconds (not generation time); model-specific discrete values.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub duration: Option<u32>,
    /// Tier: "360p", "480p", "720p", "768p", "1080p", "1K", "2K", or "4K".
    #[serde(default)]
    pub resolution: Option<String>,
    /// E.g. "16:9", "9:16", "1:1".
    #[serde(default)]
    pub aspect_ratio: Option<String>,
    /// Pixels as "WIDTHxHEIGHT", e.g. "1280x720".
    #[serde(default)]
    pub size: Option<String>,
    /// true for an audio track in the clip, false for silent video.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub with_audio: Option<bool>,
    /// Provider support varies.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub seed: Option<u64>,
    /// Local image path.
    #[serde(default)]
    pub first_frame: Option<String>,
    /// Local image path.
    #[serde(default)]
    pub last_frame: Option<String>,
    /// Local image paths (max 16).
    #[serde(default)]
    pub reference_images: Vec<String>,
    /// Max 16, each an http(s) URL (provider fetches it), data URL, or local mp3/wav/flac/m4a/ogg/aac/webm (max 20 MiB).
    #[serde(default)]
    pub reference_audio: Vec<String>,
    /// Max 16, each an http(s) URL (provider fetches it), data URL, or local mp4/webm/mov/mkv (max 20 MiB).
    #[serde(default)]
    pub reference_videos: Vec<String>,
    /// Upscaling models only; range is model-specific.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub creativity: Option<u32>,
    /// Upscaling models only; must be > 0 (e.g. 2 for 2x).
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub upscale_factor: Option<f64>,
    /// Routing (order, only, ignore, data_collection) and per-provider options. Google
    /// Veo nests options: {"google-vertex": {"parameters": {"negativePrompt": "..."}}}.
    /// Other models take keys directly under the slug, e.g. {"seed": {"watermark": false}}.
    /// Video has no ZDR endpoints, sorting or fallbacks.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: VideoProviderArgs,
    /// Longest-side cap in px for frame/reference images (default 1536).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(max = 4096))]
    pub max_image_dimension: Option<u32>,
    /// Seconds to wait before returning a pending task_id (default 20).
    #[serde(default, deserialize_with = "de_opt_uint")]
    #[schemars(range(min = 1, max = 60))]
    pub wait_seconds: Option<u64>,
    /// Save path; omit for an auto-named file in OPENROUTER_MCP_OUTPUT_DIR.
    #[serde(default)]
    pub output: Option<String>,
}

fn video_job_result_json(summary: &video_gen::VideoJobSummary) -> serde_json::Value {
    let videos: Vec<_> = summary
        .videos
        .iter()
        .map(|v| {
            json!({
                "path": v.path.to_string_lossy(),
                "duration": v.duration,
                "resolution": v.resolution,
                "aspect_ratio": v.aspect_ratio,
                "has_audio": v.has_audio,
                "mime": v.mime,
            })
        })
        .collect();
    let mut result = json!({
        "ok": true,
        "model": summary.model,
        "job_id": summary.job_id,
        "cost": summary.billing.cost,
        "videos": videos,
        "manifest": summary.manifest_path.to_string_lossy(),
    });
    attach_warnings_errors(&mut result, &summary.warnings, &summary.errors);
    result
}

#[tool_router(router = video_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Generate (or upscale) a video with an OpenRouter video model (e.g. \
        google/veo-3.1) and save it. Find models: list_models output_modalities=video; \
        describe_model shows each model's accepted durations. Required, no defaults: model, \
        duration, with_audio. Without first_frame/last_frame, aspect_ratio or size is required \
        (resolution alone is rejected). With a frame, pass neither aspect_ratio nor size: the \
        frame sets the ratio and some models reject one; every reference_* input is then \
        ignored with a warning. prompt is required unless a frame or reference is given. Slow \
        (30s to minutes): usually returns status \"pending\" with a task_id after wait_seconds; \
        poll get_result until \"completed\". Returns clip paths, job_id, cost, the manifest path, \
        and a file:// ResourceLink per clip when previews are enabled.",
        annotations(
            title = "Generate Video",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn generate_video(
        &self,
        Parameters(args): Parameters<GenerateVideoArgs>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let inline = client_wants_inline_previews(&context);
        self.run_generate_video(args, inline).await
    }

    pub(crate) async fn run_generate_video(
        &self,
        mut args: GenerateVideoArgs,
        inline_previews: bool,
    ) -> Result<CallToolResult, ErrorData> {
        for value in [
            &mut args.aspect_ratio,
            &mut args.size,
            &mut args.resolution,
            &mut args.first_frame,
            &mut args.last_frame,
        ] {
            *value = non_blank(value.take());
        }
        media::check_count(InputKind::Image, args.reference_images.len())?;
        media::check_count(InputKind::Audio, args.reference_audio.len())?;
        media::check_count(InputKind::Video, args.reference_videos.len())?;

        let mut missing: Vec<&str> = Vec::new();
        if args.duration.is_none() {
            missing.push("duration (seconds)");
        }
        if needs_ratio_or_size(&args) {
            missing.push("aspect_ratio (e.g. \"16:9\", \"9:16\") or size (\"WIDTHxHEIGHT\")");
        }
        if args.with_audio.is_none() {
            missing.push("with_audio (true for an audio track, false for silent video)");
        }
        require_all("generate_video", "video", &missing)?;
        let provider = args.provider.into_video_provider()?;

        let mut frames = Vec::new();
        if let Some(p) = &args.first_frame {
            frames.push(VideoInput {
                path: p.into(),
                frame_type: crate::openrouter::FrameType::FirstFrame,
            });
        }
        if let Some(p) = &args.last_frame {
            frames.push(VideoInput {
                path: p.into(),
                frame_type: crate::openrouter::FrameType::LastFrame,
            });
        }
        let req = VideoGenRequest {
            model: args.model.clone(),
            prompt: args.prompt,
            duration: args.duration,
            resolution: args.resolution,
            aspect_ratio: args.aspect_ratio,
            size: args.size,
            generate_audio: args.with_audio,
            seed: args.seed,
            frames,
            references: args.reference_images.iter().map(PathBuf::from).collect(),
            reference_audio: resolve_references(
                InputKind::Audio,
                "reference_audio",
                args.reference_audio,
            )
            .await?,
            reference_videos: resolve_references(
                InputKind::Video,
                "reference_videos",
                args.reference_videos,
            )
            .await?,
            creativity: args.creativity,
            upscale_factor: args.upscale_factor,
            provider,
            max_image_dimension: image_gen::resolve_max_dimension(args.max_image_dimension),
            poll_interval: video_gen::resolve_poll_interval(),
            poll_timeout: video_gen::resolve_poll_timeout(),
        };
        req.validate()
            .map_err(|e| ErrorData::invalid_params(format!("generate_video: {e:#}"), None))?;

        let wait = resolve_wait_seconds(args.wait_seconds, DEFAULT_VIDEO_WAIT_SECONDS);
        let mut config: Vec<String> = Vec::new();
        if let Some(a) = &req.aspect_ratio {
            config.push(a.clone());
        } else if let Some(s) = &req.size {
            config.push(s.clone());
        }
        if let Some(r) = &req.resolution {
            config.push(r.clone());
        }
        if let Some(d) = req.duration {
            config.push(format!("{d}s"));
        }
        let config_refs: Vec<&str> = config.iter().map(String::as_str).collect();
        let base = naming::resolve_output_base(
            args.output,
            naming::MediaKind::Video,
            &req.model,
            &config_refs,
            req.seed,
        );
        let model = args.model;

        self.spawn_job_and_wait(
            TaskKind::Video,
            wait,
            inline_previews,
            move |ctx| async move {
                match video_gen::run_job(&ctx.client, &req, &base).await {
                    Ok(summary) => {
                        ctx.stats.record_video(
                            &model,
                            summary.videos.len() as u64,
                            Some(&summary.billing),
                        );
                        if summary.videos.is_empty() {
                            return Err(format!(
                                "video job {} failed: {}; recovery manifest: {}",
                                summary.job_id,
                                summary.errors.join("; "),
                                summary.manifest_path.display()
                            ));
                        }
                        Ok(video_job_result_json(&summary))
                    }
                    Err(e) => {
                        ctx.stats
                            .record_video(&model, 0, crate::billing::Receipt::from_error(&e));
                        Err(format!("{e:#}"))
                    }
                }
            },
        )
        .await
    }
}

/// No ratio with a frame: bytedance/seedance-2.5 rejects aspect_ratio or size there (400 TaskTypeConstraint).
fn needs_ratio_or_size(args: &GenerateVideoArgs) -> bool {
    let has_frame = args.first_frame.is_some() || args.last_frame.is_some();
    !has_frame && args.aspect_ratio.is_none() && args.size.is_none()
}

async fn resolve_references(
    kind: InputKind,
    field: &str,
    sources: Vec<String>,
) -> Result<Vec<MediaReference>, ErrorData> {
    let mut references = Vec::with_capacity(sources.len());
    for source in sources {
        let label = media::reference_label(&source).into_owned();
        let url = media::resolve_media_reference(kind, &source)
            .await
            .map_err(|e| {
                ErrorData::invalid_params(format!("{field} {label}: {}", e.message), None)
            })?;
        references.push(MediaReference { source: label, url });
    }
    Ok(references)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn valid_args(out: &std::path::Path) -> GenerateVideoArgs {
        GenerateVideoArgs {
            model: "test/video".to_string(),
            prompt: Some("a kite".to_string()),
            duration: Some(4),
            resolution: None,
            aspect_ratio: Some("16:9".to_string()),
            size: None,
            with_audio: Some(false),
            seed: None,
            first_frame: None,
            last_frame: None,
            reference_images: vec![],
            reference_audio: vec![],
            reference_videos: vec![],
            creativity: None,
            upscale_factor: None,
            provider: Default::default(),
            max_image_dimension: None,
            wait_seconds: Some(1),
            output: Some(out.to_string_lossy().into_owned()),
        }
    }

    #[tokio::test]
    async fn generate_video_rejects_invalid_arguments_before_http() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("clip.mp4");
        let missing = dir.path().join("missing.mp4");
        let too_many = vec!["https://cdn/x".to_string(); crate::resources::MAX_INPUTS_PER_LIST + 1];
        let mut bad_options = std::collections::BTreeMap::new();
        bad_options.insert("acme".to_string(), json!("not-an-object"));
        let cases = [
            (
                "duration, ratio and audio missing",
                GenerateVideoArgs {
                    duration: None,
                    aspect_ratio: None,
                    with_audio: None,
                    wait_seconds: None,
                    ..valid_args(&out)
                },
                &["duration", "aspect_ratio", "with_audio", "no defaults"][..],
            ),
            (
                "ratio missing without a frame",
                GenerateVideoArgs {
                    aspect_ratio: None,
                    resolution: Some("720p".to_string()),
                    ..valid_args(&out)
                },
                &["aspect_ratio"][..],
            ),
            (
                "blank ratio",
                GenerateVideoArgs {
                    aspect_ratio: Some("  ".to_string()),
                    ..valid_args(&out)
                },
                &["aspect_ratio"][..],
            ),
            (
                "blank frames do not replace the ratio",
                GenerateVideoArgs {
                    aspect_ratio: None,
                    first_frame: Some(String::new()),
                    last_frame: Some(" ".to_string()),
                    ..valid_args(&out)
                },
                &["aspect_ratio"][..],
            ),
            (
                "prompt missing",
                GenerateVideoArgs {
                    prompt: None,
                    ..valid_args(&out)
                },
                &["prompt"][..],
            ),
            (
                "blank prompt",
                GenerateVideoArgs {
                    prompt: Some("   ".to_string()),
                    ..valid_args(&out)
                },
                &["prompt"][..],
            ),
            (
                "too many reference audio",
                GenerateVideoArgs {
                    reference_audio: too_many.clone(),
                    ..valid_args(&out)
                },
                &["at most"][..],
            ),
            (
                "too many reference videos",
                GenerateVideoArgs {
                    reference_videos: too_many.clone(),
                    ..valid_args(&out)
                },
                &["at most"][..],
            ),
            (
                "too many reference images",
                GenerateVideoArgs {
                    reference_images: too_many,
                    ..valid_args(&out)
                },
                &["at most"][..],
            ),
            (
                "zero upscale factor",
                GenerateVideoArgs {
                    upscale_factor: Some(0.0),
                    ..valid_args(&out)
                },
                &["upscale_factor"][..],
            ),
            (
                "negative upscale factor",
                GenerateVideoArgs {
                    upscale_factor: Some(-2.0),
                    ..valid_args(&out)
                },
                &["upscale_factor"][..],
            ),
            (
                "provider options not an object",
                GenerateVideoArgs {
                    provider: crate::server::provider::VideoProviderArgs {
                        options: bad_options,
                        ..Default::default()
                    },
                    ..valid_args(&out)
                },
                &["acme"][..],
            ),
            (
                "unknown data_collection",
                GenerateVideoArgs {
                    provider: crate::server::provider::VideoProviderArgs {
                        data_collection: Some("sometimes".into()),
                        ..Default::default()
                    },
                    ..valid_args(&out)
                },
                &["data_collection"][..],
            ),
            (
                "missing reference video file",
                GenerateVideoArgs {
                    reference_videos: vec![missing.to_string_lossy().into_owned()],
                    ..valid_args(&out)
                },
                &["reference_videos"][..],
            ),
        ];
        for (case, args, want) in cases {
            let err = server.run_generate_video(args, false).await.unwrap_err();
            assert_eq!(err.code, rmcp::model::ErrorCode::INVALID_PARAMS, "{case}");
            for word in want {
                assert!(err.message.contains(word), "{case}: {}", err.message);
            }
        }
    }

    #[tokio::test]
    async fn generate_video_frame_or_reference_lifts_ratio_and_prompt_requirements() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("clip.mp4");
        let cases = [
            (
                "first frame without ratio",
                GenerateVideoArgs {
                    model: "bytedance/seedance-2.5".to_string(),
                    duration: Some(8),
                    resolution: Some("720p".to_string()),
                    aspect_ratio: None,
                    with_audio: Some(true),
                    first_frame: Some("/nonexistent.png".to_string()),
                    wait_seconds: None,
                    ..valid_args(&out)
                },
                &["aspect_ratio", "no defaults"][..],
                Some("/nonexistent.png"),
            ),
            (
                "reference without prompt",
                GenerateVideoArgs {
                    prompt: None,
                    reference_audio: vec!["https://cdn/song.mp3".to_string()],
                    ..valid_args(&out)
                },
                &["prompt"][..],
                None,
            ),
        ];
        for (case, args, absent, present) in cases {
            let res = server
                .run_generate_video(args, false)
                .await
                .unwrap_or_else(|e| panic!("{case}: rejected: {}", e.message));
            let text = tool_result_json(&res).to_string();
            for word in absent {
                assert!(!text.contains(word), "{case}: {text}");
            }
            if let Some(word) = present {
                assert!(text.contains(word), "{case}: {text}");
            }
        }
    }

    #[tokio::test]
    async fn unreadable_accepted_video_submission_keeps_unknown_billing_without_a_job_id() {
        for status in [202, 400] {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/videos"))
                .respond_with(
                    ResponseTemplate::new(status)
                        .insert_header("x-generation-id", "gen-accepted-video")
                        .set_body_string("{"),
                )
                .expect(1)
                .mount(&mock)
                .await;
            let server = server_for(mock.uri());
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join("clip.mp4");
            let result = server
                .run_generate_video(valid_args(&out), false)
                .await
                .unwrap();
            let envelope = tool_result_json(&result);
            assert_eq!(envelope["status"], "failed");
            assert!(envelope.get("job_id").is_none());
            let stats = server.stats.snapshot();
            assert_eq!(stats["requests_total"], 1);
            assert_eq!(stats["requests_failed"], 1);
            assert_eq!(stats["unknown_cost_count"], u64::from(status == 202));
            assert_eq!(
                stats["by_model"]["test/video"]["unknown_cost_count"],
                u64::from(status == 202)
            );
            assert!(!out.exists());
            assert!(!crate::manifest::path(&out).exists());
            assert_eq!(mock.received_requests().await.unwrap().len(), 1);
            if status == 202 {
                assert!(
                    envelope["error"]
                        .as_str()
                        .unwrap()
                        .contains("gen-accepted-video")
                );
            }
        }
    }

    #[tokio::test]
    async fn generate_video_forwards_references_provider_and_knobs_and_returns_pending() {
        let dir = tempfile::tempdir().unwrap();
        let beat = dir.path().join("beat.mp3");
        std::fs::write(&beat, b"ABC").unwrap();
        let out = dir.path().join("clip.mp4");
        let (options, _) = crate::server::test_support::provider_options_fixture();
        let expected = json!({
            "order": ["seed"],
            "only": ["seed", "google-vertex"],
            "ignore": ["runway"],
            "data_collection": "deny",
            "options": {"acme": {"k": 1}}
        });
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/videos"))
            .and(wiremock::matchers::body_partial_json(json!({
                "input_references": [
                    { "type": "audio_url", "audio_url": { "url": "data:audio/mpeg;base64,QUJD" } }
                ],
                "provider": expected,
                "creativity": 2,
                "upscale_factor": 2.0
            })))
            .respond_with(ResponseTemplate::new(202).set_body_json(json!({ "id": "vid-prov" })))
            .expect(1)
            .mount(&mock)
            .await;
        Mock::given(method("GET"))
            .and(path("/videos/vid-prov"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "vid-prov",
                "status": "processing",
                "unsigned_urls": []
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let args = GenerateVideoArgs {
            reference_audio: vec![beat.to_string_lossy().into_owned()],
            provider: crate::server::provider::VideoProviderArgs {
                order: vec![" seed ".into()],
                only: vec!["seed".into(), "google-vertex".into()],
                ignore: vec!["runway".into()],
                data_collection: Some("Deny".into()),
                options,
            },
            creativity: Some(2),
            upscale_factor: Some(2.0),
            ..valid_args(&out)
        };
        let res = server.run_generate_video(args, false).await.unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["status"], "pending");
        assert_eq!(v["kind"], "video");
        assert!(v["task_id"].is_string());
    }

    #[tokio::test]
    async fn data_url_references_are_labeled_not_echoed() {
        let payload = "QUJD".repeat(64);
        let resolved = resolve_references(
            InputKind::Audio,
            "reference_audio",
            vec![format!("data:audio/mpeg;base64,{payload}")],
        )
        .await
        .unwrap();
        assert_eq!(resolved[0].source, "inline data URL (audio/mpeg)");
        assert!(resolved[0].url.contains(&payload));

        let err = resolve_references(
            InputKind::Audio,
            "reference_audio",
            vec![format!("data:audio/mpeg;base64,{payload}!!")],
        )
        .await
        .unwrap_err();
        assert!(err.message.contains("reference_audio"), "{}", err.message);
        assert!(!err.message.contains(&payload), "{}", err.message);
    }
}
