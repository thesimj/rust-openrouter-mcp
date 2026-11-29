use rmcp::{
    ErrorData, RoleServer, handler::server::wrapper::Parameters, model::CallToolResult,
    service::RequestContext, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

use crate::music_gen::{self, MusicGenRequest};
use crate::server::naming;
use crate::server::provider::ProviderRoutingArgs;
use crate::server::result::{
    attach_warnings_errors, client_wants_inline_previews, inline_audio_block, internal_error_from,
    json_text_result,
};
use crate::server::schema::{
    RequireFields, de_lenient, de_opt_uint, require_text, scalarize_nullable,
};

use super::OpenRouterServer;

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = RequireFields(&["prompt"]))]
pub(crate) struct GenerateMusicArgs {
    /// "google/lyria-3-clip-preview" (30-second clip) or "google/lyria-3-pro-preview"
    /// (full song).
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Genre, mood, tempo, instruments, structure, and lyrics if the track should
    /// have any.
    #[serde(default)]
    pub prompt: Option<String>,
    /// Requested container: wav, mp3, flac, opus or pcm16. Model-specific: Lyria
    /// ignores it and returns MP3. The saved extension follows the returned bytes.
    #[serde(default)]
    pub format: Option<String>,
    /// Model support varies; Lyria accepts it.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub seed: Option<u64>,
    /// Save path; omit for an auto-named file in OPENROUTER_MCP_OUTPUT_DIR.
    #[serde(default)]
    pub output: Option<String>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

#[tool_router(router = music_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Generate music from a text prompt and save the track as an audio file. \
        Find models: list_models output_modalities=audio. Synchronous: waits for the whole \
        track (a Lyria clip takes about 10-25 s). list_models shows 0 token pricing for these \
        models because they bill a flat fee per track, stated only in the model description \
        (see describe_model); the charge comes back as cost_usd. Returns JSON \
        with the saved path, mime, the model's text (lyrics or \"<instrumental>\"), cost_usd, \
        generation_id and manifest path; sandboxed clients also get an inline audio block when \
        the file is small. A stream cut before its end still saves the track, with a `warnings` \
        entry. For speech use generate_audio.",
        annotations(
            title = "Generate Music",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn generate_music(
        &self,
        Parameters(args): Parameters<GenerateMusicArgs>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let inline = client_wants_inline_previews(&context);
        self.run_generate_music(args, inline).await
    }

    pub(crate) async fn run_generate_music(
        &self,
        args: GenerateMusicArgs,
        inline_previews: bool,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let prompt = require_text(
            "generate_music",
            "audio",
            "prompt (the musical description: genre, mood, tempo, instruments, lyrics)",
            args.prompt,
        )?;

        let model = args.model.clone();
        let req = MusicGenRequest {
            model: args.model,
            prompt: prompt.trim().to_string(),
            format: args.format,
            seed: args.seed,
            provider: args.provider.into_routing()?,
        };
        let fmt = music_gen::normalize_format(req.format.as_deref()).unwrap_or_default();
        let output = naming::resolve_output_base(
            args.output,
            naming::MediaKind::Music,
            &model,
            &[fmt.as_str()],
            req.seed,
        );

        match music_gen::run_job(&self.client, &req, &output).await {
            Ok(result) => {
                self.stats.record_audio(&model, result.cost);
                let mut env = json!({
                    "ok": true,
                    "kind": "music",
                    "model": result.model,
                    "music": {
                        "path": result.music.path.to_string_lossy(),
                        "mime": result.music.mime,
                    },
                    "manifest": result.manifest_path.to_string_lossy(),
                });
                if let Some(text) = &result.music.text {
                    env["music"]["text"] = json!(text);
                }
                if let Some(transcript) = &result.music.transcript {
                    env["music"]["transcript"] = json!(transcript);
                }
                if let Some(cost) = result.cost {
                    env["cost_usd"] = json!(cost);
                }
                if let Some(id) = &result.generation_id {
                    env["generation_id"] = json!(id);
                }
                attach_warnings_errors(&mut env, &result.warnings, &[]);
                let mut res = json_text_result(&env)?;
                if inline_previews {
                    res.content
                        .extend(inline_audio_block(result.music.path, result.music.mime).await?);
                }
                Ok(res)
            }
            Err(e) => {
                self.stats.record_audio_failure(&model, &e);
                Err(internal_error_from(&e))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json};
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const LYRIA_STREAM: &str = concat!(
        ": OPENROUTER PROCESSING\n\n",
        "data: {\"id\":\"gen-m\",\"choices\":[{\"delta\":{\"content\":\"<instrumental>\"}}]}\n\n",
        "data: {\"id\":\"gen-m\",\"choices\":[{\"delta\":{\"content\":\"\",\"audio\":{\"data\":\"SUQzAwAAAAAvMg==\"}}}]}\n\n",
        "data: {\"id\":\"gen-m\",\"choices\":[{\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"gen-m\",\"choices\":[],\"usage\":{\"cost\":0.04}}\n\n",
        "data: [DONE]\n\n",
    );

    fn args(prompt: Option<&str>, output: &std::path::Path) -> GenerateMusicArgs {
        GenerateMusicArgs {
            model: "google/lyria-3-clip-preview".to_string(),
            prompt: prompt.map(str::to_string),
            format: None,
            seed: Some(3),
            output: Some(output.to_string_lossy().into_owned()),
            provider: Default::default(),
        }
    }

    #[tokio::test]
    async fn generate_music_forwards_the_provider_and_records_it_in_the_manifest() {
        for (case, provider, want) in [
            (
                "per-provider options",
                serde_json::json!({"options": {"google-vertex": {"seed": 7}}}),
                serde_json::json!({"options": {"google-vertex": {"seed": 7}}}),
            ),
            (
                "routing keys with a lenient bool",
                serde_json::json!({"order": ["google-vertex"], "allow_fallbacks": "false"}),
                serde_json::json!({"order": ["google-vertex"], "allow_fallbacks": false}),
            ),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(body_partial_json(serde_json::json!({ "provider": want })))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_string(LYRIA_STREAM),
                )
                .mount(&mock)
                .await;
            let dir = tempfile::tempdir().unwrap();
            let args: GenerateMusicArgs = serde_json::from_value(serde_json::json!({
                "model": "google/lyria-3-clip-preview",
                "prompt": "warm lo-fi loop",
                "output": dir.path().join("track.mp3").to_string_lossy(),
                "provider": provider
            }))
            .unwrap();
            let res = server_for(mock.uri())
                .run_generate_music(args, false)
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let v = tool_result_json(&res);
            let manifest: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(v["manifest"].as_str().unwrap()).unwrap(),
            )
            .unwrap();
            assert_eq!(manifest["provider"], want, "{case}");
        }
    }

    async fn lyria_mock() -> MockServer {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "model": "google/lyria-3-clip-preview",
                "messages": [{"role": "user", "content": "warm lo-fi loop"}],
                "modalities": ["text", "audio"],
                "seed": 3,
                "stream": true
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .insert_header("x-generation-id", "gen-m")
                    .set_body_string(LYRIA_STREAM),
            )
            .mount(&mock)
            .await;
        mock
    }

    #[tokio::test]
    async fn generate_music_saves_the_track_and_inlines_it_only_for_sandboxed_clients() {
        let mock = lyria_mock().await;
        let server = server_for(mock.uri());
        let dir = tempfile::tempdir().unwrap();
        let res = server
            .run_generate_music(
                args(Some("  warm lo-fi loop "), &dir.path().join("track.wav")),
                false,
            )
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["ok"], true);
        assert_eq!(v["kind"], "music");
        assert_eq!(v["model"], "google/lyria-3-clip-preview");
        assert_eq!(v["music"]["mime"], "audio/mpeg");
        assert!(v["music"]["path"].as_str().unwrap().ends_with(".mp3"));
        assert_eq!(v["music"]["text"], "<instrumental>");
        assert!(v["music"].get("transcript").is_none());
        assert_eq!(v["cost_usd"], 0.04);
        assert_eq!(v["generation_id"], "gen-m");
        assert!(v["manifest"].as_str().unwrap().ends_with(".json"));
        assert_eq!(
            serde_json::to_value(&res).unwrap()["content"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["audio_generations"], 1);
        assert_eq!(stats["audio_files"], 1);
        assert_eq!(stats["actual_cost_usd"], 0.04);

        let res = server
            .run_generate_music(
                args(Some("warm lo-fi loop"), &dir.path().join("inline.mp3")),
                true,
            )
            .await
            .unwrap();
        let full = serde_json::to_value(&res).unwrap();
        let audio_block = full["content"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["type"] == "audio")
            .expect("an audio content block is present");
        assert_eq!(audio_block["mimeType"], "audio/mpeg");
        assert!(!audio_block["data"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn generate_music_rejects_invalid_inputs_before_any_call() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let missing_prompt: &[&str] = &["prompt", "no defaults", "output_modalities=\"audio\""];
        for (case, input, want) in [
            (
                "missing prompt",
                serde_json::json!({"model": "m"}),
                missing_prompt,
            ),
            (
                "blank prompt",
                serde_json::json!({"model": "m", "prompt": "   "}),
                missing_prompt,
            ),
            (
                "sort is not a music routing key",
                serde_json::json!({"model": "m", "prompt": "x", "provider": {"sort": "cheapest"}}),
                &["sort"],
            ),
        ] {
            let args: GenerateMusicArgs = serde_json::from_value(input).unwrap();
            let err = server.run_generate_music(args, false).await.unwrap_err();
            for fragment in want {
                assert!(err.message.contains(fragment), "{case}: {}", err.message);
            }
        }
        assert_eq!(server.stats.snapshot()["requests_failed"], 0);
    }

    #[tokio::test]
    async fn generate_music_surfaces_provider_errors_and_counts_the_failure() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string("{\"error\":{\"message\":\"audio output not supported\"}}"),
            )
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let out = std::env::temp_dir().join("openrouter-mcp-music-fail/track.mp3");
        let err = server
            .run_generate_music(args(Some("anything"), &out), false)
            .await
            .unwrap_err();
        assert!(
            err.message.contains("audio output not supported"),
            "{}",
            err.message
        );
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_failed"], 1);
        assert_eq!(stats["audio_files"], 0);
    }
}
