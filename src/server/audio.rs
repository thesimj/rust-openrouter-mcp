use std::path::{Path, PathBuf};

use anyhow::Context as _;
use rmcp::{
    ErrorData, RoleServer,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock},
    service::RequestContext,
    tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::audio_gen::{self, SpeechGenRequest, TranscribeResult};
use crate::billing::Receipt;
use crate::openrouter::HttpFailure;
use crate::server::naming;
use crate::server::provider::AudioProviderArgs;
use crate::server::result::{
    attach_warnings_errors, client_wants_inline_previews, inline_audio_block, internal_error_from,
    invalid_params_from, json_text_result,
};
use crate::server::schema::{
    RequireFields, de_bool, de_lenient, de_opt_f64, non_blank, require_text, scalarize_nullable,
};
use crate::{output, transcript};

use super::OpenRouterServer;
use super::media;

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct TranscribeAudioArgs {
    /// Speech-to-text model id, e.g. "openai/whisper-1".
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Local audio file.
    #[serde(default)]
    pub path: Option<String>,
    /// Inline audio: raw base64 (needs `format`) or a `data:` URL.
    #[serde(default)]
    pub base64: Option<String>,
    /// wav, mp3, flac, m4a, ogg, webm, aac, aiff, pcm16 or pcm24 (support varies by
    /// provider). Inferred from the file extension or data URL when omitted.
    #[serde(default)]
    pub format: Option<String>,
    /// ISO-639-1 hint, e.g. "en"; improves accuracy.
    #[serde(default)]
    pub language: Option<String>,
    /// "json" (default; text only) or "verbose_json" (adds language, duration,
    /// segments, words). Some models reject verbose_json with a 400, e.g.
    /// openai/gpt-4o-transcribe, microsoft/mai-transcribe-1.5.
    #[serde(default)]
    pub response_format: Option<String>,
    /// "segment" and/or "word". Ignored unless response_format="verbose_json".
    #[serde(default)]
    pub timestamp_granularities: Vec<String>,
    /// Select providers only.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub temperature: Option<f64>,
    /// Data policy and per-provider options. Diarization: {"options": {"deepgram":
    /// {"diarize": true}}}, {"options": {"azure": {"diarization": {"enabled": true}}}}
    /// or {"options": {"elevenlabs": {"diarize": true}}}; verbose_json segments and/or
    /// words then carry "speaker" (ElevenLabs: words only). Groq vocabulary hints:
    /// {"options": {"groq": {"prompt": "..."}}}.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: AudioProviderArgs,
    /// Save the full response here as JSON (extension forced to .json; a failure is
    /// saved as <stem>.error.json) and return a summary instead: path, cost, word
    /// count, speakers (ids), speaker_seconds, word timings, preview. When omitted, a
    /// response over OPENROUTER_MCP_TRANSCRIPT_INLINE_MAX bytes (default 65536) is
    /// auto-saved in OPENROUTER_MCP_OUTPUT_DIR the same way; smaller ones return inline.
    #[serde(default)]
    pub output: Option<String>,
    /// With a saved response, also return the transcript text.
    #[serde(default, deserialize_with = "de_bool")]
    pub include_text: bool,
    /// Add "turns" ({speaker, start, end, text}; a new turn on a speaker change or a
    /// pause over 4 s), built from verbose_json words.
    #[serde(default, deserialize_with = "de_bool")]
    pub normalize: bool,
}

const DEFAULT_TRANSCRIPT_INLINE_MAX_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone)]
pub(crate) struct TranscriptAutoSave {
    pub inline_max_bytes: usize,
    pub dir: PathBuf,
}

impl TranscriptAutoSave {
    pub(crate) fn from_env() -> Self {
        Self {
            inline_max_bytes: crate::settings::env_number("OPENROUTER_MCP_TRANSCRIPT_INLINE_MAX")
                .unwrap_or(DEFAULT_TRANSCRIPT_INLINE_MAX_BYTES),
            dir: naming::output_dir(),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = RequireFields(&["input"]))]
pub(crate) struct GenerateAudioArgs {
    /// TTS model id, e.g. "hexgrad/kokoro-82m".
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Text to synthesize.
    #[serde(default)]
    pub input: Option<String>,
    /// Voice id from the model's supported_voices, e.g. "af_heart" for
    /// hexgrad/kokoro-82m.
    #[serde(default)]
    pub voice: Option<String>,
    /// Output format, e.g. "mp3" (default), "pcm" or "wav". Supported formats vary
    /// by model; a model without mp3 rejects the default, so pass one it supports.
    #[serde(default)]
    pub response_format: Option<String>,
    /// Select models only.
    #[serde(default, deserialize_with = "de_opt_f64")]
    pub speed: Option<f64>,
    /// Voice sample to clone (15 MiB decoded max; `format` optional).
    #[serde(default, deserialize_with = "de_lenient")]
    pub voice_reference: media::AudioInput,
    /// Transcript of the `voice_reference` sample (max 10000 characters); improves
    /// cloning on models that use it.
    #[serde(default)]
    pub voice_reference_text: Option<String>,
    /// Data policy and per-provider options, e.g. {"options": {"openai":
    /// {"instructions": "speak like a calm narrator"}}}.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: AudioProviderArgs,
    /// Save path; omit for an auto-named file in OPENROUTER_MCP_OUTPUT_DIR. The
    /// extension follows the returned audio.
    #[serde(default)]
    pub output: Option<String>,
}

#[tool_router(router = audio_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Generate speech (text-to-speech) and save it as an audio file. Find \
        models and their supported_voices: list_models output_modalities=speech. Pass `voice`: \
        ids are model-specific and most models have no default, so the call fails without one. \
        Voice-cloning models (e.g. fish-audio) take a `voice_reference` sample instead and need \
        no `voice`. Synchronous. Returns JSON with the saved path, mime and manifest path; the \
        manifest carries generation_id (this endpoint reports no cost). Sandboxed clients also \
        get an inline audio block when the file is small. For music use generate_music; for \
        speech-to-text use transcribe_audio.",
        annotations(
            title = "Generate Speech",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    async fn generate_audio(
        &self,
        Parameters(args): Parameters<GenerateAudioArgs>,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, ErrorData> {
        let inline = client_wants_inline_previews(&context);
        self.run_generate_audio(args, inline).await
    }

    pub(crate) async fn run_generate_audio(
        &self,
        args: GenerateAudioArgs,
        inline_previews: bool,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let input = require_text(
            "generate_audio",
            "speech",
            "input (the text to synthesize)",
            args.input,
        )?;

        let provider = args.provider.into_audio_provider()?;
        let voice_reference =
            resolve_voice_reference(args.voice_reference, args.voice_reference_text).await?;

        let model = args.model.clone();
        let req = SpeechGenRequest {
            model: args.model,
            input,
            voice: args.voice,
            response_format: args.response_format,
            speed: args.speed,
            voice_reference,
            provider,
        };
        let fmt = audio_gen::normalize_response_format(req.response_format.as_deref());
        let voice = audio_gen::normalize_voice(req.voice.as_deref());
        let mut tokens: Vec<&str> = Vec::new();
        tokens.extend(voice.as_deref());
        tokens.push(fmt.as_str());
        let output = naming::resolve_output_base(
            args.output,
            naming::MediaKind::Audio,
            &model,
            &tokens,
            None,
        );

        match audio_gen::run_job(&self.client, req, &output).await {
            Ok(result) => {
                self.stats.record_audio(&model, None);
                let mut env = json!({
                    "ok": true,
                    "kind": "audio",
                    "model": result.model,
                    "audio": {
                        "path": result.audio.path.to_string_lossy(),
                        "mime": result.audio.mime,
                        "voice": result.audio.voice,
                        "response_format": result.audio.response_format,
                    },
                    "manifest": result.manifest_path.to_string_lossy(),
                });
                attach_warnings_errors(&mut env, &result.warnings, &[]);
                let mut res = json_text_result(&env)?;
                if inline_previews {
                    res.content
                        .extend(inline_audio_block(result.audio.path, result.audio.mime).await?);
                }
                Ok(res)
            }
            Err(e) => {
                self.stats.record_audio_failure(&model, &e);
                Err(internal_error_from(&e))
            }
        }
    }

    #[tool(
        description = "Transcribe speech to text. Find models: list_models \
        output_modalities=transcription (they are not in the default list). Pass exactly one of \
        `path` or `base64` (25 MiB max). microsoft/mai-transcribe-2 accepts only wav, mp3 and \
        flac. Synchronous, with a 60-second upstream timeout per request: split long \
        recordings. Returns the transcript text, or the full response object with \
        response_format=\"verbose_json\", then a block with generation_id; a saved response \
        returns a summary instead (see `output`). For speaker diarization see `provider`; \
        describe_model's supports_diarization is false for some models that do diarize (e.g. \
        deepgram/nova-3), so do not rely on it. To create speech from text use generate_audio.",
        annotations(
            title = "Transcribe Audio",
            read_only_hint = false,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    pub(crate) async fn transcribe_audio(
        &self,
        Parameters(mut args): Parameters<TranscribeAudioArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let output = non_blank(args.output.take());
        let options = TranscriptOptions {
            include_text: args.include_text,
            normalize: args.normalize,
        };
        let req = resolve_transcribe_request(args).await?;

        let model = req.model.clone();
        let output = output.map(|o| self.transcript_path(Some(o), &model));
        let mut unsaved_error = None;
        let outcome = match audio_gen::transcribe(&self.client, req).await {
            Ok(result) => {
                let receipt = Receipt {
                    cost: result.cost,
                    generation_id: result.generation_id.clone(),
                };
                self.deliver_transcript(result, &model, output, options)
                    .await
                    .map_err(|error| receipt.attach(error))
            }
            Err(error) => {
                if let Some(path) = &output {
                    unsaved_error = save_error_report(path, &error).await.err();
                }
                Err(error)
            }
        };
        self.finish_text_call(
            &model,
            outcome,
            |reply| reply.cost,
            |reply| Ok(reply.result),
        )
        .await
        .map_err(|mut error| {
            if let Some(unsaved) = unsaved_error {
                error.message = format!("{}; {unsaved:#}", error.message).into();
            }
            error
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct TranscriptOptions {
    include_text: bool,
    normalize: bool,
}

struct TranscriptReply {
    cost: Option<f64>,
    result: CallToolResult,
}

const NO_WORDS_FOR_TURNS: &str = "normalize was requested but the response has no words to \
     build turns from; request response_format=\"verbose_json\" (and word timestamps where the \
     provider needs them)";

impl OpenRouterServer {
    fn transcript_path(&self, output: Option<String>, model: &str) -> PathBuf {
        naming::resolve_output_base_in(
            &self.transcript_auto_save.dir,
            output,
            naming::MediaKind::Transcript,
            model,
            &[],
            None,
        )
        .with_extension("json")
    }

    async fn deliver_transcript(
        &self,
        result: TranscribeResult,
        model: &str,
        output: Option<PathBuf>,
        options: TranscriptOptions,
    ) -> anyhow::Result<TranscriptReply> {
        let TranscribeResult {
            text,
            cost,
            generation_id,
            mut body,
            verbose,
            mut warnings,
        } = result;
        if options.normalize {
            add_turns(&mut body, &mut warnings);
        }
        let (path, saved, note) = match output {
            Some(path) => (path, serde_json::to_vec_pretty(&body)?, None),
            None => {
                let pretty_body = verbose
                    .then(|| serde_json::to_vec_pretty(&body))
                    .transpose()?;
                let inline_bytes = pretty_body.as_ref().map_or(text.len(), Vec::len);
                let limit = self.transcript_auto_save.inline_max_bytes;
                if inline_bytes <= limit {
                    let result = inline_transcript(text, body, verbose, warnings, generation_id)?;
                    return Ok(TranscriptReply { cost, result });
                }
                let saved = match pretty_body {
                    Some(saved) => saved,
                    None => serde_json::to_vec_pretty(&body)?,
                };
                let note = format!(
                    "auto-saved: the {inline_bytes}-byte response is larger than \
                     OPENROUTER_MCP_TRANSCRIPT_INLINE_MAX ({limit} bytes); pass output to \
                     choose the path"
                );
                (self.transcript_path(None, model), saved, Some(note))
            }
        };
        output::write_bytes(&path, &saved)
            .await
            .with_context(|| format!("could not save the transcription to {}", path.display()))?;

        let mut summary = transcript::summarize(&body);
        summary.insert("saved".into(), path.to_string_lossy().into());
        summary.insert("bytes".into(), saved.len().into());
        summary.insert("model".into(), model.into());
        if let Some(id) = &generation_id {
            summary.insert("generation_id".into(), id.as_str().into());
        }
        if !warnings.is_empty() {
            summary.insert("warnings".into(), warnings.into());
        }
        if let Some(note) = note {
            summary.insert("note".into(), note.into());
        }
        let mut content = vec![ContentBlock::text(serde_json::to_string_pretty(&summary)?)];
        content.extend(generation_id_block(generation_id, Vec::new()));
        if options.include_text {
            content.push(ContentBlock::text(text));
        }
        Ok(TranscriptReply {
            cost,
            result: CallToolResult::success(content),
        })
    }
}

fn add_turns(body: &mut Value, warnings: &mut Vec<String>) {
    let turns = transcript::turns(body);
    match body.as_object_mut() {
        Some(fields) if !turns.is_empty() => {
            fields.insert("turns".into(), turns.into());
        }
        _ => warnings.push(NO_WORDS_FOR_TURNS.to_string()),
    }
}

fn inline_transcript(
    text: String,
    mut body: Value,
    verbose: bool,
    warnings: Vec<String>,
    generation_id: Option<String>,
) -> anyhow::Result<CallToolResult> {
    let (first, block_warnings) = if verbose {
        append_warnings(&mut body, warnings);
        (serde_json::to_string_pretty(&body)?, Vec::new())
    } else {
        (text, warnings)
    };
    let mut content = vec![ContentBlock::text(first)];
    content.extend(generation_id_block(generation_id, block_warnings));
    Ok(CallToolResult::success(content))
}

fn append_warnings(body: &mut Value, warnings: Vec<String>) {
    if warnings.is_empty() {
        return;
    }
    let Some(fields) = body.as_object_mut() else {
        return;
    };
    if let Value::Array(existing) = fields
        .entry("warnings")
        .or_insert_with(|| Value::Array(Vec::new()))
    {
        existing.extend(warnings.into_iter().map(Value::from));
    }
}

fn generation_id_block(
    generation_id: Option<String>,
    warnings: Vec<String>,
) -> Option<ContentBlock> {
    let mut meta = Map::new();
    if let Some(id) = generation_id {
        meta.insert("generation_id".into(), id.into());
    }
    if !warnings.is_empty() {
        meta.insert("warnings".into(), warnings.into());
    }
    (!meta.is_empty()).then(|| ContentBlock::text(Value::Object(meta).to_string()))
}

async fn save_error_report(transcript: &Path, error: &anyhow::Error) -> anyhow::Result<()> {
    let mut report = json!({ "error": format!("{error:#}") });
    if let Some(failure) = error.downcast_ref::<HttpFailure>() {
        report["status"] = failure.status.as_u16().into();
        report["body"] = failure.body.as_str().into();
    }
    let path = transcript.with_extension("error.json");
    output::write_bytes(&path, &serde_json::to_vec_pretty(&report)?)
        .await
        .with_context(|| format!("could not save the error to {}", path.display()))
}

async fn resolve_transcribe_request(
    args: TranscribeAudioArgs,
) -> Result<audio_gen::TranscribeRequest, ErrorData> {
    let source = media::AudioInput {
        path: args.path,
        base64: args.base64,
        format: args.format,
    };
    let audio = media::resolve_audio_input(source, "base64 audio needs an explicit format").await?;

    Ok(audio_gen::TranscribeRequest {
        model: args.model,
        audio,
        language: non_blank(args.language),
        response_format: args.response_format,
        timestamp_granularities: args.timestamp_granularities,
        temperature: args.temperature,
        provider: args.provider.into_audio_provider()?,
    })
}

pub(crate) async fn resolve_voice_reference(
    reference: media::AudioInput,
    text: Option<String>,
) -> Result<Option<audio_gen::VoiceReference>, ErrorData> {
    let text = non_blank(text);
    if reference.is_empty() {
        if text.is_some() {
            return Err(ErrorData::invalid_params(
                "voice_reference_text needs a sample: pass voice_reference with exactly one \
                 of path or base64",
                None,
            ));
        }
        return Ok(None);
    }
    let (data, format) = media::load_audio_input(reference).await?;
    crate::resources::run_blocking(move || {
        audio_gen::VoiceReference::new(&data, format.as_deref(), text.as_deref())
    })
    .await
    .map(Some)
    .map_err(|e| invalid_params_from(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn speech_args(out: &std::path::Path) -> GenerateAudioArgs {
        GenerateAudioArgs {
            model: "openai/gpt-4o-mini-tts".to_string(),
            input: Some("hello".to_string()),
            voice: Some("alloy".to_string()),
            response_format: None,
            speed: None,
            voice_reference: Default::default(),
            voice_reference_text: None,
            provider: Default::default(),
            output: Some(out.to_string_lossy().into_owned()),
        }
    }

    async fn mock_speech() -> MockServer {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/speech"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "audio/mpeg")
                    .set_body_bytes(b"ID3-FAKE".to_vec()),
            )
            .mount(&mock)
            .await;
        mock
    }

    #[tokio::test]
    async fn generate_audio_saves_the_audio_and_inlines_it_only_for_sandboxed_clients() {
        let mock = mock_speech().await;
        let server = server_for(mock.uri());
        let dir = tempfile::tempdir().unwrap();
        let res = server
            .run_generate_audio(speech_args(&dir.path().join("voice.mp3")), false)
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["ok"], true);
        assert_eq!(v["kind"], "audio");
        assert_eq!(v["audio"]["voice"], "alloy");
        assert_eq!(v["audio"]["mime"], "audio/mpeg");
        assert!(v["audio"]["path"].as_str().unwrap().ends_with(".mp3"));
        assert_eq!(content_blocks(&res).len(), 1);

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["audio_files"], 1);

        let res = server
            .run_generate_audio(speech_args(&dir.path().join("inline.mp3")), true)
            .await
            .unwrap();
        let blocks = content_blocks(&res);
        let audio_block = blocks
            .iter()
            .find(|c| c["type"] == "audio")
            .expect("an audio content block is present");
        assert_eq!(audio_block["mimeType"], "audio/mpeg");
        assert!(!audio_block["data"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn generate_audio_forwards_the_provider_to_the_wire_and_the_manifest() {
        let (fixture_options, fixture_wire) =
            crate::server::test_support::provider_options_fixture();
        for (case, provider, want) in [
            (
                "data policy with a mixed-case enum",
                serde_json::from_value(
                    serde_json::json!({"zdr": true, "data_collection": "Allow"}),
                )
                .unwrap(),
                serde_json::json!({"zdr": true, "data_collection": "allow"}),
            ),
            (
                "shared per-provider options fixture",
                AudioProviderArgs {
                    options: fixture_options.clone(),
                    ..Default::default()
                },
                fixture_wire.clone(),
            ),
        ] {
            let mock = mock_speech().await;
            let dir = tempfile::tempdir().unwrap();
            let mut args = speech_args(&dir.path().join("voice.mp3"));
            args.provider = provider;
            let res = server_for(mock.uri())
                .run_generate_audio(args, false)
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let sent: serde_json::Value = mock.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert_eq!(sent["voice"], "alloy", "{case}");
            assert_eq!(sent["provider"], want, "{case}");
            let manifest = read_json(std::path::Path::new(
                tool_result_json(&res)["manifest"].as_str().unwrap(),
            ));
            assert_eq!(manifest["provider"], want, "{case}");
        }
    }

    #[tokio::test]
    async fn generate_audio_rejects_invalid_inputs_before_any_call() {
        let server = server_for("http://127.0.0.1:9".to_string());
        let long_text = "x".repeat(10_001);
        for (case, input, want, absent) in [
            (
                "missing input with a blank voice",
                serde_json::json!({"model": "m", "voice": "  "}),
                &["input", "no defaults"][..],
                &["voice"][..],
            ),
            (
                "voice_reference_text over the character cap",
                serde_json::json!({"model": "m", "input": "hello", "voice_reference": {"base64": "QUJD"}, "voice_reference_text": long_text}),
                &["10000"],
                &[],
            ),
            (
                "voice_reference with both path and base64",
                serde_json::json!({"model": "m", "input": "hello", "voice_reference": {"base64": "QUJD", "path": "sample.wav"}}),
                &["exactly one of"],
                &[],
            ),
            (
                "voice_reference_text without a sample",
                serde_json::json!({"model": "m", "input": "hello", "voice_reference_text": "orphan transcript"}),
                &["voice_reference"],
                &[],
            ),
            (
                "voice_reference with only a format",
                serde_json::json!({"model": "m", "input": "hello", "voice_reference": {"format": "wav"}}),
                &["exactly one of"],
                &[],
            ),
            (
                "voice_reference with invalid base64",
                serde_json::json!({"model": "m", "input": "hello", "voice_reference": {"base64": "not base64!"}}),
                &[],
                &[],
            ),
            (
                "provider option that is not an object",
                serde_json::json!({"model": "m", "input": "hello", "provider": {"options": {"openai": "cheerful"}}}),
                &["openai"],
                &[],
            ),
        ] {
            let args: GenerateAudioArgs = serde_json::from_value(input).unwrap();
            let err = server.run_generate_audio(args, false).await.unwrap_err();
            assert_eq!(
                err.code,
                rmcp::model::ErrorCode::INVALID_PARAMS,
                "{case}: {}",
                err.message
            );
            for fragment in want {
                assert!(err.message.contains(fragment), "{case}: {}", err.message);
            }
            for fragment in absent {
                assert!(!err.message.contains(fragment), "{case}: {}", err.message);
            }
        }
        assert_eq!(server.stats.snapshot()["requests_failed"], 0);
    }

    #[tokio::test]
    async fn generate_audio_sends_a_voice_reference_from_base64_or_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("voice-ref.flac");
        std::fs::write(&file, b"ABC").unwrap();
        for (case, input, want_references, want_voice) in [
            (
                "data URL with its transcript and no voice",
                serde_json::json!({
                    "model": "fish-audio/s1",
                    "input": "hello",
                    "voice_reference": {"base64": "data:audio/wav;base64,QUJD"},
                    "voice_reference_text": "the sample words",
                    "output": dir.path().join("clone.mp3").to_string_lossy(),
                }),
                serde_json::json!([
                    {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}},
                    {"type": "text", "text": "the sample words"}
                ]),
                None,
            ),
            (
                "local file beside a voice",
                serde_json::json!({
                    "model": "openai/gpt-4o-mini-tts",
                    "input": "hello",
                    "voice": "alloy",
                    "voice_reference": {"path": file.to_string_lossy()},
                    "output": dir.path().join("clone-file.mp3").to_string_lossy(),
                }),
                serde_json::json!([
                    {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "flac"}}
                ]),
                Some("alloy"),
            ),
        ] {
            let mock = mock_speech().await;
            let args: GenerateAudioArgs = serde_json::from_value(input).unwrap();
            let res = server_for(mock.uri())
                .run_generate_audio(args, false)
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let v = tool_result_json(&res);
            assert_eq!(v["ok"], true, "{case}");
            assert_eq!(v["audio"]["voice"], serde_json::json!(want_voice), "{case}");

            let sent: serde_json::Value = mock.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert_eq!(sent["input_references"], want_references, "{case}");
            assert_eq!(
                sent.get("voice"),
                want_voice.map(serde_json::Value::from).as_ref(),
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn transcribe_audio_sends_the_audio_and_returns_the_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("clip.flac");
        std::fs::write(&file, b"ABC").unwrap();
        for (case, source, want_audio) in [
            (
                "base64 data URL",
                serde_json::json!({"base64": "data:audio/mp3;base64,QUJD"}),
                serde_json::json!({"data": "QUJD", "format": "mp3"}),
            ),
            (
                "local file with an inferred format",
                serde_json::json!({"path": file.to_string_lossy()}),
                serde_json::json!({"data": "QUJD", "format": "flac"}),
            ),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/audio/transcriptions"))
                .and(wiremock::matchers::body_partial_json(serde_json::json!({
                    "model": "openai/whisper-1",
                    "input_audio": want_audio,
                    "language": "en"
                })))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-generation-id", "gen-stt")
                        .set_body_json(serde_json::json!({
                            "text": "hello there",
                            "usage": { "seconds": 1.5, "tokens": 4, "cost": 0.0004 }
                        })),
                )
                .mount(&mock)
                .await;

            let mut input = serde_json::json!({"model": "openai/whisper-1", "language": "en"});
            input
                .as_object_mut()
                .unwrap()
                .extend(source.as_object().unwrap().clone());
            let server = server_for(mock.uri());
            let res = server
                .transcribe_audio(Parameters(serde_json::from_value(input).unwrap()))
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let blocks = content_blocks(&res);
            assert_eq!(blocks[0]["text"], "hello there", "{case}");
            assert_eq!(
                blocks[1]["text"], r#"{"generation_id":"gen-stt"}"#,
                "{case}"
            );

            let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
            assert_eq!(stats["text_generations"], 1, "{case}");
            assert_eq!(stats["actual_cost_usd"], 0.0004, "{case}");
        }
    }

    #[tokio::test]
    async fn transcribe_audio_rejects_invalid_inputs_before_any_call() {
        let server = server_for("http://127.0.0.1:9".to_string());
        for (case, input, want) in [
            (
                "no source",
                serde_json::json!({"model": "m"}),
                "exactly one of",
            ),
            (
                "both path and base64",
                serde_json::json!({"model": "m", "path": "a.mp3", "base64": "QUJD"}),
                "exactly one of",
            ),
            (
                "raw base64 without a format",
                serde_json::json!({"model": "m", "base64": "QUJD"}),
                "explicit format",
            ),
            (
                "path without an audio extension",
                serde_json::json!({"model": "m", "path": "note.txt"}),
                "could not infer",
            ),
            (
                "invalid base64",
                serde_json::json!({"model": "m", "base64": "not base64!", "format": "mp3"}),
                "invalid base64",
            ),
            (
                "unsupported format",
                serde_json::json!({"model": "m", "base64": "QUJD", "format": "exe"}),
                "unsupported audio format",
            ),
            (
                "provider option that is not an object",
                serde_json::json!({
                    "model": "m",
                    "base64": "data:audio/mp3;base64,QUJD",
                    "provider": {"options": {"deepgram": "diarize"}}
                }),
                "deepgram",
            ),
        ] {
            let args: TranscribeAudioArgs = serde_json::from_value(input).unwrap();
            let err = server.transcribe_audio(Parameters(args)).await.unwrap_err();
            assert_eq!(
                err.code,
                rmcp::model::ErrorCode::INVALID_PARAMS,
                "{case}: {}",
                err.message
            );
            assert!(err.message.contains(want), "{case}: {}", err.message);
        }
        let stats = server.stats.snapshot();
        assert_eq!(stats["requests_failed"], 0, "{stats}");
    }

    #[tokio::test]
    async fn transcribe_audio_verbose_json_returns_the_full_response_object() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .and(wiremock::matchers::body_partial_json(serde_json::json!({
                "model": "openai/whisper-1",
                "input_audio": { "data": "QUJD", "format": "mp3" },
                "response_format": "verbose_json",
                "timestamp_granularities": ["word", "segment"]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "text": "hello there",
                "language": "english",
                "duration": 1.5,
                "segments": [{"id": 0, "text": "hello there"}],
                "words": [{"word": "hello", "start": 0.0, "end": 0.4}],
                "usage": { "cost": 0.0004 }
            })))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server
            .transcribe_audio(Parameters(TranscribeAudioArgs {
                model: "openai/whisper-1".to_string(),
                path: None,
                base64: Some("data:audio/mp3;base64,QUJD".to_string()),
                format: None,
                language: None,
                response_format: Some("verbose_json".to_string()),
                timestamp_granularities: vec!["word".to_string(), "segment".to_string()],
                temperature: None,
                provider: Default::default(),
                output: None,
                include_text: false,
                normalize: false,
            }))
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["text"], "hello there");
        assert_eq!(v["language"], "english");
        assert_eq!(v["duration"], 1.5);
        assert!(v["segments"].is_array());
        assert!(v["words"].is_array());

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["actual_cost_usd"], 0.0004);
    }

    #[tokio::test]
    async fn transcribe_audio_forwards_the_provider_to_the_wire() {
        let (_, fixture_wire) = crate::server::test_support::provider_options_fixture();
        for (case, provider, want) in [
            (
                "diarization options",
                serde_json::json!({"options": {"deepgram": {"diarize": true}}}),
                serde_json::json!({"options": {"deepgram": {"diarize": true}}}),
            ),
            (
                "data policy with a lenient bool",
                serde_json::json!({"zdr": "true", "data_collection": "deny"}),
                serde_json::json!({"zdr": true, "data_collection": "deny"}),
            ),
            (
                "shared per-provider options fixture",
                fixture_wire.clone(),
                fixture_wire.clone(),
            ),
        ] {
            let mock = mock_transcription(serde_json::json!({ "text": "ok" })).await;
            let args: TranscribeAudioArgs = serde_json::from_value(serde_json::json!({
                "model": "deepgram/nova-3",
                "base64": "data:audio/mp3;base64,QUJD",
                "provider": provider
            }))
            .unwrap();
            server_for(mock.uri())
                .transcribe_audio(Parameters(args))
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));
            let sent: serde_json::Value = mock.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert_eq!(sent["provider"], want, "{case}");
        }
    }

    async fn mock_transcription(body: serde_json::Value) -> MockServer {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-stt")
                    .set_body_json(body),
            )
            .mount(&mock)
            .await;
        mock
    }

    fn verbose_args(output: Option<&std::path::Path>) -> TranscribeAudioArgs {
        TranscribeAudioArgs {
            model: "elevenlabs/scribe-v2".to_string(),
            path: None,
            base64: Some("data:audio/mp3;base64,QUJD".to_string()),
            format: None,
            language: None,
            response_format: Some("verbose_json".to_string()),
            timestamp_granularities: vec![],
            temperature: None,
            provider: Default::default(),
            output: output.map(|p| p.to_string_lossy().into_owned()),
            include_text: false,
            normalize: false,
        }
    }

    fn scribe_body() -> serde_json::Value {
        serde_json::json!({
            "text": "hello there friend",
            "language": "eng",
            "duration": 4.0,
            "segments": [{"id": 0, "start": 0.0, "end": 4.0, "text": "hello there friend"}],
            "words": [
                {"word": "hello", "start": 0.0, "end": 0.5, "speaker": 0, "type": "word"},
                {"word": "there", "start": 0.6, "end": 1.0, "speaker": 0, "type": "word"},
                {"word": "friend", "start": 3.0, "end": 4.0, "speaker": 1, "type": "word"}
            ],
            "usage": {"cost": 0.0717, "seconds": 4.0}
        })
    }

    fn content_blocks(res: &CallToolResult) -> Vec<serde_json::Value> {
        serde_json::to_value(res).unwrap()["content"]
            .as_array()
            .unwrap()
            .clone()
    }

    fn read_json(path: &std::path::Path) -> serde_json::Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn transcribe_audio_with_output_saves_the_raw_response_and_returns_a_summary() {
        for (case, out, saved, include_text) in [
            (
                "json path",
                "chunk0.scribe.json",
                "chunk0.scribe.json",
                false,
            ),
            (
                "missing parent dirs and a forced json extension",
                "a/b/chunk0.txt",
                "a/b/chunk0.json",
                false,
            ),
            ("include_text", "chunk.json", "chunk.json", true),
        ] {
            let mock = mock_transcription(scribe_body()).await;
            let dir = tempfile::tempdir().unwrap();
            let out = dir.path().join(out);
            let saved = dir.path().join(saved);
            let mut args = verbose_args(Some(&out));
            args.include_text = include_text;
            let server = server_for(mock.uri());
            let res = server
                .transcribe_audio(Parameters(args))
                .await
                .unwrap_or_else(|e| panic!("{case}: {}", e.message));

            assert_eq!(read_json(&saved), scribe_body(), "{case}");
            assert_eq!(out.exists(), out == saved, "{case}");
            let summary = tool_result_json(&res);
            assert_eq!(summary["saved"], saved.to_string_lossy().as_ref(), "{case}");
            assert_eq!(
                summary["bytes"],
                std::fs::metadata(&saved).unwrap().len(),
                "{case}"
            );
            assert_eq!(summary["model"], "elevenlabs/scribe-v2", "{case}");
            assert_eq!(summary["generation_id"], "gen-stt", "{case}");
            assert_eq!(summary["cost"], 0.0717, "{case}");
            assert_eq!(summary["usage_seconds"], 4.0, "{case}");
            assert_eq!(summary["words"], 3, "{case}");
            assert_eq!(summary["segments"], 1, "{case}");
            assert_eq!(summary["speakers"], serde_json::json!([0, 1]), "{case}");
            assert!(summary.get("text").is_none(), "{case}: {summary}");
            let blocks = content_blocks(&res);
            assert_eq!(
                blocks.len(),
                2 + usize::from(include_text),
                "{case}: {blocks:?}"
            );
            assert_eq!(
                blocks[1]["text"], r#"{"generation_id":"gen-stt"}"#,
                "{case}"
            );
            if include_text {
                assert_eq!(blocks[2]["text"], "hello there friend", "{case}");
            }

            let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
            assert_eq!(stats["text_generations"], 1, "{case}");
            assert_eq!(stats["actual_cost_usd"], 0.0717, "{case}");
        }
    }

    #[tokio::test]
    async fn transcribe_audio_output_keeps_the_provider_key_order() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                r#"{"text":"hi","words":[{"word":"hi","start":0.0,"end":0.5}],"usage":{"seconds":0.5,"cost":0.01}}"#,
                "application/json",
            ))
            .mount(&mock)
            .await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("ordered.json");
        server_for(mock.uri())
            .transcribe_audio(Parameters(verbose_args(Some(&out))))
            .await
            .unwrap();

        let saved = std::fs::read_to_string(&out).unwrap();
        let expected = r#"{
  "text": "hi",
  "words": [
    {
      "word": "hi",
      "start": 0.0,
      "end": 0.5
    }
  ],
  "usage": {
    "seconds": 0.5,
    "cost": 0.01
  }
}"#;
        assert_eq!(saved, expected);
    }

    #[tokio::test]
    async fn transcribe_audio_error_with_output_saves_error_json_and_returns_the_error() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(
                ResponseTemplate::new(503)
                    .set_body_string(r#"{"error":{"message":"upstream overloaded"}}"#),
            )
            .mount(&mock)
            .await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("chunk0.scribe.json");
        let server = server_for(mock.uri());
        let err = server
            .transcribe_audio(Parameters(verbose_args(Some(&out))))
            .await
            .unwrap_err();
        assert!(err.message.contains("503"), "got: {}", err.message);
        assert!(
            !err.message.contains("could not save"),
            "got: {}",
            err.message
        );

        assert!(!out.exists());
        let report = read_json(&dir.path().join("chunk0.scribe.error.json"));
        assert_eq!(report["error"], err.message.as_ref());
        assert_eq!(report["status"], 503);
        assert_eq!(
            report["body"],
            r#"{"error":{"message":"upstream overloaded"}}"#
        );
        assert_eq!(server.stats.snapshot()["requests_failed"], 1);
    }

    #[tokio::test]
    async fn transcribe_audio_error_keeps_the_original_error_when_the_error_file_fails() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/audio/transcriptions"))
            .respond_with(ResponseTemplate::new(503).set_body_string("overloaded"))
            .mount(&mock)
            .await;
        let dir = tempfile::tempdir().unwrap();
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"").unwrap();
        let server = server_for(mock.uri());
        let err = server
            .transcribe_audio(Parameters(verbose_args(Some(&blocker.join("chunk.json")))))
            .await
            .unwrap_err();
        assert!(
            err.message
                .starts_with("OpenRouter /audio/transcriptions returned 503"),
            "got: {}",
            err.message
        );
        assert!(err.message.contains("overloaded"), "got: {}", err.message);
        assert!(
            err.message.contains("chunk.error.json"),
            "got: {}",
            err.message
        );
        assert_eq!(server.stats.snapshot()["requests_failed"], 1);
    }

    #[tokio::test]
    async fn transcribe_audio_without_output_auto_saves_only_above_the_inline_limit() {
        let body = serde_json::json!({ "text": "short clip", "usage": {"cost": 0.001} });
        let mock = mock_transcription(body.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let mut server = server_for(mock.uri());
        let args = || {
            let mut args = verbose_args(None);
            args.response_format = None;
            Parameters(args)
        };

        server.transcript_auto_save = TranscriptAutoSave {
            inline_max_bytes: "short clip".len(),
            dir: dir.path().to_path_buf(),
        };
        let res = server.transcribe_audio(args()).await.unwrap();
        let blocks = content_blocks(&res);
        assert_eq!(blocks[0]["text"], "short clip");
        assert_eq!(blocks[1]["text"], r#"{"generation_id":"gen-stt"}"#);
        assert_eq!(blocks.len(), 2);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        server.transcript_auto_save.inline_max_bytes = "short clip".len() - 1;
        let res = server.transcribe_audio(args()).await.unwrap();
        let summary = tool_result_json(&res);
        let saved = std::path::PathBuf::from(summary["saved"].as_str().unwrap());
        assert_eq!(saved.parent(), Some(dir.path()));
        let name = saved.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("transcript_"), "{name}");
        assert!(name.ends_with(".json"), "{name}");
        assert_eq!(read_json(&saved), body);
        let note = summary["note"].as_str().unwrap();
        assert!(note.contains("auto-saved"), "{note}");
        assert!(
            note.contains("OPENROUTER_MCP_TRANSCRIPT_INLINE_MAX"),
            "{note}"
        );
    }

    #[tokio::test]
    async fn transcribe_audio_saves_cyrillic_text_unescaped() {
        let body = serde_json::json!({
            "text": "Чи були твого агента",
            "words": [{"word": "Чи", "start": 0.0, "end": 0.3, "speaker": 0}]
        });
        let mock = mock_transcription(body.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("uk.json");
        let res = server_for(mock.uri())
            .transcribe_audio(Parameters(verbose_args(Some(&out))))
            .await
            .unwrap();
        let raw = std::fs::read_to_string(&out).unwrap();
        assert!(raw.contains("Чи були твого агента"), "{raw}");
        assert!(!raw.contains("\\u"), "{raw}");
        assert_eq!(read_json(&out), body);
        assert_eq!(tool_result_json(&res)["preview"], "Чи були твого агента");
    }

    #[tokio::test]
    async fn transcribe_audio_puts_the_ignored_verbose_json_warning_beside_the_body() {
        let body = serde_json::json!({ "text": "hi", "usage": {"cost": 0.001} });
        let mock = mock_transcription(body.clone()).await;
        let server = server_for(mock.uri());

        let inline = tool_result_json(
            &server
                .transcribe_audio(Parameters(verbose_args(None)))
                .await
                .unwrap(),
        );
        assert_eq!(inline["text"], "hi");
        assert!(inline["warnings"][0].as_str().unwrap().contains("ignored"));

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("hi.json");
        let summary = tool_result_json(
            &server
                .transcribe_audio(Parameters(verbose_args(Some(&out))))
                .await
                .unwrap(),
        );
        assert!(summary["warnings"][0].as_str().unwrap().contains("ignored"));
        assert_eq!(read_json(&out), body);
    }

    #[tokio::test]
    async fn transcribe_audio_normalize_adds_turns_to_the_saved_file_and_the_inline_object() {
        let mock = mock_transcription(scribe_body()).await;
        let server = server_for(mock.uri());
        let expected = serde_json::json!([
            {"speaker": 0, "start": 0.0, "end": 1.0, "text": "hello there"},
            {"speaker": 1, "start": 3.0, "end": 4.0, "text": "friend"}
        ]);

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("turns.json");
        let mut args = verbose_args(Some(&out));
        args.normalize = true;
        let summary = tool_result_json(&server.transcribe_audio(Parameters(args)).await.unwrap());
        assert!(summary.get("warnings").is_none(), "{summary}");
        assert_eq!(read_json(&out)["turns"], expected);

        let mut args = verbose_args(None);
        args.normalize = true;
        let inline = tool_result_json(&server.transcribe_audio(Parameters(args)).await.unwrap());
        assert_eq!(inline["turns"], expected);
        assert!(inline["words"].is_array());
    }

    #[tokio::test]
    async fn transcribe_audio_normalize_without_words_warns() {
        let mock = mock_transcription(serde_json::json!({ "text": "hi" })).await;
        let server = server_for(mock.uri());

        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("no-words.json");
        let mut args = verbose_args(Some(&out));
        args.response_format = None;
        args.normalize = true;
        let summary = tool_result_json(&server.transcribe_audio(Parameters(args)).await.unwrap());
        assert!(
            summary["warnings"][0]
                .as_str()
                .unwrap()
                .contains("normalize")
        );
        assert!(read_json(&out).get("turns").is_none());

        let mut args = verbose_args(None);
        args.response_format = None;
        args.normalize = true;
        let res = server.transcribe_audio(Parameters(args)).await.unwrap();
        let blocks = content_blocks(&res);
        assert_eq!(blocks[0]["text"], "hi");
        let meta: serde_json::Value =
            serde_json::from_str(blocks[1]["text"].as_str().unwrap()).unwrap();
        assert_eq!(meta["generation_id"], "gen-stt");
        assert!(meta["warnings"][0].as_str().unwrap().contains("normalize"));
    }
}
