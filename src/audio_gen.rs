use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use base64::Engine;

use crate::manifest::{self, AudioManifest, AudioOutputMeta};
use crate::openrouter::{
    AudioProvider, InputAudio, OpenRouterClient, SpeechBody, SpeechInputReference,
    SpeechReferenceAudio, TranscriptionBody,
};

pub(crate) const INPUT_AUDIO_FORMATS: [&str; 10] = [
    "wav", "mp3", "flac", "m4a", "ogg", "webm", "aac", "aiff", "pcm16", "pcm24",
];

const MAX_INPUT_AUDIO_BYTES: usize = 25 * 1024 * 1024;

pub const MAX_VOICE_REFERENCE_BYTES: usize = 15 * 1024 * 1024;

pub const MAX_VOICE_REFERENCE_TEXT_CHARS: usize = 10_000;

fn input_audio_format(ext: &str) -> Option<&'static str> {
    let ext = ext.trim().to_ascii_lowercase();
    let ext = match ext.as_str() {
        "mpeg" => "mp3",
        "mp4" | "x-m4a" => "m4a",
        "x-wav" | "wave" => "wav",
        "x-flac" => "flac",
        "aif" | "x-aiff" => "aiff",
        other => other,
    };
    INPUT_AUDIO_FORMATS.into_iter().find(|f| *f == ext)
}

#[derive(Debug, Clone)]
pub struct TranscribeRequest {
    pub model: String,
    pub audio: InputAudio,
    pub language: Option<String>,
    pub response_format: Option<String>,
    pub timestamp_granularities: Vec<String>,
    pub temperature: Option<f64>,
    pub provider: Option<AudioProvider>,
}

pub struct TranscribeResult {
    pub text: String,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
    pub body: serde_json::Value,
    pub verbose: bool,
    pub warnings: Vec<String>,
}

pub async fn read_audio_file(
    path: &Path,
    format_override: Option<&str>,
) -> Result<(String, String)> {
    let format = match format_override {
        Some(f) => {
            input_audio_format(f).with_context(|| format!("unsupported audio format {f:?}"))?
        }
        None => {
            let ext = path.extension().unwrap_or_default().to_string_lossy();
            input_audio_format(&ext).with_context(|| {
                format!(
                    "could not infer the audio format from {}; pass format explicitly (one of: {})",
                    path.display(),
                    INPUT_AUDIO_FORMATS.join(", ")
                )
            })?
        }
    };

    let path = path.to_path_buf();
    let format = format.to_string();
    crate::resources::run_blocking(move || {
        let bytes = crate::resources::read_file_limited(&path, MAX_INPUT_AUDIO_BYTES)?;
        Ok((
            base64::engine::general_purpose::STANDARD.encode(bytes),
            format,
        ))
    })
    .await
}

pub(crate) fn validate_inline_audio(data: &str, format: &str) -> Result<(String, String)> {
    let (data, format) =
        validate_inline_audio_within(data, Some(format), MAX_INPUT_AUDIO_BYTES, "input audio")?;
    Ok((data, format.unwrap_or_default()))
}

fn validate_inline_audio_within(
    data: &str,
    format: Option<&str>,
    limit: usize,
    what: &str,
) -> Result<(String, Option<String>)> {
    let data = crate::base64_codec::compact_base64(data);
    let format = format
        .map(|f| input_audio_format(f).with_context(|| format!("unsupported audio format {f:?}")))
        .transpose()?;
    if data.len() > crate::base64_codec::max_base64_len(limit) {
        bail!("audio exceeds the local {what} limit of {limit} decoded bytes");
    }
    let bytes = crate::base64_codec::decode_base64(&data).context("invalid base64 audio")?;
    if bytes.is_empty() {
        bail!("audio is empty");
    }
    if bytes.len() > limit {
        bail!("audio exceeds the local {what} limit of {limit} decoded bytes");
    }
    Ok((data.into_owned(), format.map(str::to_string)))
}

#[derive(Debug, Clone)]
pub struct VoiceReference {
    data: String,
    format: Option<String>,
    text: Option<String>,
}

impl VoiceReference {
    pub fn new(data: &str, format: Option<&str>, text: Option<&str>) -> Result<Self> {
        let format = format.map(str::trim).filter(|f| !f.is_empty());
        let (data, format) = validate_inline_audio_within(
            data,
            format,
            MAX_VOICE_REFERENCE_BYTES,
            "voice reference",
        )?;
        let text = text
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_string);
        if let Some(t) = &text
            && t.chars().count() > MAX_VOICE_REFERENCE_TEXT_CHARS
        {
            bail!(
                "voice reference text exceeds the {MAX_VOICE_REFERENCE_TEXT_CHARS}-character \
                 limit ({} characters)",
                t.chars().count()
            );
        }
        Ok(Self { data, format, text })
    }

    fn into_parts(self) -> Vec<SpeechInputReference> {
        let mut parts = vec![SpeechInputReference::InputAudio {
            input_audio: SpeechReferenceAudio {
                data: self.data,
                format: self.format,
            },
        }];
        if let Some(text) = self.text {
            parts.push(SpeechInputReference::Text { text });
        }
        parts
    }
}

pub async fn transcribe(
    client: &OpenRouterClient,
    req: TranscribeRequest,
) -> Result<TranscribeResult> {
    let response_format = req
        .response_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let timestamp_granularities: Vec<String> = req
        .timestamp_granularities
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();

    let body = TranscriptionBody {
        model: req.model,
        input_audio: req.audio,
        language: req.language,
        response_format: response_format.clone(),
        timestamp_granularities,
        temperature: req.temperature,
        provider: req.provider,
    };
    let (raw, generation_id) = client.transcribe(&body).await?;
    let cost = raw
        .get("usage")
        .and_then(|u| u.get("cost"))
        .and_then(serde_json::Value::as_f64);
    let receipt = crate::billing::Receipt {
        cost,
        generation_id: generation_id.clone(),
    };
    let text = raw
        .get("text")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string();
    if text.trim().is_empty() {
        return Err(receipt.attach(anyhow::anyhow!("model returned an empty transcript")));
    }
    let verbose = response_format.as_deref() == Some("verbose_json");
    let mut warnings = Vec::new();
    if verbose
        && ["segments", "words", "duration", "language"]
            .iter()
            .all(|field| raw.get(field).is_none())
    {
        warnings.push(
            "verbose_json was requested but the response carries none of \
             segments/words/duration/language - the provider likely ignored it \
             (support for verbose_json varies by model)"
                .to_string(),
        );
    }
    Ok(TranscribeResult {
        text,
        cost,
        generation_id,
        body: raw,
        verbose,
        warnings,
    })
}

#[derive(Debug, Clone)]
pub struct SpeechGenRequest {
    pub model: String,
    pub input: String,
    pub voice: Option<String>,
    pub response_format: Option<String>,
    pub speed: Option<f64>,
    pub voice_reference: Option<VoiceReference>,
    pub provider: Option<AudioProvider>,
}

pub struct AudioSummary {
    pub path: PathBuf,
    pub mime: String,
    pub voice: Option<String>,
    pub response_format: String,
}

pub struct AudioJobResult {
    pub model: String,
    pub manifest_path: PathBuf,
    pub audio: AudioSummary,
    pub warnings: Vec<String>,
}

pub(crate) fn normalize_response_format(raw: Option<&str>) -> String {
    crate::music_gen::normalize_format(raw).unwrap_or_else(|| "mp3".to_string())
}

pub(crate) fn normalize_voice(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

pub async fn run_job(
    client: &OpenRouterClient,
    req: SpeechGenRequest,
    output: &Path,
) -> Result<AudioJobResult> {
    let response_format = normalize_response_format(req.response_format.as_deref());
    let voice = normalize_voice(req.voice.as_deref());
    let has_voice_reference = req.voice_reference.is_some();
    let input_references = req
        .voice_reference
        .map(VoiceReference::into_parts)
        .unwrap_or_default();

    let body = SpeechBody {
        model: req.model.clone(),
        input: req.input.clone(),
        voice: voice.clone(),
        response_format: Some(response_format.clone()),
        speed: req.speed,
        input_references,
        provider: req.provider.clone(),
    };

    let result = client.speech(&body).await?;
    let (mime, ext) = crate::audio_container::container_for(
        &result.bytes,
        Some(&result.mime),
        Some(&response_format),
    );
    let path = output.with_extension(ext);
    crate::output::write_bytes(&path, &result.bytes)
        .await
        .map_err(|e| {
            let receipt = crate::billing::Receipt {
                cost: None,
                generation_id: result.generation_id.clone(),
            };
            receipt.attach(anyhow::anyhow!("could not write {}: {e}", path.display()))
        })?;

    let mut warnings = Vec::new();
    let manifest = AudioManifest {
        endpoint: "/api/v1/audio/speech",
        model: req.model.clone(),
        input: req.input.clone(),
        input_source: crate::manifest::PROMPT_SOURCE,
        voice: voice.clone(),
        voice_reference: has_voice_reference,
        response_format: response_format.clone(),
        speed: req.speed,
        provider: req.provider.clone(),
        created_at: chrono::Utc::now().to_rfc3339(),
        output: AudioOutputMeta {
            path: path.to_string_lossy().into_owned(),
            mime_type: mime.to_string(),
            generation_id: result.generation_id,
        },
    };
    let mpath = manifest::path(output);
    warnings.extend(manifest::write_or_report(&mpath, &manifest).await);

    Ok(AudioJobResult {
        model: req.model.clone(),
        manifest_path: mpath,
        audio: AudioSummary {
            path,
            mime: mime.to_string(),
            voice,
            response_format,
        },
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    #[tokio::test]
    async fn run_job_types_the_audio_from_its_bytes_then_its_content_type() {
        for (content_type, bytes, requested, mime, ext) in [
            (
                "application/octet-stream",
                &b"ID3\x03\x00"[..],
                None,
                "audio/mpeg",
                "mp3",
            ),
            ("audio/wav", &b"ID3\x03\x00"[..], None, "audio/mpeg", "mp3"),
            ("audio/aac", &b"\x00\x01"[..], None, "audio/aac", "aac"),
            ("audio/x-wav", &b"\x00\x01"[..], None, "audio/wav", "wav"),
            (
                "application/octet-stream",
                &b"\xFF\xFB\x90\x00"[..],
                Some("pcm"),
                "audio/pcm",
                "pcm",
            ),
            (
                "application/octet-stream",
                &b"\x00\x01"[..],
                None,
                "audio/mpeg",
                "mp3",
            ),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/audio/speech"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", content_type)
                        .set_body_bytes(bytes.to_vec()),
                )
                .mount(&server)
                .await;
            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let req = SpeechGenRequest {
                model: "m".to_string(),
                input: "hi".to_string(),
                voice: None,
                response_format: requested.map(str::to_string),
                speed: None,
                voice_reference: None,
                provider: None,
            };
            let dir = tempfile::tempdir().unwrap();
            let result = run_job(&client, req, &dir.path().join("speech"))
                .await
                .unwrap();
            let case = format!("{content_type} {bytes:?} {requested:?}");
            assert_eq!(result.audio.mime, mime, "{case}");
            assert_eq!(result.audio.path.extension().unwrap(), ext, "{case}");
        }
    }

    #[tokio::test]
    async fn run_job_synthesizes_speech_with_mp3_by_default_and_saves_the_audio() {
        for (case, response_format) in [("omitted format", None), ("blank format", Some("   "))] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/audio/speech"))
                .and(body_partial_json(json!({
                    "model": "openai/gpt-4o-mini-tts",
                    "input": "hello world",
                    "voice": "alloy",
                    "response_format": "mp3"
                })))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "audio/mpeg")
                        .insert_header("x-generation-id", "gen-audio-1")
                        .set_body_bytes(b"ID3-FAKE-MP3".to_vec()),
                )
                .mount(&server)
                .await;

            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let req = SpeechGenRequest {
                model: "openai/gpt-4o-mini-tts".to_string(),
                input: "hello world".to_string(),
                voice: Some("alloy".to_string()),
                response_format: response_format.map(str::to_string),
                speed: None,
                voice_reference: None,
                provider: None,
            };
            let dir = tempfile::tempdir().unwrap();
            let result = run_job(&client, req, &dir.path().join("speech.wav"))
                .await
                .unwrap_or_else(|e| panic!("{case}: {e:#}"));

            assert_eq!(result.model, "openai/gpt-4o-mini-tts", "{case}");
            assert_eq!(result.audio.mime, "audio/mpeg", "{case}");
            assert_eq!(result.audio.voice.as_deref(), Some("alloy"), "{case}");
            assert_eq!(result.audio.response_format, "mp3", "{case}");
            assert_eq!(result.audio.path.extension().unwrap(), "mp3", "{case}");
            assert_eq!(
                std::fs::read(&result.audio.path).unwrap(),
                b"ID3-FAKE-MP3",
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn run_job_sends_voice_reference_and_provider_only_when_set() {
        let mut options = std::collections::BTreeMap::new();
        options.insert(
            "openai".to_string(),
            json!({"instructions": "speak cheerfully"}),
        );
        let provider = json!({"options": {"openai": {"instructions": "speak cheerfully"}}});
        for (case, voice, voice_reference, audio_provider, want_references, want_provider) in [
            (
                "voice reference and provider options",
                None,
                Some(VoiceReference::new("QUJD", Some("mpeg"), Some(" sample words ")).unwrap()),
                Some(AudioProvider {
                    options,
                    ..Default::default()
                }),
                Some(json!([
                    {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}},
                    {"type": "text", "text": "sample words"}
                ])),
                Some(provider),
            ),
            (
                "blank voice and nothing else",
                Some("   "),
                None,
                None,
                None,
                None,
            ),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/audio/speech"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "audio/mpeg")
                        .set_body_bytes(b"ID3-FAKE-MP3".to_vec()),
                )
                .mount(&server)
                .await;

            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let req = SpeechGenRequest {
                model: "fish-audio/s1".to_string(),
                input: "hello world".to_string(),
                voice: voice.map(str::to_string),
                response_format: None,
                speed: None,
                voice_reference,
                provider: audio_provider,
            };
            let dir = tempfile::tempdir().unwrap();
            let result = run_job(&client, req, &dir.path().join("speech.mp3"))
                .await
                .unwrap_or_else(|e| panic!("{case}: {e:#}"));
            assert_eq!(result.audio.voice, None, "{case}");

            let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert!(sent.get("voice").is_none(), "{case} sent: {sent}");
            assert_eq!(
                sent.get("input_references"),
                want_references.as_ref(),
                "{case}"
            );
            assert_eq!(sent.get("provider"), want_provider.as_ref(), "{case}");

            let manifest: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&result.manifest_path).unwrap()).unwrap();
            assert!(manifest.get("voice").is_none(), "{case}: {manifest}");
            assert_eq!(
                manifest.get("voice_reference"),
                want_references.as_ref().map(|_| &json!(true)),
                "{case}"
            );
            assert_eq!(manifest.get("provider"), want_provider.as_ref(), "{case}");
        }
    }

    #[test]
    fn voice_reference_enforces_the_documented_caps() {
        let ok = VoiceReference::new(" QUJD\r\nRA== ", None, Some("  ")).unwrap();
        assert_eq!(
            ok.into_parts(),
            vec![SpeechInputReference::InputAudio {
                input_audio: SpeechReferenceAudio {
                    data: "QUJDRA==".into(),
                    format: None,
                },
            }]
        );
        let with_text = VoiceReference::new("QUJD", Some("x-wav"), Some("words")).unwrap();
        assert_eq!(
            with_text.into_parts(),
            vec![
                SpeechInputReference::InputAudio {
                    input_audio: SpeechReferenceAudio {
                        data: "QUJD".into(),
                        format: Some("wav".into()),
                    },
                },
                SpeechInputReference::Text {
                    text: "words".into()
                },
            ]
        );

        let long = "x".repeat(MAX_VOICE_REFERENCE_TEXT_CHARS + 1);
        let err = VoiceReference::new("QUJD", None, Some(&long)).unwrap_err();
        assert!(err.to_string().contains("10000"), "got: {err}");
        assert!(
            VoiceReference::new("QUJD", None, Some(&long[..MAX_VOICE_REFERENCE_TEXT_CHARS]))
                .is_ok()
        );

        let too_large = "A".repeat(MAX_VOICE_REFERENCE_BYTES.div_ceil(3) * 4 + 4);
        let err = VoiceReference::new(&too_large, None, None).unwrap_err();
        assert!(err.to_string().contains("voice reference"), "got: {err}");
        assert!(
            err.to_string()
                .contains(&MAX_VOICE_REFERENCE_BYTES.to_string()),
            "got: {err}"
        );
        assert!(VoiceReference::new("", None, None).is_err());
        assert!(VoiceReference::new("not base64!", None, None).is_err());
        assert!(VoiceReference::new("QUJD", Some("exe"), None).is_err());
    }

    fn transcribe_req(response_format: Option<&str>, granularities: &[&str]) -> TranscribeRequest {
        TranscribeRequest {
            model: "openai/whisper-1".to_string(),
            audio: InputAudio {
                data: "QUJD".to_string(),
                format: "mp3".to_string(),
            },
            language: None,
            response_format: response_format.map(str::to_string),
            timestamp_granularities: granularities.iter().map(|s| s.to_string()).collect(),
            temperature: None,
            provider: None,
        }
    }

    #[tokio::test]
    async fn transcribe_normalizes_its_options_and_flags_an_ignored_verbose_json() {
        let verbose = Some(json!("verbose_json"));
        let warning: &[&str] = &["verbose_json", "ignored", "language"];
        for (
            case,
            response_format,
            granularities,
            reply,
            want_format,
            want_granularities,
            want_verbose,
            want_warning,
        ) in [
            (
                "mixed-case verbose_json with padding",
                Some(" Verbose_JSON "),
                &[][..],
                json!({"text": "hi", "language": "english"}),
                verbose.clone(),
                None,
                true,
                &[][..],
            ),
            (
                "upper-case verbose_json",
                Some("VERBOSE_JSON"),
                &[],
                json!({"text": "hi", "language": "english"}),
                verbose.clone(),
                None,
                true,
                &[],
            ),
            (
                "blank response format is omitted",
                Some("   "),
                &[],
                json!({"text": "hi"}),
                None,
                None,
                false,
                &[],
            ),
            (
                "blank granularities dropped, others case-folded",
                None,
                &["  ", "Word", "", " Segment "],
                json!({"text": "hi"}),
                None,
                Some(json!(["word", "segment"])),
                false,
                &[],
            ),
            (
                "verbose_json ignored by the provider",
                Some("verbose_json"),
                &[],
                json!({"text": "hi", "usage": {"cost": 0.001}}),
                verbose.clone(),
                None,
                true,
                warning,
            ),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/audio/transcriptions"))
                .respond_with(ResponseTemplate::new(200).set_body_json(reply.clone()))
                .mount(&server)
                .await;

            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let result = transcribe(&client, transcribe_req(response_format, granularities))
                .await
                .unwrap_or_else(|e| panic!("{case}: {e:#}"));
            let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert_eq!(sent.get("response_format"), want_format.as_ref(), "{case}");
            assert_eq!(
                sent.get("timestamp_granularities"),
                want_granularities.as_ref(),
                "{case}"
            );
            assert_eq!(result.verbose, want_verbose, "{case}");
            assert_eq!(result.body, reply, "{case}");
            assert_eq!(
                result.warnings.len(),
                usize::from(!want_warning.is_empty()),
                "{case}: {:?}",
                result.warnings
            );
            for fragment in want_warning {
                assert!(
                    result.warnings[0].contains(fragment),
                    "{case}: {:?}",
                    result.warnings
                );
            }
        }
    }
}

#[cfg(test)]
mod audit_regression {
    use super::*;
    #[test]
    fn inline_audio_validates_format_encoding_and_local_size_limit() {
        assert_eq!(
            validate_inline_audio(" QUJD ", "mpeg").unwrap(),
            ("QUJD".into(), "mp3".into())
        );
        assert!(validate_inline_audio("invalid!", "mp3").is_err());
        assert_eq!(
            validate_inline_audio("QUJD\r\nRA==", "wav").unwrap().0,
            "QUJDRA=="
        );
        assert_eq!(validate_inline_audio("QUJDRA", "wav").unwrap().0, "QUJDRA");
        assert!(validate_inline_audio("QUJD", "exe").is_err());
        assert!(validate_inline_audio("", "wav").is_err());
        for (format, expected) in [
            ("aiff", "aiff"),
            ("x-aiff", "aiff"),
            ("pcm16", "pcm16"),
            ("pcm24", "pcm24"),
        ] {
            assert_eq!(validate_inline_audio("QUJD", format).unwrap().1, expected);
        }
        let too_large = "A".repeat(MAX_INPUT_AUDIO_BYTES.div_ceil(3) * 4 + 4);
        assert!(
            validate_inline_audio(&too_large, "wav")
                .unwrap_err()
                .to_string()
                .contains("local input audio limit")
        );
    }
}
