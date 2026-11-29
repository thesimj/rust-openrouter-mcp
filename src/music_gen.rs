use std::path::{Path, PathBuf};

use anyhow::Result;

use crate::manifest::{self, AudioOutputMeta, MusicManifest};
use crate::openrouter::{
    AudioConfig, ChatRequest, Content, Message, OpenRouterClient, ProviderRouting,
};

#[derive(Debug, Clone)]
pub struct MusicGenRequest {
    pub model: String,
    pub prompt: String,
    pub format: Option<String>,
    pub seed: Option<u64>,
    pub provider: Option<ProviderRouting>,
}

#[derive(Debug)]
pub struct MusicSummary {
    pub path: PathBuf,
    pub mime: String,
    pub text: Option<String>,
    pub transcript: Option<String>,
}

#[derive(Debug)]
pub struct MusicJobResult {
    pub model: String,
    pub manifest_path: PathBuf,
    pub music: MusicSummary,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
    pub warnings: Vec<String>,
}

pub(crate) fn normalize_format(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase)
}

fn non_blank(s: String) -> Option<String> {
    (!s.trim().is_empty()).then_some(s)
}

pub async fn run_job(
    client: &OpenRouterClient,
    req: &MusicGenRequest,
    output: &Path,
) -> Result<MusicJobResult> {
    let format = normalize_format(req.format.as_deref());
    let body = ChatRequest {
        model: req.model.clone(),
        messages: vec![Message {
            role: "user".to_string(),
            content: Content::Text(req.prompt.clone()),
        }],
        modalities: Some(vec!["text".to_string(), "audio".to_string()]),
        seed: req.seed,
        provider: req.provider.clone(),
        audio: format.clone().map(|format| AudioConfig { format }),
        ..Default::default()
    };

    let result = client.chat_completion_audio(&body).await?;
    let receipt = crate::billing::Receipt {
        cost: result.cost,
        generation_id: result.generation_id.clone(),
    };
    if result.audio.is_empty() {
        let said = non_blank(result.text)
            .map(|t| {
                format!(
                    " (the model answered with text only: {:?})",
                    crate::openrouter::truncate_error_body(t)
                )
            })
            .unwrap_or_default();
        return Err(receipt.attach(anyhow::anyhow!(
            "model returned no audio{said}; use a model whose output_modalities include \
             \"audio\" (list_models with output_modalities=\"audio\")"
        )));
    }
    let (mime, ext) = crate::audio_container::container_for(&result.audio, None, format.as_deref());
    let path = output.with_extension(ext);
    crate::output::write_bytes(&path, &result.audio)
        .await
        .map_err(|e| receipt.attach(anyhow::anyhow!("could not write {}: {e}", path.display())))?;

    let mut warnings = Vec::new();
    if !result.complete {
        warnings.push(
            "the stream ended before its [DONE] sentinel; the saved track may be cut short"
                .to_string(),
        );
    }
    let text = non_blank(result.text);
    let transcript = non_blank(result.transcript);
    let manifest = MusicManifest {
        endpoint: "/api/v1/chat/completions",
        model: req.model.clone(),
        prompt: req.prompt.clone(),
        prompt_source: crate::manifest::PROMPT_SOURCE,
        format: format.clone(),
        seed: req.seed,
        provider: req.provider.clone(),
        text: text.clone(),
        transcript: transcript.clone(),
        cost: result.cost,
        created_at: chrono::Utc::now().to_rfc3339(),
        output: AudioOutputMeta {
            path: path.to_string_lossy().into_owned(),
            mime_type: mime.to_string(),
            generation_id: result.generation_id.clone(),
        },
    };
    let mpath = manifest::path(output);
    warnings.extend(manifest::write_or_report(&mpath, &manifest).await);

    Ok(MusicJobResult {
        model: req.model.clone(),
        manifest_path: mpath,
        music: MusicSummary {
            path,
            mime: mime.to_string(),
            text,
            transcript,
        },
        cost: result.cost,
        generation_id: result.generation_id,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    const ID3_B64: &str = "SUQzAwAAAAAvMg==";
    const WAV_B64: &str = "UklGRiQAAABXQVZF";

    fn sse(events: &[serde_json::Value]) -> String {
        let mut body = String::from(": OPENROUTER PROCESSING\n\n");
        for event in events {
            body.push_str(&format!("data: {event}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    fn request(format: Option<&str>) -> MusicGenRequest {
        MusicGenRequest {
            model: "google/lyria-3-clip-preview".to_string(),
            prompt: "upbeat lo-fi loop".to_string(),
            format: format.map(str::to_string),
            seed: Some(7),
            provider: None,
        }
    }

    #[tokio::test]
    async fn run_job_streams_music_saves_the_sniffed_container_and_records_cost() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_partial_json(json!({
                "model": "google/lyria-3-clip-preview",
                "messages": [{"role": "user", "content": "upbeat lo-fi loop"}],
                "modalities": ["text", "audio"],
                "seed": 7,
                "stream": true
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .insert_header("x-generation-id", "gen-music-1")
                    .set_body_string(sse(&[
                        json!({"id":"gen-music-1","choices":[{"delta":{"content":"<instrumental>"}}]}),
                        json!({"id":"gen-music-1","choices":[{"delta":{"content":"","audio":{"data":ID3_B64}}}]}),
                        json!({"id":"gen-music-1","choices":[{"delta":{"content":""},"finish_reason":"stop"}]}),
                        json!({"id":"gen-music-1","choices":[],"usage":{"cost":0.04}}),
                    ])),
            )
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let base = std::env::temp_dir().join("openrouter-mcp-music-test/track.wav");
        let result = run_job(&client, &request(None), &base).await.unwrap();

        assert_eq!(result.model, "google/lyria-3-clip-preview");
        assert_eq!(result.music.mime, "audio/mpeg");
        assert_eq!(result.music.path.extension().unwrap(), "mp3");
        assert_eq!(result.music.text.as_deref(), Some("<instrumental>"));
        assert_eq!(result.music.transcript, None);
        assert_eq!(result.cost, Some(0.04));
        assert_eq!(result.generation_id.as_deref(), Some("gen-music-1"));
        assert!(result.warnings.is_empty());
        assert_eq!(
            std::fs::read(&result.music.path).unwrap(),
            b"ID3\x03\x00\x00\x00\x00/2"
        );
        let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
            .body_json()
            .unwrap();
        assert!(sent.get("audio").is_none(), "sent: {sent}");

        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&result.manifest_path).unwrap()).unwrap();
        assert_eq!(manifest["endpoint"], "/api/v1/chat/completions");
        assert_eq!(manifest["text"], "<instrumental>");
        assert_eq!(manifest["cost"], 0.04);
        assert_eq!(manifest["output"]["mime_type"], "audio/mpeg");
        assert_eq!(manifest["output"]["generation_id"], "gen-music-1");
        assert!(manifest.get("format").is_none(), "{manifest}");
    }

    #[tokio::test]
    async fn run_job_sends_the_normalized_format_and_saves_what_comes_back() {
        let done_with_wav = sse(&[
            json!({"choices":[{"delta":{"audio":{"data":WAV_B64,"transcript":"la"}}}]}),
            json!({"choices":[{"delta":{"audio":{"transcript":" la"}}}]}),
        ]);
        let cut_with_id3 = format!(
            "data: {}\n\n",
            json!({"choices":[{"delta":{"audio":{"data":ID3_B64}}}]})
        );
        for (case, format, stream, sent_audio, mime, ext, transcript, cut) in [
            (
                "requested wav",
                Some(" WAV "),
                done_with_wav.clone(),
                Some(json!({"format": "wav"})),
                "audio/wav",
                "wav",
                Some("la la"),
                false,
            ),
            (
                "blank format is omitted",
                Some("   "),
                done_with_wav,
                None,
                "audio/wav",
                "wav",
                Some("la la"),
                false,
            ),
            (
                "stream cut before done",
                None,
                cut_with_id3,
                None,
                "audio/mpeg",
                "mp3",
                None,
                true,
            ),
        ] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .respond_with(ResponseTemplate::new(200).set_body_string(stream))
                .mount(&server)
                .await;

            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let dir = tempfile::tempdir().unwrap();
            let result = run_job(&client, &request(format), &dir.path().join("track.mp3"))
                .await
                .unwrap();
            let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert_eq!(sent.get("audio"), sent_audio.as_ref(), "{case}");
            assert_eq!(result.music.mime, mime, "{case}");
            assert_eq!(result.music.path.extension().unwrap(), ext, "{case}");
            assert_eq!(result.music.text, None, "{case}");
            assert_eq!(result.music.transcript.as_deref(), transcript, "{case}");
            assert_eq!(result.cost, None, "{case}");
            if cut {
                assert_eq!(result.warnings.len(), 1, "{case}: {:?}", result.warnings);
                assert!(
                    result.warnings[0].contains("[DONE]"),
                    "{case}: {:?}",
                    result.warnings
                );
            } else {
                assert!(result.warnings.is_empty(), "{case}: {:?}", result.warnings);
            }
        }
    }

    #[tokio::test]
    async fn run_job_fails_with_the_receipt_when_no_audio_arrives() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-text-only")
                    .set_body_string(sse(&[
                        json!({"choices":[{"delta":{"content":"I cannot make music."}}]}),
                        json!({"choices":[{"delta":{"content":"x".repeat(5000)}}]}),
                        json!({"choices":[],"usage":{"cost":0.001}}),
                    ])),
            )
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let base = std::env::temp_dir().join("openrouter-mcp-music-none/track.mp3");
        let error = run_job(&client, &request(None), &base)
            .await
            .expect_err("no audio is an error");
        let message = format!("{error:#}");
        assert!(message.contains("no audio"), "got: {message}");
        assert!(message.contains("I cannot make music."), "got: {message}");
        assert!(
            message.contains("[truncated]"),
            "echo not bounded: {message}"
        );
        assert!(message.len() < 2000, "echo not bounded: {}", message.len());
        let receipt = crate::billing::Receipt::from_error(&error).expect("receipt kept");
        assert_eq!(receipt.generation_id.as_deref(), Some("gen-text-only"));
        assert_eq!(receipt.cost, Some(0.001));
        assert!(!base.exists(), "nothing is written without audio");
    }

    #[tokio::test]
    async fn run_job_surfaces_a_provider_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(400)
                    .set_body_string("{\"error\":{\"message\":\"modalities not supported\"}}"),
            )
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let base = std::env::temp_dir().join("openrouter-mcp-music-err/track.mp3");
        let error = run_job(&client, &request(None), &base)
            .await
            .expect_err("provider error should propagate");
        assert!(error.to_string().contains("modalities not supported"));
        assert!(crate::billing::Receipt::from_error(&error).is_none());
    }
}
