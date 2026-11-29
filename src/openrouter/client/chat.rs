use anyhow::{Context, Result};
use reqwest::Method;

use crate::base64_codec::Base64Assembler;
use crate::openrouter::{
    ChatAudioResult, ChatChunk, ChatCompletion, ChatRequest, ChatWire, MAX_MEDIA_RESPONSE_BYTES,
    OpenRouterClient, error_text, generation_id, truncate_error_body,
};

impl OpenRouterClient {
    pub async fn chat_completion(&self, req: &ChatRequest) -> Result<ChatCompletion> {
        let wire = ChatWire {
            request: req,
            stream: false,
        };
        let rb = self.request(Method::POST, "/chat/completions").json(&wire);
        let (mut completion, header_id): (ChatCompletion, _) =
            self.send_json_receipted(rb, "/chat/completions").await?;
        completion.id = header_id.or(completion.id);
        Ok(completion)
    }

    pub async fn chat_completion_audio(&self, req: &ChatRequest) -> Result<ChatAudioResult> {
        let wire = ChatWire {
            request: req,
            stream: true,
        };
        let rb = self.request(Method::POST, "/chat/completions").json(&wire);
        let response = self.send_checked(rb, "/chat/completions").await?;
        let mut result = ChatAudioResult {
            generation_id: generation_id(&response),
            ..Default::default()
        };
        let mut audio = Base64Assembler::default();
        let streamed = response
            .sse_each(MAX_MEDIA_RESPONSE_BYTES, |payload| {
                let chunk: ChatChunk = serde_json::from_str(payload)
                    .context("failed to decode an OpenRouter /chat/completions stream chunk")?;
                if let Some(error) = chunk.error {
                    anyhow::bail!(
                        "OpenRouter /chat/completions stream reported an error: {}",
                        truncate_error_body(error_text(&error))
                    );
                }
                if result.generation_id.is_none() {
                    result.generation_id = chunk.id;
                }
                for delta in chunk.choices.into_iter().flatten().filter_map(|c| c.delta) {
                    if let Some(content) = delta.content {
                        result.text.push_str(&content);
                    }
                    if let Some(fragment) = delta.audio {
                        if let Some(data) = fragment.data {
                            audio
                                .push(&data)
                                .context("the streamed audio is not valid base64")?;
                        }
                        if let Some(transcript) = fragment.transcript {
                            result.transcript.push_str(&transcript);
                        }
                    }
                }
                if let Some(cost) = chunk.usage.and_then(|u| u.cost) {
                    result.cost = Some(cost);
                }
                Ok(())
            })
            .await
            .context("failed to read OpenRouter /chat/completions stream");
        let receipt = crate::billing::Receipt {
            cost: result.cost,
            generation_id: result.generation_id.clone(),
        };
        result.complete = streamed.map_err(|error| receipt.clone().attach(error))?;
        result.audio = receipt.wrap(|| {
            audio
                .finish()
                .context("the streamed audio is not valid base64")
        })?;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[tokio::test]
    async fn chat_completion_carries_the_generation_id_from_the_header_or_the_body() {
        for (header, body_id, expected) in [
            (Some("gen-header"), Some("gen-body"), Some("gen-header")),
            (None, Some("gen-body"), Some("gen-body")),
            (Some("gen-header"), None, Some("gen-header")),
            (None, None, None),
        ] {
            let server = MockServer::start().await;
            let mut body = serde_json::json!({"choices": [{"message": {"content": "ok"}}]});
            if let Some(id) = body_id {
                body["id"] = serde_json::json!(id);
            }
            let mut template = ResponseTemplate::new(200).set_body_json(body);
            if let Some(h) = header {
                template = template.insert_header("x-generation-id", h);
            }
            Mock::given(method("POST"))
                .and(path("/chat/completions"))
                .and(wiremock::matchers::body_partial_json(
                    serde_json::json!({"stream": false}),
                ))
                .respond_with(template)
                .mount(&server)
                .await;
            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let completion = client
                .chat_completion(&ChatRequest {
                    model: "test/chat".into(),
                    ..Default::default()
                })
                .await
                .unwrap();
            assert_eq!(
                completion.id.as_deref(),
                expected,
                "{header:?} / {body_id:?}"
            );
        }
    }

    fn audio_request(model: &str) -> ChatRequest {
        ChatRequest {
            model: model.to_string(),
            messages: vec![crate::openrouter::Message {
                role: "user".to_string(),
                content: crate::openrouter::Content::Text("lo-fi loop".to_string()),
            }],
            modalities: Some(vec!["text".to_string(), "audio".to_string()]),
            ..Default::default()
        }
    }

    async fn audio_stream(status: u16, header_id: Option<&str>, body: &str) -> MockServer {
        let server = MockServer::start().await;
        let mut template = ResponseTemplate::new(status)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(body);
        if let Some(id) = header_id {
            template = template.insert_header("x-generation-id", id);
        }
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(wiremock::matchers::body_partial_json(serde_json::json!({
                "model": "google/lyria-3-clip-preview",
                "modalities": ["text", "audio"],
                "stream": true
            })))
            .respond_with(template)
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn chat_completion_audio_assembles_the_stream() {
        let aggregated = concat!(
            ": OPENROUTER PROCESSING\n\n",
            "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"<instru\",\"role\":\"assistant\"}}]}\n\n",
            ": OPENROUTER PROCESSING\n\n",
            "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"mental>\",\"audio\":{\"data\":\"SUQz\"}}}]}\n\n",
            "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\",\"audio\":{\"data\":\"AwAA\",\"transcript\":\"la la\"}}}]}\n\n",
            "data: {\"id\":\"gen-1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"id\":\"gen-1\",\"choices\":[],\"usage\":{\"prompt_tokens\":17,\"completion_tokens\":4,\"cost\":0.04}}\n\n",
            "data: [DONE]\n\n",
        );
        let padded = concat!(
            "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"SUQzAwAAAAAvMg==\"}}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"/w==\"}}}]}\n\n",
            "data: [DONE]\n\n",
        );
        let sloppy = concat!(
            "data: {\"id\":\"gen-1\",\"error\":null,\"choices\":[{\"delta\":{\"audio\":{\"data\":\"QUJD\"}}}]}\n\n",
            "data:\n\n",
            "data: {\"choices\":[{\"delta\":null,\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":null,\"usage\":{\"cost\":0.04}}\n\n",
            "data: [DONE] \n\n",
            "data: this is not json\n\n",
        );
        let cases = [
            (
                "text, transcript, cost and header id are aggregated",
                Some("gen-1"),
                aggregated,
                &b"ID3\x03\x00\x00"[..],
                true,
                "<instrumental>",
                "la la",
                Some("gen-1"),
                Some(0.04),
            ),
            (
                "chunk id without the header",
                None,
                "data: {\"id\":\"gen-from-body\",\"choices\":[{\"delta\":{\"audio\":{\"data\":\"QUJD\"}}}]}\n\ndata: [DONE]\n\n",
                &b"ABC"[..],
                true,
                "",
                "",
                Some("gen-from-body"),
                None,
            ),
            (
                "independently padded fragments",
                None,
                padded,
                &b"ID3\x03\x00\x00\x00\x00/2\xff"[..],
                true,
                "",
                "",
                None,
                None,
            ),
            (
                "null fields and sloppy sentinels",
                None,
                sloppy,
                &b"ABC"[..],
                true,
                "",
                "",
                Some("gen-1"),
                Some(0.04),
            ),
            (
                "stream ends before done",
                None,
                "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"QUJD\"}}}]}\n\n",
                &b"ABC"[..],
                false,
                "",
                "",
                None,
                None,
            ),
        ];
        for (case, header_id, body, audio, complete, text, transcript, generation_id, cost) in cases
        {
            let server = audio_stream(200, header_id, body).await;
            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let result = client
                .chat_completion_audio(&audio_request("google/lyria-3-clip-preview"))
                .await
                .unwrap_or_else(|e| panic!("{case}: {e:#}"));
            assert_eq!(result.audio, audio, "{case}");
            assert_eq!(result.complete, complete, "{case}");
            assert_eq!(result.text, text, "{case}");
            assert_eq!(result.transcript, transcript, "{case}");
            assert_eq!(result.generation_id.as_deref(), generation_id, "{case}");
            assert_eq!(result.cost, cost, "{case}");
            let sent: serde_json::Value = server.received_requests().await.unwrap()[0]
                .body_json()
                .unwrap();
            assert!(sent.get("audio").is_none(), "{case}: sent {sent}");
        }
    }

    #[tokio::test]
    async fn chat_completion_audio_stream_failures_keep_the_receipt_but_http_failures_do_not() {
        let long_error = format!(
            "data: {{\"error\":{{\"message\":\"{}\"}}}}\n\n",
            "x".repeat(5000)
        );
        let dangling = concat!(
            "data: {\"id\":\"gen-1\",\"choices\":[{\"delta\":{\"audio\":{\"data\":\"QUJDR\"}}}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"cost\":0.04}}\n\n",
            "data: [DONE]\n\n",
        );
        let billed = Some((Some("gen-billed"), None));
        let cases = [
            (
                "stream error event",
                200,
                Some("gen-billed"),
                "data: {\"error\":{\"message\":\"quota exceeded\",\"code\":402}}\n\n",
                "quota exceeded",
                billed,
            ),
            (
                "long stream error is truncated",
                200,
                Some("gen-billed"),
                long_error.as_str(),
                "... [truncated]",
                billed,
            ),
            (
                "undecodable chunk",
                200,
                Some("gen-billed"),
                "data: {\"id\":\n\n",
                "decode",
                billed,
            ),
            (
                "invalid base64 fragment",
                200,
                Some("gen-billed"),
                "data: {\"choices\":[{\"delta\":{\"audio\":{\"data\":\"!!!!\"}}}]}\n\n",
                "not valid base64",
                billed,
            ),
            (
                "dangling base64 after usage keeps the streamed cost and id",
                200,
                None,
                dangling,
                "not valid base64",
                Some((Some("gen-1"), Some(0.04))),
            ),
            (
                "http failure",
                402,
                Some("gen-billed"),
                "{\"error\":{\"message\":\"insufficient credits\"}}",
                "insufficient credits",
                None,
            ),
        ];
        for (case, status, header_id, body, fragment, receipt) in cases {
            let server = audio_stream(status, header_id, body).await;
            let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
            let error = client
                .chat_completion_audio(&audio_request("google/lyria-3-clip-preview"))
                .await
                .expect_err(case);
            assert!(error.to_string().contains(fragment), "{case}: {error:#}");
            assert!(
                error.to_string().len() < 2000,
                "{case}: not bounded: {error:#}"
            );
            let got = crate::billing::Receipt::from_error(&error);
            assert_eq!(
                got.as_ref().map(|r| (r.generation_id.as_deref(), r.cost)),
                receipt,
                "{case}"
            );
        }
    }
}
