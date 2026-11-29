use serde::{Deserialize, Serialize};

use super::provider::ProviderRouting;
use super::speech::InputAudio;

#[derive(Debug, Default, Serialize)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub modalities: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verbosity: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub plugins: Vec<Plugin>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub web_search_options: Option<WebSearchOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<Reasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderRouting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioConfig>,
}

#[derive(Serialize)]
pub(crate) struct ChatWire<'a> {
    #[serde(flatten)]
    pub request: &'a ChatRequest,
    pub stream: bool,
}

#[derive(Debug, Serialize)]
pub struct AudioConfig {
    pub format: String,
}

#[derive(Debug, Default, Serialize)]
pub struct Reasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exclude: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ResponseFormat {
    #[serde(rename = "json_object")]
    JsonObject,
    #[serde(rename = "json_schema")]
    JsonSchema { json_schema: JsonSchemaSpec },
}

#[derive(Debug, Clone, Serialize)]
pub struct JsonSchemaSpec {
    pub name: String,
    pub strict: bool,
    pub schema: serde_json::Value,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "id")]
pub enum Plugin {
    #[serde(rename = "web")]
    Web {
        #[serde(skip_serializing_if = "Option::is_none")]
        engine: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mode: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        max_results: Option<u32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        search_prompt: Option<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        include_domains: Vec<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        exclude_domains: Vec<String>,
    },
    #[serde(rename = "file-parser")]
    FileParser { pdf: PdfOptions },
}

#[derive(Debug, Clone, Serialize)]
pub struct PdfOptions {
    pub engine: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WebSearchOptions {
    pub search_context_size: String,
}

#[derive(Debug, Serialize)]
pub struct Message {
    pub role: String,
    pub content: Content,
}

#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum Content {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type")]
pub enum ContentPart {
    #[serde(rename = "text")]
    Text { text: String },
    #[serde(rename = "image_url")]
    ImageUrl { image_url: ImageUrl },
    #[serde(rename = "file")]
    File { file: FilePart },
    #[serde(rename = "input_audio")]
    InputAudio { input_audio: InputAudio },
    #[serde(rename = "video_url")]
    VideoUrl { video_url: VideoUrl },
}

#[derive(Debug, Clone, Serialize)]
pub struct FilePart {
    pub filename: String,
    pub file_data: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VideoUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub processing: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageUrl {
    pub url: String,
}

#[derive(Debug, Deserialize)]
pub struct ChatCompletion {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub choices: Vec<Choice>,
    #[serde(default)]
    pub usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
pub struct Choice {
    pub message: ResponseMessage,
    #[serde(default)]
    pub finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ResponseMessage {
    #[serde(default, deserialize_with = "content_text")]
    pub content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
    #[serde(default, deserialize_with = "super::null_as_default")]
    pub annotations: Vec<serde_json::Value>,
}

fn content_text<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Content {
        Text(String),
        Parts(Vec<serde_json::Value>),
    }
    Ok(match Option::<Content>::deserialize(deserializer)? {
        None => None,
        Some(Content::Text(text)) => Some(text),
        Some(Content::Parts(parts)) => {
            let text: String = parts
                .iter()
                .filter(|part| part.get("type").and_then(|t| t.as_str()) == Some("text"))
                .filter_map(|part| part.get("text").and_then(|t| t.as_str()))
                .collect();
            (!text.is_empty()).then_some(text)
        }
    })
}

#[derive(Debug, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub cost: Option<f64>,
    #[serde(default)]
    pub prompt_tokens: Option<u64>,
    #[serde(default)]
    pub completion_tokens: Option<u64>,
}

/// `Option` fields: providers may send an explicit `null`, which `#[serde(default)]` alone rejects.
#[derive(Debug, Deserialize)]
pub struct ChatChunk {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub error: Option<serde_json::Value>,
    #[serde(default)]
    pub choices: Option<Vec<ChunkChoice>>,
    #[serde(default)]
    pub usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
pub struct ChunkChoice {
    #[serde(default)]
    pub delta: Option<Delta>,
}

#[derive(Debug, Deserialize)]
pub struct Delta {
    #[serde(default)]
    pub content: Option<String>,
    #[serde(default)]
    pub audio: Option<DeltaAudio>,
}

#[derive(Debug, Deserialize)]
pub struct DeltaAudio {
    #[serde(default)]
    pub data: Option<String>,
    #[serde(default)]
    pub transcript: Option<String>,
}

#[derive(Debug, Default)]
pub struct ChatAudioResult {
    pub audio: Vec<u8>,
    pub text: String,
    pub transcript: String,
    pub generation_id: Option<String>,
    pub cost: Option<f64>,
    /// `false`: the body closed before `[DONE]`, so `audio` may be cut short.
    pub complete: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn bare_request() -> ChatRequest {
        ChatRequest {
            model: "m".into(),
            messages: vec![Message {
                role: "user".into(),
                content: Content::Text("hi".into()),
            }],
            ..Default::default()
        }
    }

    #[test]
    fn request_pieces_serialize_to_their_wire_shape() {
        fn wire(value: impl serde::Serialize) -> serde_json::Value {
            serde_json::to_value(value).unwrap()
        }
        let web = |engine: Option<&str>, max_results: Option<u32>, include_domains: &[&str]| {
            Plugin::Web {
                engine: engine.map(str::to_string),
                mode: None,
                max_results,
                search_prompt: None,
                include_domains: include_domains.iter().map(|d| d.to_string()).collect(),
                exclude_domains: vec![],
            }
        };
        let schema = json!({"type": "object", "properties": {"a": {"type": "string"}}});
        let cases = [
            (
                "bare request omits every unset control",
                wire(ChatWire {
                    request: &bare_request(),
                    stream: false,
                }),
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": false
                }),
            ),
            (
                "sampling, provider and stop",
                wire(ChatRequest {
                    provider: Some(ProviderRouting {
                        order: vec!["anthropic".into()],
                        ..Default::default()
                    }),
                    top_p: Some(0.9),
                    top_k: Some(40),
                    stop: vec!["END".into()],
                    frequency_penalty: Some(0.5),
                    presence_penalty: Some(-0.5),
                    verbosity: Some("low".into()),
                    ..bare_request()
                }),
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "provider": {"order": ["anthropic"]},
                    "top_p": 0.9,
                    "top_k": 40,
                    "stop": ["END"],
                    "frequency_penalty": 0.5,
                    "presence_penalty": -0.5,
                    "verbosity": "low"
                }),
            ),
            (
                "web plugin and search options on a request",
                wire(ChatRequest {
                    plugins: vec![web(Some("exa"), None, &[])],
                    web_search_options: Some(WebSearchOptions {
                        search_context_size: "high".into(),
                    }),
                    ..bare_request()
                }),
                json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "hi"}],
                    "plugins": [{"id": "web", "engine": "exa"}],
                    "web_search_options": {"search_context_size": "high"}
                }),
            ),
            (
                "json_object response format",
                wire(ResponseFormat::JsonObject),
                json!({"type": "json_object"}),
            ),
            (
                "json_schema response format",
                wire(ResponseFormat::JsonSchema {
                    json_schema: JsonSchemaSpec {
                        name: "response".into(),
                        strict: true,
                        schema: schema.clone(),
                    },
                }),
                json!({
                    "type": "json_schema",
                    "json_schema": {"name": "response", "strict": true, "schema": schema}
                }),
            ),
            (
                "web plugin with options",
                wire(web(None, Some(3), &["example.com"])),
                json!({"id": "web", "max_results": 3, "include_domains": ["example.com"]}),
            ),
            (
                "bare web plugin",
                wire(web(None, None, &[])),
                json!({"id": "web"}),
            ),
            (
                "file-parser plugin",
                wire(Plugin::FileParser {
                    pdf: PdfOptions {
                        engine: "mistral-ocr".into(),
                    },
                }),
                json!({"id": "file-parser", "pdf": {"engine": "mistral-ocr"}}),
            ),
            (
                "reasoning effort",
                wire(Reasoning {
                    effort: Some("high".into()),
                    ..Default::default()
                }),
                json!({"effort": "high"}),
            ),
            (
                "reasoning budget",
                wire(Reasoning {
                    effort: None,
                    max_tokens: Some(2000),
                    exclude: Some(true),
                }),
                json!({"max_tokens": 2000, "exclude": true}),
            ),
            (
                "file part",
                wire(ContentPart::File {
                    file: FilePart {
                        filename: "doc.pdf".into(),
                        file_data: "data:application/pdf;base64,JVBERi0=".into(),
                    },
                }),
                json!({"type": "file", "file": {"filename": "doc.pdf",
                       "file_data": "data:application/pdf;base64,JVBERi0="}}),
            ),
            (
                "audio part",
                wire(ContentPart::InputAudio {
                    input_audio: InputAudio {
                        data: "QUJD".into(),
                        format: "mp3".into(),
                    },
                }),
                json!({"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}}),
            ),
            (
                "video part",
                wire(ContentPart::VideoUrl {
                    video_url: VideoUrl {
                        url: "https://example.com/v.mp4".into(),
                        processing: None,
                    },
                }),
                json!({"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}),
            ),
            (
                "video part with processing",
                wire(ContentPart::VideoUrl {
                    video_url: VideoUrl {
                        url: "data:video/mp4;base64,AAAA".into(),
                        processing: Some("agentic".into()),
                    },
                }),
                json!({"type": "video_url", "video_url": {
                    "url": "data:video/mp4;base64,AAAA", "processing": "agentic"}}),
            ),
        ];
        for (case, got, want) in cases {
            assert_eq!(got, want, "{case}");
        }
    }

    #[test]
    fn chat_completion_parses_reasoning_annotations_finish_reason_and_tokens() {
        let full: ChatCompletion = serde_json::from_value(json!({
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "content": "answer",
                    "reasoning": "thinking...",
                    "annotations": [{
                        "type": "url_citation",
                        "url_citation": {"url": "https://x.test", "title": "X", "content": "c",
                                         "start_index": 0, "end_index": 3}
                    }]
                }
            }],
            "usage": {"cost": 0.01, "prompt_tokens": 12, "completion_tokens": 34}
        }))
        .unwrap();
        let choice = &full.choices[0];
        assert_eq!(choice.finish_reason.as_deref(), Some("length"));
        assert_eq!(choice.message.reasoning.as_deref(), Some("thinking..."));
        assert_eq!(choice.message.annotations.len(), 1);
        assert_eq!(choice.message.annotations[0]["type"], "url_citation");
        let usage = full.usage.unwrap();
        assert_eq!(usage.prompt_tokens, Some(12));
        assert_eq!(usage.completion_tokens, Some(34));

        let minimal: ChatCompletion =
            serde_json::from_value(json!({"choices": [{"message": {"content": "x"}}]})).unwrap();
        assert!(minimal.choices[0].finish_reason.is_none());
        assert!(minimal.choices[0].message.reasoning.is_none());
        assert!(minimal.choices[0].message.annotations.is_empty());

        let nulled: ChatCompletion = serde_json::from_value(json!({
            "choices": [{"message": {"content": "x", "reasoning": null, "annotations": null}}]
        }))
        .unwrap();
        assert!(nulled.choices[0].message.reasoning.is_none());
        assert!(nulled.choices[0].message.annotations.is_empty());
    }

    #[test]
    fn response_content_accepts_a_string_parts_or_null() {
        let content = |content: serde_json::Value| {
            let reply: ChatCompletion =
                serde_json::from_value(json!({"choices": [{"message": {"content": content}}]}))
                    .unwrap();
            reply.choices.into_iter().next().unwrap().message.content
        };
        assert_eq!(content(json!("plain")).as_deref(), Some("plain"));
        assert_eq!(
            content(json!([
                {"type": "text", "text": "Hello, "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                {"type": "text", "text": "world"}
            ]))
            .as_deref(),
            Some("Hello, world")
        );
        assert_eq!(
            content(json!([{"type": "image_url", "image_url": {"url": "u"}}])),
            None
        );
        assert_eq!(content(json!(null)), None);
    }
}
