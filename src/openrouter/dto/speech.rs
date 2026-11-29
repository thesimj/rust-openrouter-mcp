use serde::Serialize;

use super::provider::AudioProvider;

#[derive(Debug, Serialize)]
pub struct SpeechBody {
    pub model: String,
    pub input: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub input_references: Vec<SpeechInputReference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<AudioProvider>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SpeechInputReference {
    InputAudio { input_audio: SpeechReferenceAudio },
    Text { text: String },
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SpeechReferenceAudio {
    pub data: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

pub struct SpeechResult {
    pub mime: String,
    pub bytes: Vec<u8>,
    pub generation_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct TranscriptionBody {
    pub model: String,
    pub input_audio: InputAudio,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub response_format: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub timestamp_granularities: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<AudioProvider>,
}

/// `data` is raw base64: upstream rejects a `data:` URL prefix.
#[derive(Debug, Clone, Serialize)]
pub struct InputAudio {
    pub data: String,
    pub format: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body(provider: Option<AudioProvider>) -> TranscriptionBody {
        TranscriptionBody {
            model: "openai/whisper-1".into(),
            input_audio: InputAudio {
                data: "QUJD".into(),
                format: "mp3".into(),
            },
            language: None,
            response_format: None,
            timestamp_granularities: vec![],
            temperature: None,
            provider,
        }
    }

    fn speech_body(
        voice: Option<&str>,
        input_references: Vec<SpeechInputReference>,
        provider: Option<AudioProvider>,
    ) -> SpeechBody {
        SpeechBody {
            model: "openai/gpt-4o-mini-tts".into(),
            input: "hello".into(),
            voice: voice.map(str::to_string),
            response_format: Some("mp3".into()),
            speed: None,
            input_references,
            provider,
        }
    }

    #[test]
    fn request_bodies_omit_unset_optionals_and_shape_nested_fields() {
        let bare = serde_json::to_value(speech_body(None, vec![], None)).unwrap();
        assert!(bare.get("voice").is_none(), "sent: {bare}");
        assert!(bare.get("input_references").is_none(), "sent: {bare}");
        assert!(bare.get("provider").is_none(), "sent: {bare}");

        let mut options = std::collections::BTreeMap::new();
        options.insert("openai".to_string(), json!({"instructions": "cheerful"}));
        let full = serde_json::to_value(speech_body(
            Some("alloy"),
            vec![
                SpeechInputReference::InputAudio {
                    input_audio: SpeechReferenceAudio {
                        data: "QUJD".into(),
                        format: Some("mp3".into()),
                    },
                },
                SpeechInputReference::Text {
                    text: "the words spoken in the sample".into(),
                },
            ],
            Some(AudioProvider {
                options,
                ..Default::default()
            }),
        ))
        .unwrap();
        assert_eq!(full["voice"], "alloy");
        assert_eq!(
            full["input_references"],
            json!([
                {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "mp3"}},
                {"type": "text", "text": "the words spoken in the sample"}
            ])
        );
        assert_eq!(
            full["provider"],
            json!({"options": {"openai": {"instructions": "cheerful"}}})
        );

        let no_format = serde_json::to_value(SpeechInputReference::InputAudio {
            input_audio: SpeechReferenceAudio {
                data: "QUJD".into(),
                format: None,
            },
        })
        .unwrap();
        assert_eq!(
            no_format,
            json!({"type": "input_audio", "input_audio": {"data": "QUJD"}})
        );

        let none = serde_json::to_value(body(None)).unwrap();
        assert!(none.get("provider").is_none(), "sent: {none}");

        let mut options = std::collections::BTreeMap::new();
        options.insert("deepgram".to_string(), json!({"diarize": true}));
        let some = serde_json::to_value(body(Some(AudioProvider {
            options,
            ..Default::default()
        })))
        .unwrap();
        assert_eq!(
            some["provider"],
            json!({"options": {"deepgram": {"diarize": true}}})
        );
    }
}
