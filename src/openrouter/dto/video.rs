use serde::{Deserialize, Serialize};

use super::ImageUrl;
use super::provider::VideoProvider;

#[derive(Debug, Serialize)]
pub struct VideoSubmitBody {
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frame_images: Vec<FrameImage>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub input_references: Vec<InputReference>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generate_audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub creativity: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upscale_factor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<VideoProvider>,
}

#[derive(Debug, Serialize)]
pub struct MediaUrl {
    pub url: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename = "image_url")]
pub struct FrameImage {
    pub image_url: ImageUrl,
    pub frame_type: FrameType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameType {
    FirstFrame,
    LastFrame,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type")]
pub enum InputReference {
    #[serde(rename = "image_url")]
    Image { image_url: ImageUrl },
    #[serde(rename = "audio_url")]
    Audio { audio_url: MediaUrl },
    #[serde(rename = "video_url")]
    Video { video_url: MediaUrl },
}

impl InputReference {
    pub fn image(image_url: ImageUrl) -> Self {
        Self::Image { image_url }
    }

    pub fn audio(url: String) -> Self {
        Self::Audio {
            audio_url: MediaUrl { url },
        }
    }

    pub fn video(url: String) -> Self {
        Self::Video {
            video_url: MediaUrl { url },
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct VideoSubmitResponse {
    pub id: String,
}

#[derive(Debug, Deserialize)]
pub struct VideoPollResponse {
    #[serde(default)]
    pub generation_id: Option<String>,
    pub status: VideoStatus,
    /// Documented as a string, but may arrive as `{code, message}`.
    #[serde(default, deserialize_with = "lenient_error")]
    pub error: Option<String>,
    #[serde(default)]
    pub unsigned_urls: Vec<String>,
    #[serde(default)]
    pub usage: Option<VideoUsage>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoStatus {
    Pending,
    InProgress,
    #[serde(alias = "succeeded")]
    Completed,
    #[serde(alias = "error")]
    Failed,
    #[serde(alias = "canceled")]
    Cancelled,
    Expired,
    #[serde(other)]
    Unknown,
}

impl std::fmt::Display for VideoStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Pending => "pending",
            Self::InProgress => "in_progress",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
            Self::Expired => "expired",
            Self::Unknown => "unknown",
        })
    }
}

fn lenient_error<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(value.as_ref().map(super::error_text))
}

#[derive(Debug, Deserialize)]
pub struct VideoUsage {
    #[serde(default)]
    pub cost: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;

    #[test]
    fn media_parts_serialize_to_documented_shapes() {
        let cases = [
            (
                "first frame",
                serde_json::to_value(FrameImage {
                    image_url: ImageUrl {
                        url: "data:image/png;base64,AAAA".to_string(),
                    },
                    frame_type: FrameType::FirstFrame,
                }),
                json!({
                    "type": "image_url",
                    "image_url": { "url": "data:image/png;base64,AAAA" },
                    "frame_type": "first_frame"
                }),
            ),
            (
                "image reference",
                serde_json::to_value(InputReference::image(ImageUrl {
                    url: "https://example.com/ref.png".to_string(),
                })),
                json!({
                    "type": "image_url",
                    "image_url": { "url": "https://example.com/ref.png" }
                }),
            ),
            (
                "audio reference",
                serde_json::to_value(InputReference::audio(
                    "https://example.com/beat.mp3".to_string(),
                )),
                json!({
                    "type": "audio_url",
                    "audio_url": { "url": "https://example.com/beat.mp3" }
                }),
            ),
            (
                "video reference",
                serde_json::to_value(InputReference::video(
                    "data:video/mp4;base64,AAAA".to_string(),
                )),
                json!({
                    "type": "video_url",
                    "video_url": { "url": "data:video/mp4;base64,AAAA" }
                }),
            ),
        ];
        for (case, got, want) in cases {
            assert_eq!(got.unwrap(), want, "{case}");
        }
    }

    fn minimal_body() -> VideoSubmitBody {
        VideoSubmitBody {
            model: "m".to_string(),
            prompt: None,
            duration: None,
            resolution: None,
            aspect_ratio: None,
            size: None,
            frame_images: vec![],
            input_references: vec![],
            generate_audio: None,
            seed: None,
            creativity: None,
            upscale_factor: None,
            provider: None,
        }
    }

    #[test]
    fn submit_body_omits_optional_fields_and_sends_them_verbatim_when_set() {
        let none = serde_json::to_value(minimal_body()).unwrap();
        for key in ["prompt", "creativity", "upscale_factor", "provider"] {
            assert!(none.get(key).is_none(), "{key} sent: {none}");
        }

        let mut options = BTreeMap::new();
        options.insert(
            "google-vertex".to_string(),
            json!({"negativePrompt": "blurry"}),
        );
        let some = serde_json::to_value(VideoSubmitBody {
            prompt: Some("a kite".to_string()),
            creativity: Some(3),
            upscale_factor: Some(2.0),
            provider: Some(VideoProvider {
                options,
                ..Default::default()
            }),
            ..minimal_body()
        })
        .unwrap();
        assert_eq!(some["prompt"], "a kite");
        assert_eq!(some["creativity"], 3);
        assert_eq!(some["upscale_factor"], 2.0);
        assert_eq!(
            some["provider"],
            json!({"options": {"google-vertex": {"negativePrompt": "blurry"}}})
        );
    }
}

#[cfg(test)]
mod audit_regression {
    use super::*;
    #[test]
    fn poll_response_reads_error_shapes_and_status_aliases() {
        let parse = |error: serde_json::Value| -> VideoPollResponse {
            serde_json::from_value(serde_json::json!({"status": "failed", "error": error})).unwrap()
        };
        for (case, error, want) in [
            ("string", serde_json::json!("policy"), Some("policy")),
            (
                "object with message",
                serde_json::json!({"code": 500, "message": "provider down"}),
                Some("provider down"),
            ),
            (
                "object without message",
                serde_json::json!({"code": 500}),
                Some(r#"{"code":500}"#),
            ),
            ("null", serde_json::Value::Null, None),
        ] {
            assert_eq!(parse(error).error.as_deref(), want, "{case}");
        }

        let status = |raw: &str| -> VideoStatus {
            serde_json::from_value::<VideoPollResponse>(serde_json::json!({"status": raw}))
                .unwrap()
                .status
        };
        for (raw, want) in [
            ("in_progress", VideoStatus::InProgress),
            ("expired", VideoStatus::Expired),
            ("succeeded", VideoStatus::Completed),
            ("canceled", VideoStatus::Cancelled),
            ("error", VideoStatus::Failed),
            ("processing", VideoStatus::Unknown),
        ] {
            assert_eq!(status(raw), want, "{raw}");
        }
    }
}
