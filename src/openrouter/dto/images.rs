use serde::{Deserialize, Serialize};

use super::{ImageProvider, InputReference, Usage};

#[derive(Debug, Serialize)]
pub struct ImagesRequest<'a> {
    pub model: String,
    pub prompt: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub input_references: &'a [InputReference],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quality: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub background: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_compression: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<ImageProvider>,
}

#[derive(Debug, Deserialize)]
pub struct ImagesResponse {
    #[serde(default)]
    pub data: Vec<ImageData>,
    #[serde(default)]
    pub usage: Option<Usage>,
}

#[derive(Debug, Deserialize)]
pub struct ImageData {
    pub b64_json: String,
    #[serde(default)]
    pub media_type: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::{ImageProvider, ImageUrl};
    use serde_json::json;

    fn request<'a>(model: &str, input_references: &'a [InputReference]) -> ImagesRequest<'a> {
        ImagesRequest {
            model: model.to_string(),
            prompt: "an owl",
            resolution: None,
            aspect_ratio: None,
            seed: None,
            input_references,
            quality: None,
            output_format: None,
            background: None,
            output_compression: None,
            size: None,
            provider: None,
        }
    }

    #[test]
    fn images_request_serializes_only_set_fields() {
        let references = [InputReference::image(ImageUrl {
            url: "data:image/png;base64,AAAA".to_string(),
        })];
        let mut options = std::collections::BTreeMap::new();
        options.insert(
            "black-forest-labs".to_string(),
            json!({"steps": 28, "guidance": 3.5}),
        );
        let cases = [
            (
                "resolution, aspect and references",
                ImagesRequest {
                    resolution: Some("1K".to_string()),
                    aspect_ratio: Some("1:1".to_string()),
                    ..request("openai/gpt-image-2", &references)
                },
                json!({
                    "model": "openai/gpt-image-2",
                    "prompt": "an owl",
                    "resolution": "1K",
                    "aspect_ratio": "1:1",
                    "input_references": [
                        { "type": "image_url", "image_url": { "url": "data:image/png;base64,AAAA" } }
                    ]
                }),
            ),
            (
                "output knobs",
                ImagesRequest {
                    quality: Some("high".to_string()),
                    output_format: Some("webp".to_string()),
                    background: Some("transparent".to_string()),
                    output_compression: Some(80),
                    ..request("openai/gpt-image-2", &[])
                },
                json!({
                    "model": "openai/gpt-image-2",
                    "prompt": "an owl",
                    "quality": "high",
                    "output_format": "webp",
                    "background": "transparent",
                    "output_compression": 80
                }),
            ),
            (
                "size and provider",
                ImagesRequest {
                    size: Some("2048x2048".to_string()),
                    provider: Some(ImageProvider {
                        order: vec!["black-forest-labs".to_string()],
                        options,
                        ..Default::default()
                    }),
                    ..request("black-forest-labs/flux.2-pro", &[])
                },
                json!({
                    "model": "black-forest-labs/flux.2-pro",
                    "prompt": "an owl",
                    "size": "2048x2048",
                    "provider": {
                        "order": ["black-forest-labs"],
                        "options": {"black-forest-labs": {"steps": 28, "guidance": 3.5}}
                    }
                }),
            ),
        ];
        for (case, req, want) in cases {
            assert_eq!(serde_json::to_value(&req).unwrap(), want, "{case}");
        }
    }

    #[test]
    fn images_response_parses_raster_and_vector() {
        let raster: ImagesResponse = serde_json::from_value(json!({
            "created": 1748372400,
            "data": [{ "b64_json": "AAAA" }],
            "usage": { "cost": 0.04 }
        }))
        .unwrap();
        assert_eq!(raster.data[0].b64_json, "AAAA");
        assert_eq!(raster.data[0].media_type, None);
        assert_eq!(raster.usage.and_then(|u| u.cost), Some(0.04));

        let vector: ImagesResponse = serde_json::from_value(json!({
            "data": [{ "b64_json": "BBBB", "media_type": "image/svg+xml" }]
        }))
        .unwrap();
        assert_eq!(vector.data[0].media_type.as_deref(), Some("image/svg+xml"));
    }
}
