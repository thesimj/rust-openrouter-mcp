use base64::Engine;
use rmcp::model::CallToolResult;

use crate::openrouter::OpenRouterClient;

use super::OpenRouterServer;

pub(crate) fn server_for(uri: String) -> OpenRouterServer {
    OpenRouterServer::new(OpenRouterClient::with_base_url(uri, "test-key"))
}

pub(crate) fn tool_result_json(res: &CallToolResult) -> serde_json::Value {
    let v = serde_json::to_value(res).unwrap();
    let text = v["content"][0]["text"].as_str().expect("text content");
    serde_json::from_str(text).unwrap()
}

pub(crate) fn valid_png_b64() -> String {
    let img = image::RgbaImage::from_pixel(2, 2, image::Rgba([10, 120, 200, 255]));
    let mut buf = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgba8(img)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

pub(crate) fn provider_options_fixture() -> (
    std::collections::BTreeMap<String, serde_json::Value>,
    serde_json::Value,
) {
    let mut options = std::collections::BTreeMap::new();
    options.insert("acme".to_string(), serde_json::json!({"k": 1}));
    (options, serde_json::json!({"options": {"acme": {"k": 1}}}))
}
