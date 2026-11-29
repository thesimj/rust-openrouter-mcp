use base64::Engine;
use serde_json::json;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::*;

pub(super) fn generate_request(model: &str) -> GenerateRequest {
    GenerateRequest {
        model: model.to_string(),
        prompt: "p".to_string(),
        aspect_ratio: None,
        image_size: None,
        seed: None,
        images: vec![],
        max_image_dimension: 800,
        quality: None,
        output_format: None,
        background: None,
        output_compression: None,
        size: None,
        provider: None,
    }
}

const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

async fn generate_image(
    client: &OpenRouterClient,
    req: &GenerateRequest,
) -> Result<GeneratedImage> {
    let prepared = prepare_inputs(&req.images, req.max_image_dimension)?;
    let content = build_gen_content(&req.prompt, &req.images, &prepared);
    generate_core(client, req, req.seed, &content).await
}

fn temp_png(name: &str) -> PathBuf {
    temp_png_sized(name, 2, 2)
}

fn temp_png_sized(name: &str, width: u32, height: u32) -> PathBuf {
    let img = image::DynamicImage::ImageRgb8(image::RgbImage::new(width, height));
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, image::ImageFormat::Png).unwrap();
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, buf.into_inner()).unwrap();
    path
}

fn encoded(img: image::DynamicImage, format: image::ImageFormat) -> String {
    let mut buf = std::io::Cursor::new(Vec::new());
    img.write_to(&mut buf, format).unwrap();
    base64::engine::general_purpose::STANDARD.encode(buf.into_inner())
}

#[test]
fn prepare_inputs_rasterizes_svg_to_png_data_url() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="400" height="200" viewBox="0 0 400 200"><rect width="400" height="200"/></svg>"#;
    let path = std::env::temp_dir().join("openrouter-mcp-test-input.svg");
    std::fs::write(&path, svg).unwrap();

    let images = vec![InputImage::from_path(path, None)];
    let prepared = prepare_inputs(&images, 800).unwrap();
    let p = &prepared[0];

    assert!(p.data_url.starts_with("data:image/png;base64,"));
    assert_eq!((p.original_width, p.original_height), (400, 200));
    assert_eq!((p.normalized_width, p.normalized_height), (800, 400));
    assert_eq!(p.source_mime, Some("image/svg+xml"));
    assert!(p.warnings.is_empty());
}

#[test]
fn assemble_prompt_prepends_label_block_only_when_labeled() {
    let unlabeled = vec![InputImage::from_path("content.png", None)];
    assert_eq!(assemble_prompt("edit this", &[]), "edit this");
    assert_eq!(assemble_prompt("edit this", &unlabeled), "edit this");

    let labeled = vec![
        InputImage::from_path("bg.png", Some("background".to_string())),
        InputImage::from_path("fg.png", Some("product".to_string())),
    ];
    let text = assemble_prompt("compose them", &labeled);
    for part in [
        "Reference images:",
        "1. background:",
        "2. product:",
        "compose them",
    ] {
        assert!(text.contains(part), "{part}: {text}");
    }
}

#[test]
fn max_dimension_defaults_and_clamps_to_ceiling() {
    for (cap, want) in [
        (None, 1536),
        (Some(640), 640),
        (Some(2048), 2048),
        (Some(4096), 4096),
        (Some(8192), 4096),
        (Some(u32::MAX), 4096),
        (Some(0), 1),
    ] {
        assert_eq!(max_dimension_or_default(cap), want, "{cap:?}");
    }
}

#[tokio::test]
async fn generate_image_sends_request_fields_and_decodes_response() {
    let mut options = std::collections::BTreeMap::new();
    options.insert(
        "black-forest-labs".to_string(),
        json!({"steps": 28, "guidance": 3.5}),
    );
    let cases = [
        (
            "seed, tier and aspect",
            GenerateRequest {
                prompt: "an owl".to_string(),
                aspect_ratio: Some("1:1".to_string()),
                image_size: Some("1K".to_string()),
                seed: Some(1200),
                ..generate_request("google/gemini-3.1-flash-image-preview")
            },
            json!({
                "model": "google/gemini-3.1-flash-image-preview",
                "prompt": "an owl",
                "seed": 1200,
                "resolution": "1K",
                "aspect_ratio": "1:1"
            }),
            &[][..],
        ),
        (
            "half-k tier maps to 512",
            GenerateRequest {
                image_size: Some("0.5K".to_string()),
                ..generate_request("m")
            },
            json!({ "resolution": "512" }),
            &[][..],
        ),
        (
            "output knobs",
            GenerateRequest {
                quality: Some("high".to_string()),
                output_format: Some("webp".to_string()),
                background: Some("transparent".to_string()),
                output_compression: Some(80),
                ..generate_request("openai/gpt-image-2")
            },
            json!({
                "quality": "high",
                "output_format": "webp",
                "background": "transparent",
                "output_compression": 80
            }),
            &[][..],
        ),
        (
            "pixel size and provider options",
            GenerateRequest {
                size: Some("2048x2048".to_string()),
                provider: Some(crate::openrouter::ImageProvider {
                    order: vec!["black-forest-labs".to_string()],
                    options,
                    ..Default::default()
                }),
                ..generate_request("black-forest-labs/flux.2-pro")
            },
            json!({
                "size": "2048x2048",
                "provider": {
                    "order": ["black-forest-labs"],
                    "options": {"black-forest-labs": {"steps": 28, "guidance": 3.5}}
                }
            }),
            &["/provider/only", "/provider/sort", "/resolution"][..],
        ),
    ];
    for (case, req, want_body, absent) in cases {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/images"))
            .and(body_partial_json(want_body))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-abc")
                    .set_body_json(json!({
                        "created": 1748372400,
                        "data": [{ "b64_json": PNG_1X1_B64 }],
                        "usage": { "cost": 0.0684 }
                    })),
            )
            .mount(&server)
            .await;

        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let img = generate_image(&client, &req)
            .await
            .unwrap_or_else(|e| panic!("{case}: {e:#}"));
        assert_eq!(img.dimensions, Some((1, 1)), "{case}");
        assert_eq!(img.mime, "image/png", "{case}");
        assert_eq!(img.cost, Some(0.0684), "{case}");
        assert_eq!(img.generation_id.as_deref(), Some("gen-abc"), "{case}");
        let body: serde_json::Value =
            serde_json::from_slice(&server.received_requests().await.unwrap()[0].body).unwrap();
        for pointer in absent {
            assert!(
                body.pointer(pointer).is_none(),
                "{case}: {pointer} in {body}"
            );
        }
    }
}

#[tokio::test]
async fn generate_image_surfaces_provider_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/images"))
        .respond_with(
            ResponseTemplate::new(500).set_body_string("{\"error\":\"Internal Server Error\"}"),
        )
        .mount(&server)
        .await;

    let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
    let req = GenerateRequest {
        image_size: Some("1K".to_string()),
        ..generate_request("openai/gpt-image-2")
    };
    let err = generate_image(&client, &req).await.unwrap_err();
    assert!(err.to_string().contains("Internal Server Error"));
}

#[test]
fn decode_generated_resolves_mime_dimensions_and_warnings() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60" viewBox="0 0 120 60"><rect width="120" height="60"/></svg>"#;
    let jpeg = encoded(
        image::DynamicImage::ImageRgb8(image::RgbImage::new(2, 2)),
        image::ImageFormat::Jpeg,
    );
    let png = encoded(
        image::DynamicImage::ImageRgb8(image::RgbImage::new(2, 2)),
        image::ImageFormat::Png,
    );
    let b64 = |s: &str| base64::engine::general_purpose::STANDARD.encode(s);
    let cases = [
        (
            "declared vector",
            b64(svg),
            "image/svg+xml",
            "image/svg+xml",
            Some((120, 60)),
            None,
        ),
        (
            "image/jpg alias of jpeg",
            jpeg,
            "image/jpg",
            "image/jpeg",
            Some((2, 2)),
            None,
        ),
        (
            "raster bytes declared svg",
            png,
            "image/svg+xml",
            "image/png",
            Some((2, 2)),
            Some("image/svg+xml"),
        ),
        (
            "unreadable svg size",
            b64("<svg"),
            "image/svg+xml",
            "image/svg+xml",
            None,
            Some("SVG"),
        ),
    ];
    for (case, data, declared, want_mime, want_dims, want_warning) in cases {
        let resp: crate::openrouter::ImagesResponse = serde_json::from_value(json!({
            "data": [{ "b64_json": data, "media_type": declared }]
        }))
        .unwrap();
        let img = decode_generated(resp, None, None).unwrap();
        assert_eq!(img.mime, want_mime, "{case}");
        assert_eq!(img.dimensions, want_dims, "{case}");
        match want_warning {
            None => assert!(img.warnings.is_empty(), "{case}: {:?}", img.warnings),
            Some(word) => assert!(
                img.warnings.iter().any(|w| w.contains(word)),
                "{case}: {:?}",
                img.warnings
            ),
        }
    }
}

#[test]
fn canonical_mime_normalizes_case_and_aliases() {
    for (raw, want) in [
        ("image/jpg", "image/jpeg"),
        (" image/JPG ", "image/jpeg"),
        ("IMAGE/JPEG", "image/jpeg"),
        ("image/svg", "image/svg+xml"),
        ("image/png", "image/png"),
    ] {
        assert_eq!(super::canonical_mime(raw), want, "{raw:?}");
    }
}

#[tokio::test]
async fn describe_image_forwards_options_and_returns_text() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({
            "messages": [
                { "role": "system", "content": "be brief" },
                { "role": "user", "content": [{ "type": "text", "text": "What is this?" }] }
            ],
            "temperature": 0.2,
            "max_tokens": 50,
            "provider": { "only": ["google-vertex"] },
            "reasoning": { "effort": "high" }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "content": "A small green lizard." } }],
            "usage": { "cost": 0.002 }
        })))
        .mount(&server)
        .await;

    let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
    let req = DescribeRequest {
        model: "google/gemini-2.5-flash".to_string(),
        prompt: "What is this?".to_string(),
        images: vec![InputImage::from_path(
            temp_png("openrouter-mcp-test-describe.png"),
            None,
        )],
        max_image_dimension: 800,
        reasoning_effort: Some("high".to_string()),
        system: Some("be brief".to_string()),
        temperature: Some(0.2),
        max_tokens: Some(50),
        provider: Some(crate::openrouter::ProviderRouting {
            only: vec!["google-vertex".to_string()],
            ..Default::default()
        }),
    };
    let result = describe_image(&client, &req).await.unwrap();
    assert_eq!(result.text, "A small green lizard.");
    assert_eq!(result.cost, Some(0.002));
}

fn sent_image(body: &serde_json::Value) -> (String, (u32, u32)) {
    let url = body["messages"][0]["content"]
        .as_array()
        .expect("multimodal content is an array")
        .iter()
        .find_map(|part| part["image_url"]["url"].as_str())
        .expect("an image part is present");
    let (mime, bytes) = crate::base64_codec::parse_data_url(url).unwrap();
    (mime, crate::image_io::decode_dimensions(&bytes).unwrap())
}

async fn captured_describe_body(source: (u32, u32), max_image_dimension: u32) -> serde_json::Value {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{ "message": { "content": "ok" } }]
        })))
        .mount(&server)
        .await;

    let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
    let req = DescribeRequest {
        model: "openai/gpt-5.6-terra".to_string(),
        prompt: "What is this?".to_string(),
        images: vec![InputImage::from_path(
            temp_png_sized(
                &format!("openrouter-mcp-test-{}x{}.png", source.0, source.1),
                source.0,
                source.1,
            ),
            None,
        )],
        max_image_dimension,
        ..Default::default()
    };
    describe_image(&client, &req).await.unwrap();
    server.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap()
}

#[tokio::test]
async fn describe_image_downscales_to_cap_and_sends_jpeg_unless_alpha() {
    const SRC: (u32, u32) = (2000, 1000);
    for (case, cap, want) in [
        ("default cap", max_dimension_or_default(None), (1536, 768)),
        ("explicit cap", 1024, (1024, 512)),
        ("cap above source", 4096, SRC),
    ] {
        let body = captured_describe_body(SRC, cap).await;
        assert_eq!(
            sent_image(&body),
            ("image/jpeg".to_string(), want),
            "{case}"
        );
        assert!(body.get("reasoning").is_none(), "{case}: {body}");
    }

    let opaque = image::DynamicImage::ImageRgb8(image::RgbImage::new(64, 64));
    let transparent = image::DynamicImage::ImageRgba8(image::RgbaImage::new(64, 64));
    for (img, expected) in [(opaque, "image/jpeg"), (transparent, "image/png")] {
        let mut src = std::io::Cursor::new(Vec::new());
        img.write_to(&mut src, image::ImageFormat::Png).unwrap();
        let (bytes, mime) = image_io::normalize_for_send(src.get_ref(), 1536).unwrap();
        assert_eq!(mime, expected);
        assert_eq!(image_io::decode_dimensions(&bytes).unwrap(), (64, 64));
    }
}

#[tokio::test]
async fn describe_image_requires_an_image() {
    let client = OpenRouterClient::with_base_url("http://127.0.0.1:9", "k");
    let req = DescribeRequest {
        model: "m".to_string(),
        prompt: "p".to_string(),
        images: vec![],
        max_image_dimension: 800,
        ..Default::default()
    };
    assert!(describe_image(&client, &req).await.is_err());
}

#[test]
fn size_conflict_check_rejects_pixels_plus_tier_or_ratio() {
    let err = check_size_conflict(Some("2048x2048"), Some("1K"), None).unwrap_err();
    assert!(err.to_string().contains("size"), "got: {err}");
    assert!(err.to_string().contains("image_size"), "got: {err}");
    assert!(err.to_string().contains("400"), "got: {err}");
    let err = check_size_conflict(Some("1024X768"), None, Some("4:3")).unwrap_err();
    assert!(err.to_string().contains("aspect_ratio"), "got: {err}");

    assert!(check_size_conflict(Some("2048x2048"), None, None).is_ok());
    assert!(check_size_conflict(Some("2K"), Some("2K"), Some("1:1")).is_ok());
    assert!(check_size_conflict(None, Some("1K"), Some("1:1")).is_ok());
}

#[test]
fn prepare_inputs_rejects_oversized_inputs_before_decoding() {
    use crate::resources::{MAX_IMAGE_BYTES, MAX_IMAGE_TOTAL_BYTES, MAX_INPUTS_PER_LIST};
    let invalid = InputImage::inline(vec![0], "invalid", None);
    let oversized = InputImage::inline(vec![0; MAX_IMAGE_BYTES + 1], "large", None);
    let shared = InputImage::inline(vec![0; MAX_IMAGE_TOTAL_BYTES / 4 + 1], "shared", None);
    let dir = tempfile::tempdir().unwrap();
    let large_file = dir.path().join("large.png");
    std::fs::File::create(&large_file)
        .unwrap()
        .set_len(MAX_IMAGE_BYTES as u64 + 1)
        .unwrap();
    for (case, batch, want) in [
        (
            "too many inputs",
            vec![invalid.clone(); MAX_INPUTS_PER_LIST + 1],
            "at most",
        ),
        ("one oversized inline", vec![invalid, oversized], "exceeds"),
        ("total bytes", vec![shared; 4], "total bytes"),
    ] {
        let error = prepare_inputs(&batch, 1).err().unwrap().to_string();
        assert!(error.contains(want), "{case}: {error}");
    }
    let error = format!(
        "{:#}",
        prepare_inputs(&[InputImage::from_path(large_file, None)], 1)
            .err()
            .unwrap()
    );
    assert!(
        error.contains("limit") || error.contains("exceed"),
        "{error}"
    );
}
