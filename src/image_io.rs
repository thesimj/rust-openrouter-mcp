use anyhow::{Context, Result, bail};

pub fn normalize_to_png(bytes: &[u8], max_side: u32) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    decode_and_fit(bytes, max_side)?
        .write_to(&mut out, image::ImageFormat::Png)
        .context("could not encode normalized PNG")?;
    Ok(out.into_inner())
}

const JPEG_QUALITY: u8 = 85;

pub fn normalize_for_send(bytes: &[u8], max_side: u32) -> Result<(Vec<u8>, &'static str)> {
    let img = decode_and_fit(bytes, max_side)?;
    let mut out = std::io::Cursor::new(Vec::new());
    if img.color().has_alpha() {
        img.write_to(&mut out, image::ImageFormat::Png)
            .context("could not encode normalized PNG")?;
        return Ok((out.into_inner(), "image/png"));
    }
    img.write_with_encoder(image::codecs::jpeg::JpegEncoder::new_with_quality(
        &mut out,
        JPEG_QUALITY,
    ))
    .context("could not encode normalized JPEG")?;
    Ok((out.into_inner(), "image/jpeg"))
}

/// Decompression bombs are already refused: `image::Limits::default()` caps decode at 512 MB.
fn decode_and_fit(bytes: &[u8], max_side: u32) -> Result<image::DynamicImage> {
    let img = image::load_from_memory(bytes).context("could not decode input image")?;
    Ok(if img.width() > max_side || img.height() > max_side {
        img.resize(max_side, max_side, image::imageops::FilterType::Lanczos3)
    } else {
        img
    })
}

pub fn is_svg(bytes: &[u8]) -> bool {
    let head = bytes.get(..1024).unwrap_or(bytes);
    let head = head.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(head);
    let text = String::from_utf8_lossy(head);
    let trimmed = text.trim_start();
    trimmed.starts_with("<svg")
        || (trimmed.starts_with("<?xml") && text.contains("<svg"))
        || (trimmed.starts_with("<!--") && text.contains("<svg"))
}

pub struct RasterizedSvg {
    pub png: Vec<u8>,
    pub intrinsic_width: u32,
    pub intrinsic_height: u32,
    pub has_text: bool,
}

pub fn svg_to_png(bytes: &[u8], max_side: u32) -> Result<RasterizedSvg> {
    use resvg::{tiny_skia, usvg};

    let opt = svg_options();
    let tree = usvg::Tree::from_data(bytes, &opt).context("could not parse SVG")?;
    let Some((w, h)) = usable_size(&tree) else {
        let size = tree.size();
        bail!(
            "SVG has a degenerate size ({}x{})",
            size.width(),
            size.height()
        );
    };

    let scale = f64::from(max_side) / f64::from(w.max(h));
    let out_w = ((f64::from(w) * scale).round() as u32).max(1);
    let out_h = ((f64::from(h) * scale).round() as u32).max(1);
    let mut pixmap = tiny_skia::Pixmap::new(out_w, out_h)
        .with_context(|| format!("could not allocate a {out_w}x{out_h} pixmap for the SVG"))?;
    #[allow(clippy::cast_possible_truncation)]
    let transform = tiny_skia::Transform::from_scale(scale as f32, scale as f32);
    resvg::render(&tree, transform, &mut pixmap.as_mut());
    let png = pixmap
        .encode_png()
        .context("could not encode the rasterized SVG as PNG")?;

    Ok(RasterizedSvg {
        png,
        intrinsic_width: w.round() as u32,
        intrinsic_height: h.round() as u32,
        has_text: bytes
            .windows(5)
            .any(|win| win.eq_ignore_ascii_case(b"<text")),
    })
}

pub fn extension_for(mime: &str) -> &'static str {
    match mime {
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/svg+xml" => "svg",
        _ => "bin",
    }
}

pub fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    match image::guess_format(bytes).ok()? {
        image::ImageFormat::Png => Some("image/png"),
        image::ImageFormat::Jpeg => Some("image/jpeg"),
        image::ImageFormat::WebP => Some("image/webp"),
        image::ImageFormat::Gif => Some("image/gif"),
        _ => None,
    }
}

pub fn svg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    use resvg::usvg;
    let tree = usvg::Tree::from_data(bytes, &svg_options()).ok()?;
    let (w, h) = usable_size(&tree)?;
    Some((w.round() as u32, h.round() as u32))
}

fn usable_size(tree: &resvg::usvg::Tree) -> Option<(f32, f32)> {
    let size = tree.size();
    let (w, h) = (size.width(), size.height());
    (w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0).then_some((w, h))
}

fn svg_options() -> resvg::usvg::Options<'static> {
    resvg::usvg::Options {
        image_href_resolver: resvg::usvg::ImageHrefResolver {
            resolve_string: Box::new(|_, _| None),
            ..Default::default()
        },
        ..Default::default()
    }
}

pub fn decode_dimensions(bytes: &[u8]) -> Result<(u32, u32)> {
    image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .context("could not guess image format")?
        .into_dimensions()
        .context("could not read image dimensions")
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

pub fn aspect_ratio_string(width: u32, height: u32) -> String {
    let g = gcd(width, height);
    if g == 0 {
        return format!("{width}:{height}");
    }
    format!("{}:{}", width / g, height / g)
}

/// Documented per-ratio sizes are inexact: 16:9 at 1K is 1344x768.
const ASPECT_TOLERANCE: f64 = 0.04;

pub fn aspect_matches(requested: &str, width: u32, height: u32) -> Option<bool> {
    let (rw, rh) = requested.split_once(':')?;
    let rw: f64 = rw.trim().parse().ok()?;
    let rh: f64 = rh.trim().parse().ok()?;
    if rw <= 0.0 || rh <= 0.0 || height == 0 {
        return None;
    }
    let requested = rw / rh;
    let actual = f64::from(width) / f64::from(height);
    Some((requested - actual).abs() / requested <= ASPECT_TOLERANCE)
}

const SIZE_TIERS: [(&str, u32); 7] = [
    ("0.5K", 512),
    ("768", 768),
    ("1K", 1024),
    ("1.5K", 1536),
    ("2K", 2048),
    ("4K", 4096),
    ("8K", 8192),
];

pub fn classify_image_size(square_side: u32) -> &'static str {
    SIZE_TIERS
        .iter()
        .min_by_key(|(_, px)| px.abs_diff(square_side))
        .map(|(tier, _)| *tier)
        .unwrap_or("1K")
}

fn tier_pixels(tier: &str) -> Option<u32> {
    let tier = tier.trim();
    if tier == "512" {
        return Some(512);
    }
    SIZE_TIERS
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(tier))
        .map(|(_, px)| *px)
}

#[derive(Debug)]
pub struct DimensionCheck {
    pub actual_aspect_ratio: String,
    pub actual_image_size: &'static str,
    pub warnings: Vec<String>,
}

pub fn check_dimensions(
    width: u32,
    height: u32,
    requested_aspect: Option<&str>,
    requested_size: Option<&str>,
) -> DimensionCheck {
    let actual_aspect_ratio = aspect_ratio_string(width, height);
    let equal_area_side = (f64::from(width) * f64::from(height)).sqrt().round() as u32;
    let actual_image_size = classify_image_size(equal_area_side);
    let mut warnings = Vec::new();

    if let Some(req) = requested_aspect
        && aspect_matches(req, width, height) == Some(false)
    {
        warnings.push(format!(
            "requested aspect_ratio {req} but image is {actual_aspect_ratio} ({width}x{height})"
        ));
    }
    if let Some(req) = requested_size
        && tier_pixels(req) != tier_pixels(actual_image_size)
    {
        warnings.push(format!(
            "requested image_size {req} but image is ~{actual_image_size} ({}px)",
            width.max(height)
        ));
    }

    DimensionCheck {
        actual_aspect_ratio,
        actual_image_size,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

    const SVG_200X100: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="100" viewBox="0 0 200 100"><rect width="200" height="100" fill="#1e50a0"/></svg>"##;

    #[test]
    fn sniffs_svg_and_raster_formats_and_dimensions() {
        let png = crate::base64_codec::decode_base64(PNG_1X1_B64).unwrap();
        let cases = [
            ("svg", SVG_200X100.as_bytes(), true, None, Some((200, 100))),
            (
                "svg after whitespace",
                &b"  \n  <svg xmlns='...'></svg>"[..],
                true,
                None,
                None,
            ),
            (
                "svg after xml prolog",
                &br#"<?xml version="1.0"?>\n<svg xmlns="http://www.w3.org/2000/svg"></svg>"#[..],
                true,
                None,
                None,
            ),
            ("png", &png[..], false, Some("image/png"), None),
            ("plain text", &b"just some text"[..], false, None, None),
        ];
        for (case, bytes, svg, mime, dims) in cases {
            assert_eq!(is_svg(bytes), svg, "{case}");
            assert_eq!(sniff_mime(bytes), mime, "{case}");
            assert_eq!(svg_dimensions(bytes), dims, "{case}");
        }
        assert_eq!(decode_dimensions(&png).unwrap(), (1, 1));
    }

    #[test]
    fn svg_to_png_fits_cap_reports_intrinsic_size_and_flags_text() {
        let r = svg_to_png(SVG_200X100.as_bytes(), 800).unwrap();
        assert_eq!(&r.png[1..4], b"PNG");
        assert_eq!(decode_dimensions(&r.png).unwrap(), (800, 400));
        assert_eq!((r.intrinsic_width, r.intrinsic_height), (200, 100));
        assert!(!r.has_text);

        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="50" height="20"><text x="0" y="10">hi</text></svg>"#;
        assert!(svg_to_png(svg.as_bytes(), 800).unwrap().has_text);

        assert!(svg_to_png(b"<svg>not closed", 800).is_err());
    }

    #[test]
    fn extension_for_maps_known_types() {
        for (mime, want) in [
            ("image/png", "png"),
            ("image/jpeg", "jpg"),
            ("image/webp", "webp"),
            ("image/gif", "gif"),
            ("image/svg+xml", "svg"),
            ("application/octet-stream", "bin"),
        ] {
            assert_eq!(extension_for(mime), want, "{mime}");
        }
    }

    #[test]
    fn normalize_to_png_downscales_only_above_cap() {
        let jpeg_1000x500 = image::DynamicImage::ImageRgb8(image::RgbImage::new(1000, 500));
        let png_2x2 = image::DynamicImage::ImageRgba8(image::RgbaImage::new(2, 2));
        for (case, img, format, want) in [
            (
                "jpeg above cap",
                jpeg_1000x500,
                image::ImageFormat::Jpeg,
                (800, 400),
            ),
            ("png within cap", png_2x2, image::ImageFormat::Png, (2, 2)),
        ] {
            let mut buf = std::io::Cursor::new(Vec::new());
            img.write_to(&mut buf, format).unwrap();
            let png = normalize_to_png(buf.get_ref(), 800).unwrap();
            assert_eq!(&png[1..4], b"PNG", "{case}");
            assert_eq!(decode_dimensions(&png).unwrap(), want, "{case}");
        }
    }

    #[test]
    fn aspect_ratio_reduces_and_matches_within_tolerance() {
        for (w, h, want) in [
            (2048, 2048, "1:1"),
            (1344, 768, "7:4"),
            (1920, 1080, "16:9"),
        ] {
            assert_eq!(aspect_ratio_string(w, h), want, "{w}x{h}");
        }
        for (case, requested, w, h, want) in [
            ("square", "1:1", 2048, 2048, Some(true)),
            ("documented 16:9 1K size", "16:9", 1344, 768, Some(true)),
            ("mismatch", "1:1", 1024, 512, Some(false)),
            ("unparseable", "not-a-ratio", 100, 100, None),
        ] {
            assert_eq!(aspect_matches(requested, w, h), want, "{case}");
        }
    }

    #[test]
    fn check_dimensions_classifies_tier_and_warns_only_on_mismatch() {
        let cases = [
            (
                "size override",
                2048,
                2048,
                Some("1:1"),
                Some("1K"),
                "2K",
                Some("image_size"),
            ),
            (
                "request honored",
                1024,
                1024,
                Some("1:1"),
                Some("1K"),
                "1K",
                None,
            ),
            (
                "wide 16:9 by area",
                1344,
                768,
                Some("16:9"),
                Some("1K"),
                "1K",
                None,
            ),
            (
                "wide 21:9 by area",
                1584,
                672,
                Some("21:9"),
                Some("1K"),
                "1K",
                None,
            ),
            ("nearest tier", 1900, 1900, None, None, "2K", None),
            ("512 spelling", 512, 512, None, Some("512"), "0.5K", None),
            ("0.5K spelling", 512, 512, None, Some("0.5K"), "0.5K", None),
            ("768 spelling", 768, 768, None, Some("768"), "768", None),
            ("lowercase 1k", 1024, 1024, None, Some("1k"), "1K", None),
            (
                "1.5K spelling",
                1536,
                1536,
                None,
                Some("1.5K"),
                "1.5K",
                None,
            ),
            ("2K spelling", 2048, 2048, None, Some("2K"), "2K", None),
            ("4K spelling", 4096, 4096, None, Some("4K"), "4K", None),
            ("8K spelling", 8192, 8192, None, Some("8K"), "8K", None),
            (
                "real mismatch",
                512,
                512,
                None,
                Some("1K"),
                "0.5K",
                Some("image_size"),
            ),
        ];
        for (case, w, h, aspect, size, want_size, want_warning) in cases {
            let check = check_dimensions(w, h, aspect, size);
            assert_eq!(
                check.actual_aspect_ratio,
                aspect_ratio_string(w, h),
                "{case}"
            );
            assert_eq!(check.actual_image_size, want_size, "{case}");
            match want_warning {
                None => assert!(check.warnings.is_empty(), "{case}: {:?}", check.warnings),
                Some(word) => {
                    assert_eq!(check.warnings.len(), 1, "{case}");
                    assert!(check.warnings[0].contains(word), "{case}");
                }
            }
        }
    }
}

#[cfg(test)]
mod audit_regression {
    use super::*;
    #[test]
    fn svg_rejects_absolute_relative_and_nested_file_references() {
        let dir = tempfile::tempdir_in(std::env::current_dir().unwrap()).unwrap();
        let local = dir.path().join("synthetic.svg");
        let red = r##"<svg xmlns="http://www.w3.org/2000/svg" width="4" height="4"><rect width="4" height="4" fill="#ff0000"/></svg>"##;
        std::fs::write(&local, red).unwrap();
        let wrap = |href: &str| {
            format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="4" height="4"><image width="4" height="4" xlink:href="{href}"/></svg>"#
            )
        };
        let absolute = wrap(local.to_str().unwrap());
        let relative = wrap(
            local
                .strip_prefix(std::env::current_dir().unwrap())
                .unwrap()
                .to_str()
                .unwrap(),
        );
        let nested = wrap(&crate::base64_codec::data_url(
            absolute.as_bytes(),
            "image/svg+xml",
        ));
        for input in [&absolute, &relative, &nested] {
            assert_eq!(svg_dimensions(input.as_bytes()), Some((4, 4)));
            let png = svg_to_png(input.as_bytes(), 4).unwrap().png;
            let pixels = image::load_from_memory(&png).unwrap().to_rgba8();
            assert!(pixels.pixels().all(|p| p.0[3] == 0));
        }
        let embedded = wrap(&crate::base64_codec::data_url(
            red.as_bytes(),
            "image/svg+xml",
        ));
        let png = svg_to_png(embedded.as_bytes(), 4).unwrap().png;
        assert_eq!(
            image::load_from_memory(&png)
                .unwrap()
                .to_rgba8()
                .get_pixel(2, 2)
                .0,
            [255, 0, 0, 255]
        );
    }
}
