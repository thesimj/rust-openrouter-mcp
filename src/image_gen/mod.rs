use std::borrow::Cow;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};

use crate::chat_gen;
use crate::image_io;
use crate::openrouter::{ImageProvider, ImageUrl, ImagesRequest, InputReference, OpenRouterClient};

pub(crate) mod job;

pub(crate) use job::{JobSummary, run_job};

const DEFAULT_MAX_DIMENSION: u32 = 1536;

const MAX_DIMENSION_CEILING: u32 = 4096;

#[derive(Debug, Clone)]
pub enum ImageSource {
    Path(PathBuf),
    Inline { bytes: Arc<[u8]>, name: String },
}

#[derive(Debug, Clone)]
pub struct InputImage {
    pub source: ImageSource,
    pub label: Option<String>,
}

impl InputImage {
    pub fn from_path(path: impl Into<PathBuf>, label: Option<String>) -> Self {
        Self {
            source: ImageSource::Path(path.into()),
            label,
        }
    }

    pub fn inline(bytes: Vec<u8>, name: impl Into<String>, label: Option<String>) -> Self {
        Self {
            source: ImageSource::Inline {
                bytes: bytes.into(),
                name: name.into(),
            },
            label,
        }
    }

    pub fn display_name(&self) -> String {
        match &self.source {
            ImageSource::Path(p) => p
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            ImageSource::Inline { name, .. } => name.clone(),
        }
    }

    pub fn source_label(&self) -> String {
        match &self.source {
            ImageSource::Path(p) => p.to_string_lossy().into_owned(),
            ImageSource::Inline { name, .. } => name.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateRequest {
    pub model: String,
    pub prompt: String,
    pub aspect_ratio: Option<String>,
    pub image_size: Option<String>,
    pub seed: Option<u64>,
    pub images: Vec<InputImage>,
    pub max_image_dimension: u32,
    pub quality: Option<String>,
    pub output_format: Option<String>,
    pub background: Option<String>,
    pub output_compression: Option<u32>,
    pub size: Option<String>,
    pub provider: Option<ImageProvider>,
}

fn is_pixel_size(size: &str) -> bool {
    let s = size.trim();
    s.split_once(['x', 'X']).is_some_and(|(w, h)| {
        w.parse::<u32>().is_ok_and(|w| w > 0) && h.parse::<u32>().is_ok_and(|h| h > 0)
    })
}

pub fn check_size_conflict(
    size: Option<&str>,
    image_size: Option<&str>,
    aspect_ratio: Option<&str>,
) -> Result<()> {
    let Some(size) = size.filter(|s| is_pixel_size(s)) else {
        return Ok(());
    };
    let conflicting: Vec<&str> = [
        image_size.map(|_| "image_size"),
        aspect_ratio.map(|_| "aspect_ratio"),
    ]
    .into_iter()
    .flatten()
    .collect();
    anyhow::ensure!(
        conflicting.is_empty(),
        "size {size:?} is pixel dimensions and conflicts with {}: OpenRouter returns 400 when \
         both are given. Pass either size (pixels) or image_size + aspect_ratio, not both",
        conflicting.join(" and ")
    );
    Ok(())
}

pub fn resolve_max_dimension(explicit: Option<u32>) -> u32 {
    max_dimension_or_default(
        explicit.or_else(|| crate::settings::env_number("OPENROUTER_IMAGE_MAX_DIMENSION")),
    )
}

fn max_dimension_or_default(cap: Option<u32>) -> u32 {
    cap.unwrap_or(DEFAULT_MAX_DIMENSION)
        .clamp(1, MAX_DIMENSION_CEILING)
}

#[derive(Debug, Clone)]
pub struct GeneratedImage {
    pub bytes: Vec<u8>,
    pub mime: String,
    pub dimensions: Option<(u32, u32)>,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
    pub warnings: Vec<String>,
}

fn assemble_prompt(prompt: &str, images: &[InputImage]) -> String {
    if images.iter().all(|i| i.label.is_none()) {
        return prompt.to_string();
    }
    let mut block = String::from("Reference images:\n");
    for (i, img) in images.iter().enumerate() {
        let name = img.display_name();
        let label = img.label.as_deref().unwrap_or("image");
        block.push_str(&format!("{}. {label}: {name}\n", i + 1));
    }
    format!("{block}\nUser prompt:\n{prompt}")
}

pub(crate) struct PreparedInput {
    pub data_url: String,
    pub normalized_mime: &'static str,
    pub original_width: u32,
    pub original_height: u32,
    pub normalized_width: u32,
    pub normalized_height: u32,
    pub source_mime: Option<&'static str>,
    pub warnings: Vec<String>,
}

pub(crate) fn prepare_inputs(images: &[InputImage], max_dim: u32) -> Result<Vec<PreparedInput>> {
    use crate::resources::{MAX_IMAGE_BYTES, MAX_IMAGE_TOTAL_BYTES, MAX_INPUTS_PER_LIST};

    anyhow::ensure!(
        images.len() <= MAX_INPUTS_PER_LIST,
        "at most {MAX_INPUTS_PER_LIST} input images are allowed"
    );
    let mut total = 0usize;
    let mut inputs = Vec::with_capacity(images.len());
    for img in images {
        let limit = MAX_IMAGE_BYTES.min(MAX_IMAGE_TOTAL_BYTES - total);
        let bytes: Cow<'_, [u8]> = match &img.source {
            ImageSource::Path(p) => Cow::Owned(
                crate::resources::read_file_limited(p, limit)
                    .with_context(|| format!("could not read input image {}", p.display()))?,
            ),
            ImageSource::Inline { bytes, .. } => {
                anyhow::ensure!(
                    bytes.len() <= MAX_IMAGE_BYTES,
                    "input image exceeds {MAX_IMAGE_BYTES} bytes"
                );
                anyhow::ensure!(
                    bytes.len() <= limit,
                    "input images exceed {MAX_IMAGE_TOTAL_BYTES} total bytes"
                );
                Cow::Borrowed(bytes)
            }
        };
        total += bytes.len();
        inputs.push(bytes);
    }
    images
        .iter()
        .zip(inputs)
        .map(|(img, bytes)| {
            if image_io::is_svg(&bytes) {
                let svg = image_io::svg_to_png(&bytes, max_dim)
                    .with_context(|| format!("could not rasterize SVG {}", img.source_label()))?;
                let (normalized_width, normalized_height) = image_io::decode_dimensions(&svg.png)?;
                let mut warnings = Vec::new();
                if svg.has_text {
                    warnings.push(
                        "SVG contains <text> which is not rendered (no fonts are loaded)"
                            .to_string(),
                    );
                }
                Ok(PreparedInput {
                    data_url: crate::base64_codec::data_url(&svg.png, "image/png"),
                    normalized_mime: "image/png",
                    original_width: svg.intrinsic_width,
                    original_height: svg.intrinsic_height,
                    normalized_width,
                    normalized_height,
                    source_mime: Some("image/svg+xml"),
                    warnings,
                })
            } else {
                let (original_width, original_height) = image_io::decode_dimensions(&bytes)?;
                let (encoded, mime) = image_io::normalize_for_send(&bytes, max_dim)?;
                let (normalized_width, normalized_height) = image_io::decode_dimensions(&encoded)?;
                Ok(PreparedInput {
                    data_url: crate::base64_codec::data_url(&encoded, mime),
                    normalized_mime: mime,
                    original_width,
                    original_height,
                    normalized_width,
                    normalized_height,
                    source_mime: None,
                    warnings: Vec::new(),
                })
            }
        })
        .collect()
}

pub(crate) async fn prepare_inputs_async(
    images: &[InputImage],
    max_dim: u32,
) -> Result<Vec<PreparedInput>> {
    let images = images.to_vec();
    crate::resources::run_blocking(move || prepare_inputs(&images, max_dim)).await
}

#[derive(Debug)]
pub(crate) struct GenContent {
    prompt: String,
    input_references: Vec<InputReference>,
}

fn canonical_mime(mime: &str) -> String {
    let m = mime.trim().to_ascii_lowercase();
    match m.as_str() {
        "image/jpg" => "image/jpeg".to_string(),
        "image/svg" => "image/svg+xml".to_string(),
        _ => m,
    }
}

pub(crate) fn build_gen_content(
    prompt: &str,
    images: &[InputImage],
    prepared: &[PreparedInput],
) -> GenContent {
    GenContent {
        prompt: assemble_prompt(prompt, images),
        input_references: prepared
            .iter()
            .map(|p| {
                InputReference::image(ImageUrl {
                    url: p.data_url.clone(),
                })
            })
            .collect(),
    }
}

fn resolution_for(image_size: &str) -> String {
    match image_size.trim() {
        "0.5K" | "0.5k" | "512" => "512".to_string(),
        other => other.to_string(),
    }
}

/// One image per request: most models cap `n` at 1, so variants fan out across calls.
pub(crate) async fn generate_core(
    client: &OpenRouterClient,
    req: &GenerateRequest,
    seed: Option<u64>,
    content: &GenContent,
) -> Result<GeneratedImage> {
    let request = ImagesRequest {
        model: req.model.clone(),
        prompt: &content.prompt,
        resolution: req.image_size.as_deref().map(resolution_for),
        aspect_ratio: req.aspect_ratio.clone(),
        seed,
        input_references: &content.input_references,
        quality: req.quality.clone(),
        output_format: req.output_format.clone(),
        background: req.background.clone(),
        output_compression: req.output_compression,
        size: req.size.clone(),
        provider: req.provider.clone(),
    };

    let (resp, generation_id) = client.generate_images(&request).await?;
    let cost = resp.usage.as_ref().and_then(|u| u.cost);
    let receipt = crate::billing::Receipt {
        cost,
        generation_id: generation_id.clone(),
    };
    crate::resources::run_blocking(move || decode_generated(resp, cost, generation_id))
        .await
        .map_err(|error| receipt.attach(error))
}

fn decode_generated(
    resp: crate::openrouter::ImagesResponse,
    cost: Option<f64>,
    generation_id: Option<String>,
) -> Result<GeneratedImage> {
    let item = resp
        .data
        .into_iter()
        .next()
        .context("model returned no image (it may have refused)")?;

    let bytes = crate::base64_codec::decode_base64(&item.b64_json)?;
    let mut warnings = Vec::new();
    let declared_canonical = item.media_type.as_deref().map(canonical_mime);
    let mime = match image_io::sniff_mime(&bytes) {
        Some(sniffed) => {
            if let (Some(declared), Some(canonical)) = (&item.media_type, &declared_canonical)
                && canonical != sniffed
            {
                warnings.push(format!(
                    "provider declared media_type {declared:?} but the image bytes are \
                     actually {sniffed}; saved using the sniffed type"
                ));
            }
            sniffed.to_string()
        }
        None => declared_canonical.unwrap_or_else(|| "image/png".to_string()),
    };
    let dimensions = if mime == "image/svg+xml" {
        let dimensions = image_io::svg_dimensions(&bytes);
        if dimensions.is_none() {
            warnings.push(
                "could not read the SVG's size; width, height and the size check are skipped"
                    .to_string(),
            );
        }
        dimensions
    } else {
        Some(image_io::decode_dimensions(&bytes)?)
    };

    Ok(GeneratedImage {
        bytes,
        mime,
        dimensions,
        cost,
        generation_id,
        warnings,
    })
}

#[derive(Debug, Clone, Default)]
pub struct DescribeRequest {
    pub model: String,
    pub prompt: String,
    pub images: Vec<InputImage>,
    pub max_image_dimension: u32,
    pub reasoning_effort: Option<String>,
    pub system: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub provider: Option<crate::openrouter::ProviderRouting>,
}

pub async fn describe_image(
    client: &OpenRouterClient,
    req: &DescribeRequest,
) -> Result<chat_gen::ChatResult> {
    if req.images.is_empty() {
        anyhow::bail!("describe_image requires at least one input image");
    }
    chat_gen::complete(
        client,
        chat_gen::ChatInputs {
            model: &req.model,
            system: req.system.as_deref(),
            prompt: &assemble_prompt(&req.prompt, &req.images),
            temperature: req.temperature,
            max_tokens: req.max_tokens,
            images: &req.images,
            max_image_dimension: req.max_image_dimension,
            reasoning_effort: req.reasoning_effort.as_deref(),
            provider: req.provider.clone(),
            ..Default::default()
        },
    )
    .await
}

#[cfg(test)]
mod tests;
