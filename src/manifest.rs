use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Serialize;

/// Kept in every manifest for compatibility with files earlier versions wrote.
pub const PROMPT_SOURCE: &str = "inline";

#[derive(Debug, Serialize)]
pub struct Manifest {
    pub endpoint: &'static str,
    pub model: String,
    pub prompt: String,
    pub prompt_source: &'static str,
    pub aspect_ratio: Option<String>,
    pub image_size: Option<String>,
    pub base_seed: Option<u64>,
    pub variants_requested: usize,
    pub max_image_dimension: u32,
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
    pub provider: Option<crate::openrouter::ImageProvider>,
    pub created_at: String,
    pub input_images: Vec<InputImageMeta>,
    pub variants: Vec<VariantMeta>,
}

#[derive(Debug, Serialize)]
pub struct InputImageMeta {
    pub index: usize,
    pub label: Option<String>,
    pub source: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_mime_type: Option<&'static str>,
    pub original_width: u32,
    pub original_height: u32,
    pub normalized_mime_type: &'static str,
    pub normalized_width: u32,
    pub normalized_height: u32,
    pub normalization_max_side: u32,
}

#[derive(Debug, Default, Serialize)]
pub struct VariantMeta {
    pub index: usize,
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    pub requested_aspect_ratio: Option<String>,
    pub requested_image_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_image_size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_id: Option<String>,
    pub duration_ms: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub fn path(base: &Path) -> PathBuf {
    crate::output::in_parent_of(
        base,
        format!("{}.manifest.json", crate::output::base_stem(base)),
    )
}

pub async fn write(path: &Path, manifest: &impl Serialize) -> Result<()> {
    let json = serde_json::to_string_pretty(manifest).context("could not serialize manifest")?;
    crate::output::write_bytes(path, json.as_bytes())
        .await
        .with_context(|| format!("could not write manifest {}", path.display()))?;
    Ok(())
}

pub async fn write_or_report(path: &Path, manifest: &impl Serialize) -> Option<String> {
    write(path, manifest)
        .await
        .err()
        .map(|e| format!("manifest write failed: {e:#}"))
}

#[derive(Debug, Serialize)]
pub struct VideoManifest {
    pub endpoint: &'static str,
    pub job_id: String,
    pub generation_id: Option<String>,
    pub cost: Option<f64>,
    pub model: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt: Option<String>,
    pub prompt_source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub with_audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    pub max_image_dimension: u32,
    pub created_at: String,
    pub frame_images: Vec<FrameImageMeta>,
    pub input_references: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reference_audio: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub reference_videos: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub creativity: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upscale_factor: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<crate::openrouter::VideoProvider>,
    pub clips: Vec<VideoClipMeta>,
}

#[derive(Debug, Serialize)]
pub struct FrameImageMeta {
    pub index: usize,
    pub frame_type: crate::openrouter::FrameType,
    pub source: String,
    pub normalized_width: u32,
    pub normalized_height: u32,
}

#[derive(Debug, Default, Serialize)]
pub struct VideoClipMeta {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mime_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolution: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aspect_ratio: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub has_audio: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct AudioManifest {
    pub endpoint: &'static str,
    pub model: String,
    pub input: String,
    pub input_source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub voice: Option<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub voice_reference: bool,
    pub response_format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub speed: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<crate::openrouter::AudioProvider>,
    pub created_at: String,
    pub output: AudioOutputMeta,
}

#[derive(Debug, Serialize)]
pub struct MusicManifest {
    pub endpoint: &'static str,
    pub model: String,
    pub prompt: String,
    pub prompt_source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<crate::openrouter::ProviderRouting>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transcript: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    pub created_at: String,
    pub output: AudioOutputMeta,
}

#[derive(Debug, Serialize)]
pub struct AudioOutputMeta {
    pub path: String,
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation_id: Option<String>,
}
