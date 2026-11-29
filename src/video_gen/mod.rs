use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail};

use crate::openrouter::VideoProvider;

mod job;

pub(crate) use job::run_job;

const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);
const DEFAULT_POLL_TIMEOUT: Duration = Duration::from_secs(600);
#[derive(Debug, Clone)]
pub struct VideoInput {
    pub path: PathBuf,
    pub frame_type: crate::openrouter::FrameType,
}

#[derive(Debug, Clone)]
pub struct MediaReference {
    pub source: String,
    pub url: String,
}

#[derive(Debug, Clone)]
pub struct VideoGenRequest {
    pub model: String,
    pub prompt: Option<String>,
    pub duration: Option<u32>,
    pub resolution: Option<String>,
    pub aspect_ratio: Option<String>,
    pub size: Option<String>,
    pub generate_audio: Option<bool>,
    pub seed: Option<u64>,
    pub frames: Vec<VideoInput>,
    pub references: Vec<PathBuf>,
    pub reference_audio: Vec<MediaReference>,
    pub reference_videos: Vec<MediaReference>,
    pub creativity: Option<u32>,
    pub upscale_factor: Option<f64>,
    pub provider: Option<VideoProvider>,
    pub max_image_dimension: u32,
    pub poll_interval: Duration,
    pub poll_timeout: Duration,
}

impl VideoGenRequest {
    pub fn has_references(&self) -> bool {
        !self.references.is_empty()
            || !self.reference_audio.is_empty()
            || !self.reference_videos.is_empty()
    }

    pub fn has_visual_or_media_input(&self) -> bool {
        !self.frames.is_empty() || self.has_references()
    }

    pub fn prompt_text(&self) -> Option<&str> {
        self.prompt
            .as_deref()
            .map(str::trim)
            .filter(|p| !p.is_empty())
    }

    pub fn validate(&self) -> Result<()> {
        if self.prompt_text().is_none() && !self.has_visual_or_media_input() {
            bail!(
                "prompt is required unless a first_frame/last_frame or a reference \
                 (image, audio or video) is given"
            );
        }
        if let Some(factor) = self.upscale_factor
            && (factor.is_nan() || factor <= 0.0)
        {
            bail!("upscale_factor must be > 0 (got {factor})");
        }
        Ok(())
    }
}

const MAX_TIMER: Duration = Duration::from_secs(30 * 24 * 60 * 60);

fn poll_setting(seconds: Option<u64>, default: Duration) -> Duration {
    seconds
        .map_or(default, Duration::from_secs)
        .clamp(Duration::from_secs(1), MAX_TIMER)
}

pub fn resolve_poll_interval() -> Duration {
    poll_setting(
        crate::settings::env_number("OPENROUTER_VIDEO_POLL_INTERVAL"),
        DEFAULT_POLL_INTERVAL,
    )
}

pub fn resolve_poll_timeout() -> Duration {
    poll_setting(
        crate::settings::env_number("OPENROUTER_VIDEO_POLL_TIMEOUT"),
        DEFAULT_POLL_TIMEOUT,
    )
}

fn delivery_timeout(seconds: Option<u64>) -> Option<Duration> {
    seconds
        .filter(|seconds| *seconds > 0)
        .map(|seconds| Duration::from_secs(seconds).min(MAX_TIMER))
}

fn resolve_delivery_timeout() -> Option<Duration> {
    delivery_timeout(crate::settings::env_number(
        "OPENROUTER_VIDEO_DELIVERY_TIMEOUT",
    ))
}

pub struct VideoSummary {
    pub path: PathBuf,
    pub duration: Option<u32>,
    pub resolution: Option<String>,
    pub aspect_ratio: Option<String>,
    pub has_audio: bool,
    pub mime: String,
}

pub struct VideoJobSummary {
    pub job_id: String,
    pub billing: crate::billing::Receipt,
    pub model: String,
    pub manifest_path: PathBuf,
    pub videos: Vec<VideoSummary>,
    pub warnings: Vec<String>,
    pub errors: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timer_settings_default_floor_and_cap() {
        for (case, raw, want) in [
            ("unset", None, None),
            ("zero disables", Some(0), None),
            ("seconds", Some(12), Some(Duration::from_secs(12))),
            ("capped", Some(u64::MAX), Some(MAX_TIMER)),
        ] {
            assert_eq!(delivery_timeout(raw), want, "delivery {case}");
        }

        let default = Duration::from_secs(5);
        for (case, raw, want) in [
            ("unset uses default", None, default),
            ("seconds", Some(9), Duration::from_secs(9)),
            ("floors at one second", Some(0), Duration::from_secs(1)),
            ("capped", Some(u64::MAX), MAX_TIMER),
        ] {
            assert_eq!(poll_setting(raw, default), want, "poll {case}");
        }
    }

    pub(super) fn request() -> VideoGenRequest {
        VideoGenRequest {
            model: "m".into(),
            prompt: Some("p".into()),
            duration: None,
            resolution: None,
            aspect_ratio: None,
            size: None,
            generate_audio: None,
            seed: None,
            frames: vec![],
            references: vec![],
            reference_audio: vec![],
            reference_videos: vec![],
            creativity: None,
            upscale_factor: None,
            provider: None,
            max_image_dimension: 800,
            poll_interval: Duration::from_secs(1),
            poll_timeout: Duration::from_secs(1),
        }
    }

    #[test]
    fn validate_enforces_prompt_or_input_and_a_positive_upscale_factor() {
        let media = |name: &str| MediaReference {
            source: name.into(),
            url: format!("https://cdn/{name}"),
        };
        let accepted = [
            ("prompt", request()),
            (
                "first frame without prompt",
                VideoGenRequest {
                    prompt: None,
                    frames: vec![VideoInput {
                        path: "f.png".into(),
                        frame_type: crate::openrouter::FrameType::FirstFrame,
                    }],
                    ..request()
                },
            ),
            (
                "image reference without prompt",
                VideoGenRequest {
                    prompt: None,
                    references: vec!["r.png".into()],
                    ..request()
                },
            ),
            (
                "audio reference without prompt",
                VideoGenRequest {
                    prompt: None,
                    reference_audio: vec![media("a.mp3")],
                    ..request()
                },
            ),
            (
                "video reference without prompt",
                VideoGenRequest {
                    prompt: None,
                    reference_videos: vec![media("v.mp4")],
                    ..request()
                },
            ),
            (
                "fractional upscale factor",
                VideoGenRequest {
                    upscale_factor: Some(0.5),
                    ..request()
                },
            ),
        ];
        for (case, req) in accepted {
            assert!(req.validate().is_ok(), "{case}");
        }

        let rejected = [
            (
                "no prompt or input",
                VideoGenRequest {
                    prompt: None,
                    ..request()
                },
                "prompt",
            ),
            (
                "blank prompt",
                VideoGenRequest {
                    prompt: Some("  ".into()),
                    ..request()
                },
                "prompt",
            ),
            (
                "zero upscale factor",
                VideoGenRequest {
                    upscale_factor: Some(0.0),
                    ..request()
                },
                "upscale_factor",
            ),
            (
                "negative upscale factor",
                VideoGenRequest {
                    upscale_factor: Some(-1.0),
                    ..request()
                },
                "upscale_factor",
            ),
            (
                "NaN upscale factor",
                VideoGenRequest {
                    upscale_factor: Some(f64::NAN),
                    ..request()
                },
                "upscale_factor",
            ),
        ];
        for (case, req, want) in rejected {
            let err = req.validate().unwrap_err().to_string();
            assert!(err.contains(want), "{case}: {err}");
        }
    }
}
