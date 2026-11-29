use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use std::hash::{Hash, Hasher};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MediaKind {
    Image,
    Video,
    Audio,
    Music,
    Transcript,
}

impl MediaKind {
    fn prefix(self) -> &'static str {
        match self {
            MediaKind::Image => "img",
            MediaKind::Video => "vid",
            MediaKind::Audio => "aud",
            MediaKind::Music => "mus",
            MediaKind::Transcript => "transcript",
        }
    }
}

fn model_token(model: &str) -> String {
    let tail = model.rsplit('/').next().unwrap_or(model);
    sanitize(tail).to_ascii_lowercase()
}

fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_dash = false;
    for c in s.chars() {
        let c = if c == ':' { 'x' } else { c };
        if c.is_ascii_alphanumeric() || c == '-' {
            out.push(c);
            prev_dash = c == '-';
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches('-').to_string()
}

fn collision_tail(model: &str, config: &[&str], seed: Option<u64>, now: DateTime<Utc>) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    model.hash(&mut h);
    config.hash(&mut h);
    seed.hash(&mut h);
    now.timestamp_subsec_nanos().hash(&mut h);
    format!("{:04x}", h.finish() & 0xffff)
}

pub(crate) fn auto_base_name(
    kind: MediaKind,
    model: &str,
    config: &[&str],
    seed: Option<u64>,
    now: DateTime<Utc>,
) -> String {
    let mut parts = vec![
        kind.prefix().to_string(),
        now.format("%Y%m%d-%H%M%S").to_string(),
        model_token(model),
    ];
    for t in config {
        let token = sanitize(t);
        if !token.is_empty() {
            parts.push(token);
        }
    }
    if let Some(s) = seed {
        parts.push(format!("seed{s}"));
    }
    parts.push(collision_tail(model, config, seed, now));
    parts.join("_")
}

pub(crate) fn output_dir() -> PathBuf {
    if let Ok(d) = std::env::var("OPENROUTER_MCP_OUTPUT_DIR")
        && !d.trim().is_empty()
    {
        return PathBuf::from(d);
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join("Downloads").join("openrouter-mcp");
    }
    std::env::temp_dir().join("openrouter-mcp")
}

pub(crate) fn resolve_output_base(
    output: Option<String>,
    kind: MediaKind,
    model: &str,
    config: &[&str],
    seed: Option<u64>,
) -> PathBuf {
    resolve_output_base_in(&output_dir(), output, kind, model, config, seed)
}

pub(crate) fn resolve_output_base_in(
    dir: &Path,
    output: Option<String>,
    kind: MediaKind,
    model: &str,
    config: &[&str],
    seed: Option<u64>,
) -> PathBuf {
    match output {
        Some(o) if !o.trim().is_empty() => PathBuf::from(o),
        _ => dir.join(auto_base_name(kind, model, config, seed, Utc::now())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{TimeZone, Timelike};

    fn at(nanos: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 6, 17, 17, 22, 45)
            .unwrap()
            .with_nanosecond(nanos)
            .unwrap()
    }

    #[test]
    fn auto_base_name_encodes_kind_time_model_config_seed_and_a_hex_tail() {
        type Case<'a> = (
            &'a str,
            MediaKind,
            &'a str,
            &'a [&'a str],
            Option<u64>,
            &'a str,
        );
        let cases: [Case; 4] = [
            (
                "image with seed",
                MediaKind::Image,
                "google/gemini-3.1-flash-image-preview",
                &["16:9", "2K"],
                Some(4242),
                "img_20260617-172245_gemini-3-1-flash-image-preview_16x9_2K_seed4242_",
            ),
            (
                "video without seed",
                MediaKind::Video,
                "google/veo-3",
                &["16:9", "720p", "8s"],
                None,
                "vid_20260617-172245_veo-3_16x9_720p_8s_",
            ),
            (
                "audio keeps case and drops empty config",
                MediaKind::Audio,
                "openai/gpt-4o-mini-tts",
                &["alloy", "", "mp3"],
                Some(1),
                "aud_20260617-172245_gpt-4o-mini-tts_alloy_mp3_seed1_",
            ),
            (
                "music prefix",
                MediaKind::Music,
                "google/lyria-3-clip-preview",
                &["mp3"],
                None,
                "mus_20260617-172245_lyria-3-clip-preview_mp3_",
            ),
        ];
        for (case, kind, model, config, seed, prefix) in cases {
            let n = auto_base_name(kind, model, config, seed, at(0));
            assert!(n.starts_with(prefix), "{case}: {n}");
            assert_eq!(n.contains("seed"), seed.is_some(), "{case}: {n}");
            let tail = n.rsplit('_').next().unwrap();
            assert_eq!(tail.len(), 4, "{case}: {n}");
            assert!(tail.chars().all(|c| c.is_ascii_hexdigit()), "{case}: {n}");
        }

        let a = auto_base_name(MediaKind::Image, "m", &["1:1"], Some(7), at(0));
        let b = auto_base_name(MediaKind::Image, "m", &["1:1"], Some(7), at(500_000_000));
        assert_ne!(a, b, "sub-second nanos break collisions");
    }

    #[test]
    fn output_base_uses_explicit_output_verbatim_else_an_auto_name() {
        let p = resolve_output_base(
            Some("out/hero.png".to_string()),
            MediaKind::Image,
            "m",
            &[],
            None,
        );
        assert_eq!(p, PathBuf::from("out/hero.png"));

        let p = resolve_output_base(
            Some("   ".to_string()),
            MediaKind::Image,
            "m",
            &["1:1"],
            None,
        );
        assert!(p.file_name().unwrap().to_string_lossy().starts_with("img_"));

        let dir = PathBuf::from("/tmp/transcripts");
        let p = resolve_output_base_in(
            &dir,
            None,
            MediaKind::Transcript,
            "elevenlabs/scribe-v2",
            &[],
            None,
        );
        assert_eq!(p.parent(), Some(dir.as_path()));
        let name = p.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with("transcript_"), "{name}");
        assert!(name.contains("_scribe-v2_"), "{name}");
    }
}

#[cfg(test)]
mod audit_regression {
    use super::*;
    use chrono::{TimeZone, Timelike};
    #[test]
    fn final_artifact_and_manifest_names_keep_configuration_and_nonce() {
        let t = Utc.with_ymd_and_hms(2026, 9, 7, 12, 0, 0).unwrap();
        for (kind, ext) in [
            (MediaKind::Image, "png"),
            (MediaKind::Video, "webm"),
            (MediaKind::Audio, "mp3"),
        ] {
            let a = PathBuf::from(auto_base_name(
                kind,
                "google/gemini-3.1",
                &["1:1", "0.5K"],
                Some(7),
                t,
            ));
            let b = PathBuf::from(auto_base_name(
                kind,
                "google/gemini-3.1",
                &["16:9", "2K"],
                Some(8),
                t.with_nanosecond(500_000_000).unwrap(),
            ));
            assert_ne!(a.with_extension(ext), b.with_extension(ext));
            assert_eq!(a.with_extension(ext).file_stem(), a.file_name());
            assert!(a.to_str().unwrap().contains("0-5K_seed7"));
            assert_ne!(crate::manifest::path(&a), crate::manifest::path(&b));
            assert!(
                crate::manifest::path(&a)
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .starts_with(a.to_str().unwrap())
            );
            assert_ne!(
                crate::image_gen::job::variant_output_path(&a, None, 0, 2, ext),
                crate::image_gen::job::variant_output_path(&b, None, 0, 2, ext)
            );
        }
    }
}
