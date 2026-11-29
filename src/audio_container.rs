pub(crate) fn sniff(bytes: &[u8]) -> Option<(&'static str, &'static str)> {
    if bytes.starts_with(b"ID3") {
        Some(("audio/mpeg", "mp3"))
    } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE") {
        Some(("audio/wav", "wav"))
    } else if bytes.starts_with(b"fLaC") {
        Some(("audio/flac", "flac"))
    } else if bytes.starts_with(b"OggS") {
        Some(("audio/ogg", "ogg"))
    } else {
        None
    }
}

/// Raw PCM can open with the same bytes: trust this only when PCM was not requested.
pub(crate) fn looks_like_mpeg_frame(bytes: &[u8]) -> bool {
    const RESERVED_VERSION: u8 = 0x08;
    const RESERVED_LAYER: u8 = 0x00;
    const INVALID_BITRATE_INDEX: u8 = 0xF0;
    const RESERVED_SAMPLE_RATE_INDEX: u8 = 0x0C;
    let [0xFF, second, third, ..] = bytes else {
        return false;
    };
    let frame_sync = second & 0xE0 == 0xE0;
    frame_sync
        && second & 0x18 != RESERVED_VERSION
        && second & 0x06 != RESERVED_LAYER
        && third & 0xF0 != INVALID_BITRATE_INDEX
        && third & 0x0C != RESERVED_SAMPLE_RATE_INDEX
}

fn known_mime(mime: &str) -> Option<(&'static str, &'static str)> {
    match mime.trim().to_ascii_lowercase().as_str() {
        "audio/mpeg" | "audio/mp3" => Some(("audio/mpeg", "mp3")),
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some(("audio/wav", "wav")),
        "audio/pcm" | "audio/l16" => Some(("audio/pcm", "pcm")),
        "audio/flac" | "audio/x-flac" => Some(("audio/flac", "flac")),
        "audio/ogg" => Some(("audio/ogg", "ogg")),
        "audio/opus" => Some(("audio/opus", "opus")),
        "audio/aac" => Some(("audio/aac", "aac")),
        "audio/webm" => Some(("audio/webm", "webm")),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some(("audio/mp4", "m4a")),
        _ => None,
    }
}

fn requested_container(format: Option<&str>) -> (&'static str, &'static str) {
    match format {
        Some("wav") => ("audio/wav", "wav"),
        Some("flac") => ("audio/flac", "flac"),
        Some("opus") => ("audio/opus", "opus"),
        Some("pcm16") | Some("pcm") => ("audio/pcm", "pcm"),
        _ => ("audio/mpeg", "mp3"),
    }
}

pub(crate) fn container_for(
    bytes: &[u8],
    declared: Option<&str>,
    requested: Option<&str>,
) -> (&'static str, &'static str) {
    if let Some(container) = sniff(bytes) {
        return container;
    }
    if let Some(container) = declared.and_then(known_mime) {
        return container;
    }
    let requested = requested_container(requested);
    let pcm_requested = requested.1 == "pcm";
    if !pcm_requested && looks_like_mpeg_frame(bytes) {
        return ("audio/mpeg", "mp3");
    }
    requested
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn container_for_prefers_sniffed_bytes_then_the_declared_type_then_the_request() {
        for (case, bytes, declared, requested, want) in [
            (
                "id3 header",
                &b"ID3\x03\x00"[..],
                None,
                None,
                ("audio/mpeg", "mp3"),
            ),
            (
                "riff wave header",
                &b"RIFF\x24\x00\x00\x00WAVEfmt "[..],
                None,
                None,
                ("audio/wav", "wav"),
            ),
            (
                "flac header",
                &b"fLaC\x00"[..],
                None,
                None,
                ("audio/flac", "flac"),
            ),
            (
                "ogg header",
                &b"OggS\x00"[..],
                None,
                None,
                ("audio/ogg", "ogg"),
            ),
            (
                "id3 header beats a pcm request",
                &b"ID3\x03\x00"[..],
                None,
                Some("pcm"),
                ("audio/mpeg", "mp3"),
            ),
            (
                "id3 header beats a declared wav",
                &b"ID3\x03"[..],
                Some("audio/wav"),
                None,
                ("audio/mpeg", "mp3"),
            ),
            (
                "declared aac beats the request",
                &b"\x00\x01"[..],
                Some("audio/aac"),
                Some("mp3"),
                ("audio/aac", "aac"),
            ),
            (
                "declared type is trimmed and case-folded",
                &b"\x00\x01"[..],
                Some(" Audio/X-WAV "),
                None,
                ("audio/wav", "wav"),
            ),
            (
                "unknown declared type falls to the request",
                &b"\x00\x01"[..],
                Some("application/octet-stream"),
                Some("pcm"),
                ("audio/pcm", "pcm"),
            ),
            (
                "mpeg frame beats a wav request",
                &b"\xFF\xFB\x90\x00"[..],
                None,
                Some("wav"),
                ("audio/mpeg", "mp3"),
            ),
            (
                "pcm request beats an mpeg-like frame",
                &b"\xFF\xFB\x90\x00"[..],
                None,
                Some("pcm16"),
                ("audio/pcm", "pcm"),
            ),
            (
                "reserved-version frame falls to the default",
                &b"\xFF\xE8\x90\x00"[..],
                None,
                None,
                ("audio/mpeg", "mp3"),
            ),
            (
                "unknown bytes follow a wav request",
                &b"\x00\x01\x02"[..],
                None,
                Some("wav"),
                ("audio/wav", "wav"),
            ),
            (
                "unknown bytes follow a pcm16 request",
                &b"\x00\x01\x02"[..],
                None,
                Some("pcm16"),
                ("audio/pcm", "pcm"),
            ),
            (
                "unknown bytes default to mp3",
                &b"\x00\x01\x02"[..],
                None,
                None,
                ("audio/mpeg", "mp3"),
            ),
            (
                "unknown request defaults to mp3",
                &b""[..],
                None,
                Some("nonsense"),
                ("audio/mpeg", "mp3"),
            ),
        ] {
            assert_eq!(container_for(bytes, declared, requested), want, "{case}");
        }
    }

    #[test]
    fn looks_like_mpeg_frame_rejects_reserved_header_fields() {
        for (case, bytes, want) in [
            ("valid frame", &b"\xFF\xFB\x90\x00"[..], true),
            ("reserved version", &b"\xFF\xE8\x90\x00"[..], false),
            ("reserved layer", &b"\xFF\xF9\x90\x00"[..], false),
            ("invalid bitrate", &b"\xFF\xFB\xF0\x00"[..], false),
            ("reserved rate", &b"\xFF\xFB\x9C\x00"[..], false),
            ("too short", &b"\xFF\xFB"[..], false),
        ] {
            assert_eq!(looks_like_mpeg_frame(bytes), want, "{case}");
        }
    }
}
