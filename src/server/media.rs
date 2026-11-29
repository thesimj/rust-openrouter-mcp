use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};

use rmcp::ErrorData;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::openrouter::{FilePart, InputAudio, VideoUrl};
use crate::server::result::invalid_params_from;
use crate::server::schema::{AtLeastOneOf, scalarize_nullable};

pub(crate) const MAX_MEDIA_BYTES: usize = crate::resources::MAX_IMAGE_BYTES;

const REMOTE_FETCH_TIMEOUT_SECS: u64 = 30;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputKind {
    Image,
    File,
    Audio,
    Video,
}

impl InputKind {
    pub(crate) fn noun(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::File => "file",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    fn sources(self) -> &'static str {
        match self {
            Self::Audio => "path or base64",
            _ => "path, url, or base64",
        }
    }
}

#[derive(Debug)]
pub(crate) enum Resolved {
    Path(PathBuf),
    Bytes(MediaBytes),
}

#[derive(Debug)]
pub(crate) struct MediaBytes {
    pub bytes: Vec<u8>,
    pub name: String,
    pub declared_mime: Option<String>,
}

fn present(s: Option<&str>) -> Option<&str> {
    s.map(str::trim).filter(|s| !s.is_empty())
}

pub(crate) fn check_exactly_one(
    kind: InputKind,
    path: Option<&str>,
    url: Option<&str>,
    base64: Option<&str>,
) -> Result<(), ErrorData> {
    let count = [path, url, base64]
        .into_iter()
        .filter(|s| present(*s).is_some())
        .count();
    if count != 1 {
        return Err(ErrorData::invalid_params(
            format!(
                "each {} needs exactly one of: {}",
                kind.noun(),
                kind.sources()
            ),
            None,
        ));
    }
    Ok(())
}

pub(crate) async fn resolve_source(
    kind: InputKind,
    path: Option<String>,
    url: Option<String>,
    base64: Option<String>,
    limit: usize,
) -> Result<Resolved, ErrorData> {
    check_exactly_one(kind, path.as_deref(), url.as_deref(), base64.as_deref())?;
    if let Some(p) = path.filter(|s| !s.trim().is_empty()) {
        return Ok(Resolved::Path(PathBuf::from(p.trim())));
    }
    if let Some(b64) = base64.filter(|s| !s.trim().is_empty()) {
        let (declared_mime, bytes) = crate::resources::run_blocking(move || {
            decode_inline(kind, &b64, limit).map_err(|e| anyhow::anyhow!(e.message))
        })
        .await
        .map_err(|e| invalid_params_from(&e))?;
        return Ok(Resolved::Bytes(MediaBytes {
            bytes,
            name: "inline".to_string(),
            declared_mime,
        }));
    }
    let url = url.map(|u| u.trim().to_string()).unwrap_or_default();
    let bytes = fetch_url(kind, &url, limit).await?;
    Ok(Resolved::Bytes(MediaBytes {
        bytes,
        name: url,
        declared_mime: None,
    }))
}

pub(crate) async fn into_bytes(
    kind: InputKind,
    resolved: Resolved,
    limit: usize,
) -> Result<MediaBytes, ErrorData> {
    match resolved {
        Resolved::Bytes(b) => Ok(b),
        Resolved::Path(p) => {
            let name = file_name(&p);
            let bytes = crate::resources::run_blocking(move || {
                crate::resources::read_file_limited(&p, limit)
            })
            .await
            .map_err(|e| {
                ErrorData::invalid_params(
                    format!("could not read {} {name}: {e:#}", kind.noun()),
                    None,
                )
            })?;
            Ok(MediaBytes {
                bytes,
                name,
                declared_mime: None,
            })
        }
    }
}

pub(crate) fn passthrough_url(
    kind: InputKind,
    path: Option<&str>,
    url: Option<&str>,
    base64: Option<&str>,
) -> Result<Option<String>, ErrorData> {
    check_exactly_one(kind, path, url, base64)?;
    Ok(present(url).map(str::to_string))
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string_lossy().into_owned())
}

fn decode_inline(
    kind: InputKind,
    data: &str,
    limit: usize,
) -> Result<(Option<String>, Vec<u8>), ErrorData> {
    let data = data.trim();
    let too_large = || {
        ErrorData::invalid_params(
            format!(
                "inline {} exceeds {} MiB",
                kind.noun(),
                limit / (1024 * 1024)
            ),
            None,
        )
    };
    let payload = if data.starts_with("data:") {
        data.split_once(',').map(|(_, body)| body).unwrap_or(data)
    } else {
        data
    };
    let max_len = crate::base64_codec::max_base64_len(limit);
    if payload.len() > max_len && crate::base64_codec::compact_base64(payload).len() > max_len {
        return Err(too_large());
    }
    let (mime, bytes) = if data.starts_with("data:") {
        crate::base64_codec::parse_data_url(data)
            .map(|(mime, bytes)| ((!mime.is_empty()).then_some(mime), bytes))
            .map_err(|e| ErrorData::invalid_params(format!("invalid data URL: {e}"), None))
    } else {
        crate::base64_codec::decode_base64(data)
            .map(|bytes| (None, bytes))
            .map_err(|e| {
                ErrorData::invalid_params(
                    format!("invalid base64 {} data: {e:#}", kind.noun()),
                    None,
                )
            })
    }?;
    if bytes.len() > limit {
        return Err(too_large());
    }
    Ok((mime, bytes))
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let o = v4.octets();
            let cgnat_100_64_slash_10 = o[0] == 100 && (o[1] & 0xc0) == 64;
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_multicast()
                || o[0] == 0
                || o[0] >= 240
                || cgnat_100_64_slash_10
        }
        IpAddr::V6(v6) => {
            if let Some(v4) = embedded_ipv4(v6) {
                return is_blocked_ip(IpAddr::V4(v4));
            }
            let segments = v6.segments();
            let site_local_fec0_slash_10 = (segments[0] & 0xffc0) == 0xfec0;
            let documentation_2001_db8_slash_32 = segments[..2] == [0x2001, 0x0db8];
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || v6.is_unique_local()
                || v6.is_unicast_link_local()
                || site_local_fec0_slash_10
                || documentation_2001_db8_slash_32
        }
    }
}

fn embedded_ipv4(v6: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(v4) = v6.to_ipv4_mapped() {
        return Some(v4);
    }
    let [.., a, b, c, d] = v6.octets();
    match v6.segments() {
        [0, 0, 0, 0, 0, 0, high, low] if high != 0 || low > 1 => Some(Ipv4Addr::new(a, b, c, d)),
        [0x64, 0xff9b, 0, 0, 0, 0, _, _] => Some(Ipv4Addr::new(a, b, c, d)),
        [0x2002, high, low, ..] => {
            let [a, b] = high.to_be_bytes();
            let [c, d] = low.to_be_bytes();
            Some(Ipv4Addr::new(a, b, c, d))
        }
        _ => None,
    }
}

/// Uses its own client, never the OpenRouter one: the API key must not reach a caller-supplied URL.
async fn fetch_url(kind: InputKind, url: &str, limit: usize) -> Result<Vec<u8>, ErrorData> {
    let noun = kind.noun();
    let limit = limit as u64;
    let invalid = |msg: String| ErrorData::invalid_params(msg, None);

    let parsed =
        reqwest::Url::parse(url).map_err(|e| invalid(format!("invalid {noun} url: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(invalid(format!("{noun} url must be http(s): {url}")));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| invalid(format!("{noun} url has no host")))?
        .to_string();
    let host = host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string();
    let port = parsed.port_or_known_default().unwrap_or(443);
    let deadline =
        tokio::time::Instant::now() + std::time::Duration::from_secs(REMOTE_FETCH_TIMEOUT_SECS);

    let lookup = host.clone();
    let addrs: Vec<SocketAddr> = tokio::time::timeout_at(
        deadline,
        tokio::task::spawn_blocking(move || {
            (lookup.as_str(), port)
                .to_socket_addrs()
                .map(Iterator::collect::<Vec<_>>)
        }),
    )
    .await
    .map_err(|_| invalid(format!("{noun} URL DNS lookup timed out")))?
    .map_err(|e| ErrorData::internal_error(format!("{noun} URL DNS lookup failed: {e}"), None))?
    .map_err(|e| invalid(format!("could not resolve {noun} url host: {e}")))?;

    if addrs.is_empty() {
        return Err(invalid(format!("{noun} url host did not resolve")));
    }
    if addrs.iter().any(|a| is_blocked_ip(a.ip())) {
        return Err(invalid(format!(
            "{noun} url resolves to a private/loopback/link-local address; refused"
        )));
    }

    let client = reqwest::Client::builder()
        .no_proxy()
        .tls_backend_rustls()
        .redirect(reqwest::redirect::Policy::none())
        .resolve(&host, addrs[0])
        .timeout(deadline.saturating_duration_since(tokio::time::Instant::now()))
        .no_gzip()
        .build()
        .map_err(|e| ErrorData::internal_error(format!("http client build failed: {e}"), None))?;

    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| invalid(format!("could not fetch {noun} url: {e}")))?;
    if resp.status().is_redirection() {
        return Err(invalid(format!(
            "{noun} url returned a redirect; refused (SSRF guard)"
        )));
    }
    let mut resp = resp
        .error_for_status()
        .map_err(|e| invalid(format!("{noun} url returned an error: {e}")))?;
    let content_length = resp.content_length();
    if let Some(length) = content_length
        && length > limit
    {
        return Err(invalid(format!(
            "{noun} url body is too large ({length} bytes; maximum is {limit})"
        )));
    }

    let capacity = content_length.unwrap_or(0).min(limit) as usize;
    let mut bytes = Vec::with_capacity(capacity);
    while let Some(chunk) = resp.chunk().await.map_err(|e| {
        ErrorData::internal_error(format!("could not read {noun} url body: {e}"), None)
    })? {
        let next_len = bytes.len().saturating_add(chunk.len());
        if next_len as u64 > limit {
            return Err(invalid(format!(
                "{noun} url body exceeds the {limit}-byte maximum"
            )));
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

pub(crate) fn check_count(kind: InputKind, len: usize) -> Result<(), ErrorData> {
    let max = crate::resources::MAX_INPUTS_PER_LIST;
    if len > max {
        return Err(ErrorData::invalid_params(
            format!("at most {max} {} inputs are supported", kind.noun()),
            None,
        ));
    }
    Ok(())
}

/// Exactly one of path, url, base64; max 20 MiB.
#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = AtLeastOneOf(&["path", "url", "base64"]))]
pub(crate) struct FileInput {
    #[serde(default)]
    pub path: Option<String>,
    /// http(s) URL.
    #[serde(default)]
    pub url: Option<String>,
    /// Data URL or raw base64; needs filename.
    #[serde(default)]
    pub base64: Option<String>,
    /// Name with extension (tells the parser the type); defaults to the path or URL name.
    #[serde(default)]
    pub filename: Option<String>,
}

/// Exactly one of path, base64.
#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = AtLeastOneOf(&["path", "base64"]))]
pub(crate) struct AudioInput {
    /// wav, mp3, flac, m4a, ogg, webm, aac, or aiff file.
    #[serde(default)]
    pub path: Option<String>,
    /// Data URL or raw base64; in chat_completion raw base64 needs format.
    #[serde(default)]
    pub base64: Option<String>,
    /// wav, mp3, flac, m4a, ogg, webm, aac, aiff, pcm16, or pcm24; inferred from the extension or data URL.
    #[serde(default)]
    pub format: Option<String>,
}

impl AudioInput {
    pub(crate) fn is_empty(&self) -> bool {
        [&self.path, &self.base64, &self.format]
            .into_iter()
            .all(|f| present(f.as_deref()).is_none())
    }
}

/// Exactly one of url, path, base64; path and base64 max 20 MiB.
#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
#[schemars(transform = AtLeastOneOf(&["url", "path", "base64"]))]
pub(crate) struct VideoInput {
    /// http(s) URL (YouTube where the provider accepts it), fetched by the provider.
    #[serde(default)]
    pub url: Option<String>,
    /// mp4, webm, mov, or mkv file.
    #[serde(default)]
    pub path: Option<String>,
    /// Data URL or raw base64.
    #[serde(default)]
    pub base64: Option<String>,
    /// "agentic" or "static"; Gemini only, other providers ignore it.
    #[serde(default)]
    pub processing: Option<String>,
}

pub(crate) fn check_file_input(f: &FileInput) -> Result<(), ErrorData> {
    check_exactly_one(
        InputKind::File,
        f.path.as_deref(),
        f.url.as_deref(),
        f.base64.as_deref(),
    )
}

pub(crate) fn check_audio_input(a: &AudioInput) -> Result<(), ErrorData> {
    check_exactly_one(
        InputKind::Audio,
        a.path.as_deref(),
        None,
        a.base64.as_deref(),
    )
}

pub(crate) fn check_video_input(v: &VideoInput) -> Result<(), ErrorData> {
    check_exactly_one(
        InputKind::Video,
        v.path.as_deref(),
        v.url.as_deref(),
        v.base64.as_deref(),
    )
}

fn file_mime(bytes: &[u8], filename: &str, declared: Option<&str>) -> String {
    if bytes.starts_with(b"%PDF") {
        return "application/pdf".to_string();
    }
    if let Some(m) = crate::image_io::sniff_mime(bytes) {
        return m.to_string();
    }
    if let Some(d) = present(declared) {
        return d.to_ascii_lowercase();
    }
    let ext = Path::new(filename)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "md" => "text/markdown",
        "csv" => "text/csv",
        "json" => "application/json",
        "html" | "htm" => "text/html",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        _ => "application/octet-stream",
    }
    .to_string()
}

fn video_mime(bytes: &[u8], name: &str, declared: Option<&str>) -> String {
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return if bytes[8..].starts_with(b"qt") {
            "video/quicktime"
        } else {
            "video/mp4"
        }
        .to_string();
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        let ext = Path::new(name)
            .extension()
            .map(|e| e.to_string_lossy().to_ascii_lowercase());
        return if ext.as_deref() == Some("mkv") {
            "video/x-matroska"
        } else {
            "video/webm"
        }
        .to_string();
    }
    if let Some(d) = present(declared) {
        return d.to_ascii_lowercase();
    }
    let ext = Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "webm" => "video/webm",
        "mov" => "video/quicktime",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "mpeg" | "mpg" => "video/mpeg",
        _ => "video/mp4",
    }
    .to_string()
}

fn audio_mime(bytes: &[u8], name: &str, declared: Option<&str>) -> String {
    if let Some((mime, _)) = crate::audio_container::sniff(bytes) {
        return mime.to_string();
    }
    if crate::audio_container::looks_like_mpeg_frame(bytes) {
        return "audio/mpeg".to_string();
    }
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
        return "audio/mp4".to_string();
    }
    if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        return "audio/webm".to_string();
    }
    if let Some(d) = present(declared) {
        return d.to_ascii_lowercase();
    }
    let ext = Path::new(name)
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "wav" => "audio/wav",
        "flac" => "audio/flac",
        "m4a" => "audio/mp4",
        "ogg" => "audio/ogg",
        "aac" => "audio/aac",
        "webm" | "weba" => "audio/webm",
        _ => "audio/mpeg",
    }
    .to_string()
}

pub(crate) async fn resolve_media_reference(
    kind: InputKind,
    source: &str,
) -> Result<String, ErrorData> {
    let source = source.trim();
    if source.is_empty() {
        return Err(ErrorData::invalid_params(
            format!("a {} reference is blank", kind.noun()),
            None,
        ));
    }
    let starts_with = |prefix: &str| starts_with_ignore_case(source, prefix);
    if starts_with("http://") || starts_with("https://") {
        return Ok(source.to_string());
    }
    let (path, base64) = if starts_with("data:") {
        (None, Some(source.to_string()))
    } else {
        (Some(source.to_string()), None)
    };
    let resolved = resolve_source(kind, path, None, base64, MAX_MEDIA_BYTES).await?;
    let media = into_bytes(kind, resolved, MAX_MEDIA_BYTES).await?;
    if media.bytes.is_empty() {
        return Err(ErrorData::invalid_params(
            format!("{} reference {} is empty", kind.noun(), media.name),
            None,
        ));
    }
    let declared = media.declared_mime.as_deref();
    let mime = match kind {
        InputKind::Audio => audio_mime(&media.bytes, &media.name, declared),
        _ => video_mime(&media.bytes, &media.name, declared),
    };
    Ok(crate::base64_codec::data_url(&media.bytes, &mime))
}

fn starts_with_ignore_case(source: &str, prefix: &str) -> bool {
    source
        .get(..prefix.len())
        .is_some_and(|head| head.eq_ignore_ascii_case(prefix))
}

pub(crate) fn reference_label(source: &str) -> std::borrow::Cow<'_, str> {
    const MAX_MIME_CHARS: usize = 64;
    let source = source.trim();
    if !starts_with_ignore_case(source, "data:") {
        return source.into();
    }
    let header: String = source["data:".len()..]
        .chars()
        .take_while(|c| !matches!(c, ';' | ','))
        .take(MAX_MIME_CHARS)
        .collect();
    format!("inline data URL ({header})").into()
}

fn implied_filename(name: &str) -> Option<String> {
    let trimmed = name.split(['?', '#']).next().unwrap_or(name);
    let last = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed).trim();
    (!last.is_empty() && last != "inline").then(|| last.to_string())
}

async fn resolve_file_input(f: FileInput) -> Result<FilePart, ErrorData> {
    let filename = present(f.filename.as_deref()).map(str::to_string);
    let resolved =
        resolve_source(InputKind::File, f.path, f.url, f.base64, MAX_MEDIA_BYTES).await?;
    let media = into_bytes(InputKind::File, resolved, MAX_MEDIA_BYTES).await?;
    let filename = filename
        .or_else(|| implied_filename(&media.name))
        .ok_or_else(|| {
            ErrorData::invalid_params(
                "files[].filename is required with base64 input (e.g. \"report.pdf\")",
                None,
            )
        })?;
    let mime = file_mime(&media.bytes, &filename, media.declared_mime.as_deref());
    Ok(FilePart {
        filename,
        file_data: crate::base64_codec::data_url(&media.bytes, &mime),
    })
}

pub(crate) async fn resolve_file_inputs(files: Vec<FileInput>) -> Result<Vec<FilePart>, ErrorData> {
    check_count(InputKind::File, files.len())?;
    let mut out = Vec::with_capacity(files.len());
    for f in files {
        out.push(resolve_file_input(f).await?);
    }
    Ok(out)
}

pub(crate) async fn load_audio_input(a: AudioInput) -> Result<(String, Option<String>), ErrorData> {
    check_audio_input(&a)?;
    let invalid = |e: anyhow::Error| invalid_params_from(&e);
    let format = present(a.format.as_deref()).map(str::to_string);
    if let Some(p) = present(a.path.as_deref()) {
        let (data, format) = crate::audio_gen::read_audio_file(Path::new(p), format.as_deref())
            .await
            .map_err(invalid)?;
        return Ok((data, Some(format)));
    }
    let b64 = a.base64.unwrap_or_default();
    let b64 = b64.trim();
    if !b64.starts_with("data:") {
        return Ok((b64.to_string(), format));
    }
    let (mime, data) = crate::base64_codec::split_data_url(b64).map_err(invalid)?;
    let from_url = mime.rsplit('/').next().map(str::to_string);
    Ok((data.trim().to_string(), format.or(from_url)))
}

pub(crate) async fn resolve_audio_input(
    a: AudioInput,
    format_needed: &str,
) -> Result<InputAudio, ErrorData> {
    let (data, format) = load_audio_input(a).await?;
    let format = format.ok_or_else(|| {
        ErrorData::invalid_params(
            format!(
                "{format_needed} ({})",
                crate::audio_gen::INPUT_AUDIO_FORMATS.join(", ")
            ),
            None,
        )
    })?;
    let (data, format) = crate::resources::run_blocking(move || {
        crate::audio_gen::validate_inline_audio(&data, &format)
    })
    .await
    .map_err(|e| invalid_params_from(&e))?;
    Ok(InputAudio { data, format })
}

pub(crate) async fn resolve_audio_inputs(
    audio: Vec<AudioInput>,
) -> Result<Vec<InputAudio>, ErrorData> {
    check_count(InputKind::Audio, audio.len())?;
    let mut out = Vec::with_capacity(audio.len());
    for a in audio {
        out.push(resolve_audio_input(a, "audio[].format is required with raw base64").await?);
    }
    Ok(out)
}

async fn resolve_video_input(v: VideoInput) -> Result<VideoUrl, ErrorData> {
    let processing = present(v.processing.as_deref()).map(str::to_string);
    let kind = InputKind::Video;
    if let Some(url) = passthrough_url(
        kind,
        v.path.as_deref(),
        v.url.as_deref(),
        v.base64.as_deref(),
    )? {
        return Ok(VideoUrl { url, processing });
    }
    let resolved = resolve_source(kind, v.path, None, v.base64, MAX_MEDIA_BYTES).await?;
    let media = into_bytes(kind, resolved, MAX_MEDIA_BYTES).await?;
    let mime = video_mime(&media.bytes, &media.name, media.declared_mime.as_deref());
    let url = crate::base64_codec::data_url(&media.bytes, &mime);
    Ok(VideoUrl { url, processing })
}

pub(crate) async fn resolve_video_inputs(
    videos: Vec<VideoInput>,
) -> Result<Vec<VideoUrl>, ErrorData> {
    check_count(InputKind::Video, videos.len())?;
    let mut out = Vec::with_capacity(videos.len());
    for v in videos {
        out.push(resolve_video_input(v).await?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::valid_png_b64;
    use base64::Engine;
    use rmcp::handler::server::common::schema_for_type;
    use serde_json::json;

    fn b64(bytes: &[u8]) -> String {
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    async fn image_source(
        path: Option<&str>,
        url: Option<&str>,
        base64: Option<&str>,
    ) -> Result<Resolved, ErrorData> {
        resolve_source(
            InputKind::Image,
            path.map(str::to_string),
            url.map(str::to_string),
            base64.map(str::to_string),
            crate::resources::MAX_IMAGE_BYTES,
        )
        .await
    }

    #[tokio::test]
    async fn resolve_source_decodes_inline_base64_and_data_urls() {
        match image_source(None, None, Some(&valid_png_b64()))
            .await
            .unwrap()
        {
            Resolved::Bytes(m) => {
                assert!(!m.bytes.is_empty());
                assert_eq!(m.name, "inline");
                assert_eq!(m.declared_mime, None);
            }
            other => panic!("expected inline bytes from base64, got {other:?}"),
        }
        let data_url = format!("data:image/png;base64,{}", valid_png_b64());
        match image_source(None, None, Some(&data_url)).await.unwrap() {
            Resolved::Bytes(m) => assert_eq!(m.declared_mime.as_deref(), Some("image/png")),
            other => panic!("expected inline bytes from data URL, got {other:?}"),
        }
        for (case, raw) in [
            ("unpadded", "QUJDRA"),
            ("wrapped", "QUJD\nRA=="),
            ("padded with spaces", " QUJDRA== "),
        ] {
            match image_source(None, None, Some(raw)).await {
                Ok(Resolved::Bytes(m)) => assert_eq!(m.bytes, b"ABCD", "{case}"),
                other => panic!("{case}: expected inline bytes, got {other:?}"),
            }
        }
    }

    #[tokio::test]
    async fn resolve_source_keeps_paths_and_rejects_invalid_or_private_sources() {
        assert!(matches!(
            image_source(Some("/tmp/a.png"), None, None).await.unwrap(),
            Resolved::Path(_)
        ));

        let big = "A".repeat(crate::resources::MAX_IMAGE_BYTES.div_ceil(3) * 4 + 8);
        type Case<'a> = (
            &'a str,
            Option<&'a str>,
            Option<&'a str>,
            Option<&'a str>,
            &'a [&'a str],
        );
        let cases: [Case; 7] = [
            ("no source", None, None, None, &["exactly one of", "image"]),
            (
                "path and base64",
                Some("/tmp/a.png"),
                None,
                Some("x"),
                &["exactly one of"],
            ),
            (
                "file scheme url",
                None,
                Some("file:///etc/passwd"),
                None,
                &["http"],
            ),
            ("invalid base64", None, None, Some("!!!"), &["base64"]),
            ("oversized base64", None, None, Some(&big), &["exceeds"]),
            (
                "loopback url",
                None,
                Some("http://127.0.0.1:9/pic.png"),
                None,
                &["private/loopback"],
            ),
            (
                "metadata url",
                None,
                Some("http://169.254.169.254/latest"),
                None,
                &["private/loopback"],
            ),
        ];
        for (case, path, url, base64, wants) in cases {
            let err = image_source(path, url, base64).await.unwrap_err();
            for want in wants {
                assert!(err.message.contains(want), "{case}: {}", err.message);
            }
        }

        let err = resolve_file_inputs(vec![FileInput {
            url: Some("http://127.0.0.1:9/doc.pdf".into()),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("file url"), "{}", err.message);

        let err = check_exactly_one(InputKind::Audio, None, None, None).unwrap_err();
        assert_eq!(
            err.message,
            "each audio needs exactly one of: path or base64"
        );
        assert!(check_exactly_one(InputKind::File, Some(" a.pdf "), None, Some("  ")).is_ok());
    }

    #[test]
    fn is_blocked_ip_blocks_internal_ranges_and_allows_public() {
        for (addr, blocked) in [
            ("127.0.0.1", true),
            ("10.0.0.5", true),
            ("192.168.1.1", true),
            ("172.16.0.1", true),
            ("169.254.169.254", true),
            ("100.64.0.1", true),
            ("::1", true),
            ("::127.0.0.1", true),
            ("64:ff9b::10.0.0.1", true),
            ("64:ff9b::169.254.169.254", true),
            ("2002:c0a8:101::1", true),
            ("2001:db8::1", true),
            ("fec0::1", true),
            ("::", true),
            ("8.8.8.8", false),
            ("1.1.1.1", false),
            ("64:ff9b::8.8.8.8", false),
            ("2002:0808:0808::1", false),
            ("2606:4700:4700::1111", false),
        ] {
            let ip: IpAddr = addr.parse().unwrap();
            assert_eq!(is_blocked_ip(ip), blocked, "{addr}");
        }
    }

    #[tokio::test]
    async fn file_inputs_become_data_urls_with_sniffed_mime_and_filename() {
        let parts = resolve_file_inputs(vec![FileInput {
            base64: Some(b64(b"%PDF-1.7 hello")),
            filename: Some(" report.pdf ".into()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert_eq!(parts[0].filename, "report.pdf");
        assert!(
            parts[0]
                .file_data
                .starts_with("data:application/pdf;base64,"),
            "{}",
            parts[0].file_data
        );

        let dir = std::env::temp_dir().join("openrouter-mcp-media-file");
        std::fs::create_dir_all(&dir).unwrap();
        let png_path = dir.join("picture.bin");
        std::fs::write(
            &png_path,
            base64::engine::general_purpose::STANDARD
                .decode(valid_png_b64())
                .unwrap(),
        )
        .unwrap();
        let parts = resolve_file_inputs(vec![FileInput {
            path: Some(png_path.to_string_lossy().into_owned()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert_eq!(parts[0].filename, "picture.bin");
        assert!(parts[0].file_data.starts_with("data:image/png;base64,"));

        let parts = resolve_file_inputs(vec![
            FileInput {
                base64: Some(format!("data:text/csv;base64,{}", b64(b"a,b"))),
                filename: Some("t.txt".into()),
                ..Default::default()
            },
            FileInput {
                base64: Some(b64(b"# notes")),
                filename: Some("notes.md".into()),
                ..Default::default()
            },
            FileInput {
                base64: Some(b64(b"???")),
                filename: Some("blob".into()),
                ..Default::default()
            },
        ])
        .await
        .unwrap();
        assert!(parts[0].file_data.starts_with("data:text/csv;"));
        assert!(parts[1].file_data.starts_with("data:text/markdown;"));
        assert!(
            parts[2]
                .file_data
                .starts_with("data:application/octet-stream;")
        );

        let err = resolve_file_inputs(vec![FileInput {
            base64: Some(b64(b"%PDF-1.7")),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("filename"), "{}", err.message);

        let err = resolve_file_inputs(vec![FileInput {
            path: Some(dir.join("nope.pdf").to_string_lossy().into_owned()),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("nope.pdf"), "{}", err.message);
    }

    #[tokio::test]
    async fn audio_inputs_yield_base64_and_take_the_format_from_argument_extension_or_data_url() {
        let parts = resolve_audio_inputs(vec![AudioInput {
            base64: Some("data:audio/mp3;base64,QUJD".into()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert_eq!(parts[0].data, "QUJD");
        assert_eq!(parts[0].format, "mp3");

        let err = resolve_audio_inputs(vec![AudioInput {
            base64: Some("QUJD".into()),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("format"), "{}", err.message);
        let err = resolve_audio_inputs(vec![AudioInput {
            base64: Some("QUJD".into()),
            format: Some("midi".into()),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("unsupported"), "{}", err.message);

        let dir = std::env::temp_dir().join("openrouter-mcp-media-audio");
        std::fs::create_dir_all(&dir).unwrap();
        let wav = dir.join("clip.wav");
        std::fs::write(&wav, b"RIFF....WAVE").unwrap();
        let parts = resolve_audio_inputs(vec![AudioInput {
            path: Some(wav.to_string_lossy().into_owned()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert_eq!(parts[0].format, "wav");
        assert_eq!(parts[0].data, b64(b"RIFF....WAVE"));

        let err = resolve_audio_inputs(vec![AudioInput {
            path: Some("a.wav".into()),
            base64: Some("QUJD".into()),
            ..Default::default()
        }])
        .await
        .unwrap_err();
        assert!(err.message.contains("path or base64"), "{}", err.message);

        assert!(AudioInput::default().is_empty());
        assert!(
            !AudioInput {
                format: Some("wav".into()),
                ..Default::default()
            }
            .is_empty(),
            "a lone format is a malformed reference, not an absent one"
        );

        let (data, format) = load_audio_input(AudioInput {
            base64: Some(" QUJD ".into()),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!((data.as_str(), format), ("QUJD", None));

        let (data, format) = load_audio_input(AudioInput {
            base64: Some("data:audio/mp3;base64,QUJD".into()),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!((data.as_str(), format.as_deref()), ("QUJD", Some("mp3")));
        let (_, format) = load_audio_input(AudioInput {
            base64: Some("data:audio/mp3;base64,QUJD".into()),
            format: Some("wav".into()),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!(format.as_deref(), Some("wav"));

        let flac = dir.join("ref.flac");
        std::fs::write(&flac, b"ABC").unwrap();
        let (data, format) = load_audio_input(AudioInput {
            path: Some(flac.to_string_lossy().into_owned()),
            ..Default::default()
        })
        .await
        .unwrap();
        assert_eq!((data.as_str(), format.as_deref()), ("QUJD", Some("flac")));
        let err = load_audio_input(AudioInput {
            path: Some(dir.join("notes.txt").to_string_lossy().into_owned()),
            ..Default::default()
        })
        .await
        .unwrap_err();
        assert!(err.message.contains("could not infer"), "{}", err.message);
    }

    #[tokio::test]
    async fn video_inputs_pass_urls_through_and_inline_local_bytes() {
        let parts = resolve_video_inputs(vec![VideoInput {
            url: Some(" https://www.youtube.com/watch?v=abc ".into()),
            processing: Some("agentic".into()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert_eq!(parts[0].url, "https://www.youtube.com/watch?v=abc");
        assert_eq!(parts[0].processing.as_deref(), Some("agentic"));

        let mp4 = [&[0, 0, 0, 0x18][..], b"ftypisom", &[0; 8]].concat();
        let webm = [&[0x1A, 0x45, 0xDF, 0xA3][..], &[0; 8]].concat();
        let parts = resolve_video_inputs(vec![
            VideoInput {
                base64: Some(b64(&mp4)),
                ..Default::default()
            },
            VideoInput {
                base64: Some(b64(&webm)),
                ..Default::default()
            },
        ])
        .await
        .unwrap();
        assert!(
            parts[0].url.starts_with("data:video/mp4;base64,"),
            "{}",
            parts[0].url
        );
        assert!(
            parts[1].url.starts_with("data:video/webm;base64,"),
            "{}",
            parts[1].url
        );
        assert_eq!(parts[0].processing, None);

        let dir = std::env::temp_dir().join("openrouter-mcp-media-video");
        std::fs::create_dir_all(&dir).unwrap();
        let mov = dir.join("clip.mov");
        std::fs::write(&mov, b"not really a movie").unwrap();
        let parts = resolve_video_inputs(vec![VideoInput {
            path: Some(mov.to_string_lossy().into_owned()),
            ..Default::default()
        }])
        .await
        .unwrap();
        assert!(
            parts[0].url.starts_with("data:video/quicktime;base64,"),
            "{}",
            parts[0].url
        );

        let many = (0..crate::resources::MAX_INPUTS_PER_LIST + 1)
            .map(|_| VideoInput {
                base64: Some("!!!".into()),
                ..Default::default()
            })
            .collect();
        let err = resolve_video_inputs(many).await.unwrap_err();
        assert!(err.message.contains("at most"), "{}", err.message);
    }

    #[tokio::test]
    async fn media_references_pass_urls_through_and_inline_local_and_data_sources() {
        for url in ["https://cdn/beat.mp3", "http://cdn/clip.mp4"] {
            assert_eq!(
                resolve_media_reference(InputKind::Audio, url)
                    .await
                    .unwrap(),
                url
            );
        }
        assert_eq!(
            resolve_media_reference(InputKind::Audio, "  https://cdn/x.mp3 ")
                .await
                .unwrap(),
            "https://cdn/x.mp3"
        );
        assert_eq!(
            resolve_media_reference(InputKind::Audio, "data:audio/wav;base64,AAAA")
                .await
                .unwrap(),
            "data:audio/wav;base64,AAAA"
        );

        let dir = std::env::temp_dir().join("openrouter-mcp-media-reference");
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            p.to_string_lossy().into_owned()
        };
        for (kind, name, expected) in [
            (InputKind::Audio, "beat.MP3", "data:audio/mpeg;base64,QUJD"),
            (
                InputKind::Audio,
                "voice.webm",
                "data:audio/webm;base64,QUJD",
            ),
            (
                InputKind::Video,
                "ref.mov",
                "data:video/quicktime;base64,QUJD",
            ),
            (
                InputKind::Video,
                "ref.mkv",
                "data:video/x-matroska;base64,QUJD",
            ),
        ] {
            let path = write(name, b"ABC");
            assert_eq!(
                resolve_media_reference(kind, &path).await.unwrap(),
                expected,
                "{name}"
            );
        }
        let wav = write("sample.bin", b"RIFF\x10\x00\x00\x00WAVEfmt ");
        assert!(
            resolve_media_reference(InputKind::Audio, &wav)
                .await
                .unwrap()
                .starts_with("data:audio/wav;base64,"),
        );

        assert!(
            resolve_media_reference(InputKind::Audio, "   ")
                .await
                .is_err()
        );
        let missing = dir.join("missing.mp4");
        assert!(
            resolve_media_reference(InputKind::Video, &missing.to_string_lossy())
                .await
                .is_err()
        );
        let empty = write("empty.mp3", b"");
        let err = resolve_media_reference(InputKind::Audio, &empty)
            .await
            .unwrap_err();
        assert!(err.message.contains("empty"), "{}", err.message);
        let huge = format!(
            "data:video/mp4;base64,{}",
            "A".repeat(MAX_MEDIA_BYTES.div_ceil(3) * 4 + 4)
        );
        let err = resolve_media_reference(InputKind::Video, &huge)
            .await
            .unwrap_err();
        assert!(err.message.contains("exceeds"), "{}", err.message);
    }

    #[test]
    fn nested_inputs_encode_at_least_one_source_as_anyof_required_branches() {
        let branches = |sources: &[&str]| {
            serde_json::Value::Array(
                sources
                    .iter()
                    .map(|s| json!({ "type": "object", "required": [s] }))
                    .collect(),
            )
        };
        for (case, schema, sources, extra) in [
            (
                "ImageInput",
                schema_for_type::<crate::server::image::ImageInput>(),
                &["path", "url", "base64"][..],
                None,
            ),
            (
                "FileInput",
                schema_for_type::<FileInput>(),
                &["path", "url", "base64"][..],
                Some("filename"),
            ),
            (
                "AudioInput",
                schema_for_type::<AudioInput>(),
                &["path", "base64"][..],
                Some("format"),
            ),
            (
                "VideoInput",
                schema_for_type::<VideoInput>(),
                &["url", "path", "base64"][..],
                Some("processing"),
            ),
        ] {
            assert_eq!(
                schema.get("anyOf").cloned(),
                Some(branches(sources)),
                "{case}"
            );
            if let Some(field) = extra {
                assert_eq!(schema["properties"][field]["type"], "string", "{case}");
            }
        }
    }
}
