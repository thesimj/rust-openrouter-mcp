use base64::Engine;
use rmcp::{
    ErrorData, RoleServer,
    model::{CallToolResult, ContentBlock, Resource},
    service::RequestContext,
};
use serde_json::json;

use crate::stats::UsageStats;
use crate::tasks::{JobReservation, Status, TaskKind, TaskSnapshot};

use super::OpenRouterServer;

pub(crate) const DEFAULT_WAIT_SECONDS: u64 = 10;

pub(crate) const DEFAULT_VIDEO_WAIT_SECONDS: u64 = 20;

const MAX_WAIT_SECONDS: u64 = 60;

pub(crate) fn resolve_wait_seconds(requested: Option<u64>, default: u64) -> u64 {
    requested.unwrap_or(default).clamp(1, MAX_WAIT_SECONDS)
}

const PREVIEW_MAX_SIDE: u32 = 1568;

const MAX_INLINE_PREVIEWS: usize = 4;

const MAX_PREVIEW_SOURCE_BYTES: usize = 64 * 1024 * 1024;

const MAX_CONCURRENT_PREVIEWS: usize = 4;

const MAX_INLINE_MEDIA: usize = 4;

pub(crate) const MAX_INLINE_AUDIO_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn json_text_result(value: &serde_json::Value) -> Result<CallToolResult, ErrorData> {
    let body = serde_json::to_string_pretty(value)
        .map_err(|e| ErrorData::internal_error(e.to_string(), None))?;
    Ok(CallToolResult::success(vec![ContentBlock::text(body)]))
}

pub(crate) fn internal_error_from(e: &anyhow::Error) -> ErrorData {
    ErrorData::internal_error(format!("{e:#}"), None)
}

pub(crate) fn invalid_params_from(e: &anyhow::Error) -> ErrorData {
    ErrorData::invalid_params(format!("{e:#}"), None)
}

impl OpenRouterServer {
    pub(crate) async fn finish_text_call<T>(
        &self,
        model: &str,
        outcome: anyhow::Result<T>,
        cost: impl FnOnce(&T) -> Option<f64>,
        render: impl FnOnce(T) -> Result<CallToolResult, ErrorData>,
    ) -> Result<CallToolResult, ErrorData> {
        match outcome {
            Ok(result) => {
                self.stats.record_text(model, cost(&result));
                render(result)
            }
            Err(e) => {
                self.stats.record_text_failure(model, &e);
                Err(internal_error_from(&e))
            }
        }
    }
}

pub(crate) fn attach_warnings_errors(
    v: &mut serde_json::Value,
    warnings: &[String],
    errors: &[String],
) {
    if !warnings.is_empty() {
        v["warnings"] = json!(warnings);
    }
    if !errors.is_empty() {
        v["errors"] = json!(errors);
    }
}

fn envelope_image_paths(env: &serde_json::Value) -> Vec<String> {
    env.get("images")
        .and_then(|v| v.as_array())
        .map(|images| {
            images
                .iter()
                .filter_map(|img| img.get("path").and_then(|p| p.as_str()))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn envelope_video_paths(env: &serde_json::Value) -> Vec<(String, String)> {
    env.get("videos")
        .and_then(|v| v.as_array())
        .map(|videos| {
            videos
                .iter()
                .filter_map(|v| {
                    Some((
                        v.get("path")?.as_str()?.to_string(),
                        v.get("mime")
                            .and_then(|m| m.as_str())
                            .unwrap_or("video/mp4")
                            .to_string(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

fn video_resource_link_blocks(paths: &[(String, String)]) -> Vec<ContentBlock> {
    paths
        .iter()
        .take(MAX_INLINE_MEDIA)
        .filter_map(|(path, mime)| {
            let absolute = std::path::absolute(path).ok()?;
            let uri = reqwest::Url::from_file_path(&absolute).ok()?;
            let name = absolute.file_name()?.to_string_lossy().into_owned();
            let mut resource = Resource::new(uri.to_string(), name).with_mime_type(mime.clone());
            if let Ok(meta) = std::fs::metadata(&absolute) {
                resource = resource.with_size(meta.len());
            }
            Some(ContentBlock::resource_link(resource))
        })
        .collect()
}

fn is_png_within_bound(bytes: &[u8], max_side: u32) -> bool {
    crate::image_io::sniff_mime(bytes) == Some("image/png")
        && crate::image_io::decode_dimensions(bytes)
            .map(|(w, h)| w <= max_side && h <= max_side)
            .unwrap_or(false)
}

fn encode_preview_blocks(paths: &[String]) -> Vec<ContentBlock> {
    paths
        .iter()
        .take(MAX_INLINE_PREVIEWS)
        .filter_map(|path| {
            let bytes = crate::resources::read_file_limited(
                std::path::Path::new(path),
                MAX_PREVIEW_SOURCE_BYTES,
            )
            .ok()?;
            let png = if is_png_within_bound(&bytes, PREVIEW_MAX_SIDE) {
                bytes
            } else {
                crate::image_io::normalize_to_png(&bytes, PREVIEW_MAX_SIDE).ok()?
            };
            let b64 = base64::engine::general_purpose::STANDARD.encode(png);
            Some(ContentBlock::image(b64, "image/png".to_string()))
        })
        .collect()
}

pub(crate) fn client_wants_inline_previews(ctx: &RequestContext<RoleServer>) -> bool {
    match std::env::var("OPENROUTER_MCP_IMAGE_PREVIEWS")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("always") => return true,
        Some("never") => return false,
        _ => {}
    }
    let client = ctx
        .peer
        .peer_info()
        .map(|info| info.client_info.name.to_ascii_lowercase())
        .unwrap_or_default();
    !client.contains("claude-code")
}

pub(crate) async fn job_call_result(
    task_id: &str,
    snap: &TaskSnapshot,
    inline_previews: bool,
) -> Result<CallToolResult, ErrorData> {
    let env = snapshot_to_envelope(task_id, snap);
    let mut result = json_text_result(&env)?;
    let blocks = &mut result.content;

    if inline_previews && matches!(snap.status, Status::Completed(_)) {
        static PREVIEW_CAPACITY: std::sync::OnceLock<tokio::sync::Semaphore> =
            std::sync::OnceLock::new();
        let Ok(_preview_permit) = PREVIEW_CAPACITY
            .get_or_init(|| tokio::sync::Semaphore::new(MAX_CONCURRENT_PREVIEWS))
            .try_acquire()
        else {
            blocks.push(ContentBlock::text(
                "Inline preview capacity reached; use the saved paths above.",
            ));
            return Ok(result);
        };
        match snap.kind {
            TaskKind::Video => {
                let paths = envelope_video_paths(&env);
                let links =
                    crate::resources::run_blocking(move || Ok(video_resource_link_blocks(&paths)))
                        .await
                        .map_err(|e| internal_error_from(&e))?;
                blocks.extend(links);
            }
            TaskKind::Image => {
                let paths = envelope_image_paths(&env);
                let total = paths.len();
                let previews =
                    crate::resources::run_blocking(move || Ok(encode_preview_blocks(&paths)))
                        .await
                        .map_err(|e| internal_error_from(&e))?;
                let shown = previews.len();
                blocks.extend(previews);
                if total > MAX_INLINE_PREVIEWS {
                    blocks.push(ContentBlock::text(format!(
                        "note: showing {shown} of {total} generated images inline (capped at \
                         {MAX_INLINE_PREVIEWS}); every image is saved to disk at the paths above."
                    )));
                }
            }
        }
    }
    Ok(result)
}

fn snapshot_to_envelope(task_id: &str, snap: &TaskSnapshot) -> serde_json::Value {
    let mut env = match &snap.status {
        Status::Completed(result) => result.clone(),
        Status::Failed(error) => json!({ "ok": false, "error": error }),
        Status::Pending => json!({
            "ok": true,
            "message": format!("still generating - call get_result with task_id \"{task_id}\""),
        }),
    };
    env["task_id"] = json!(task_id);
    env["status"] = json!(snap.status.name());
    env["kind"] = json!(snap.kind.as_str());
    env
}

pub(crate) type JobOutcome = Result<serde_json::Value, String>;

impl OpenRouterServer {
    /// The task can be evicted before the final snapshot: report pending, never panic (release builds abort).
    pub(crate) async fn spawn_job_and_wait<F, Fut>(
        &self,
        kind: TaskKind,
        wait: u64,
        inline_previews: bool,
        run: F,
    ) -> Result<CallToolResult, ErrorData>
    where
        F: FnOnce(OpenRouterClientCtx) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = JobOutcome> + Send + 'static,
    {
        let Some(reservation) = self.tasks.reserve(kind) else {
            return Ok(Self::admission_error());
        };
        self.spawn_reserved_job_and_wait(reservation, wait, inline_previews, run)
            .await
    }

    pub(crate) fn admission_error() -> CallToolResult {
        CallToolResult::error(vec![ContentBlock::text(
            "Generation admission closed or too many pending generation jobs; wait for one to finish before starting another.",
        )])
    }

    pub(crate) async fn spawn_reserved_job_and_wait<F, Fut>(
        &self,
        reservation: JobReservation,
        wait: u64,
        inline_previews: bool,
        run: F,
    ) -> Result<CallToolResult, ErrorData>
    where
        F: FnOnce(OpenRouterClientCtx) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = JobOutcome> + Send + 'static,
    {
        let task_id = reservation.id().to_string();
        let kind = reservation.kind();
        let ctx = OpenRouterClientCtx {
            client: self.client.clone(),
            stats: self.stats.clone(),
        };
        let Some(done) = self.tasks.start(reservation, async move { run(ctx).await }) else {
            return Ok(Self::admission_error());
        };
        let _ = tokio::time::timeout(std::time::Duration::from_secs(wait), done).await;
        let snap = self
            .tasks
            .snapshot(&task_id)
            .unwrap_or_else(|| TaskSnapshot::pending(kind));
        let mut result = job_call_result(&task_id, &snap, inline_previews).await?;
        if matches!(snap.status, Status::Failed(_)) {
            result.is_error = Some(true);
        }
        Ok(result)
    }
}

pub(crate) struct OpenRouterClientCtx {
    pub(crate) client: crate::openrouter::OpenRouterClient,
    pub(crate) stats: UsageStats,
}

pub(crate) async fn inline_audio_block(
    path: std::path::PathBuf,
    mime: String,
) -> Result<Option<ContentBlock>, ErrorData> {
    crate::resources::run_blocking(move || {
        Ok(
            crate::resources::read_file_limited(&path, MAX_INLINE_AUDIO_BYTES)
                .ok()
                .map(|bytes| {
                    let data = base64::engine::general_purpose::STANDARD.encode(bytes);
                    ContentBlock::audio(data, mime)
                }),
        )
    })
    .await
    .map_err(|e| internal_error_from(&e))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::valid_png_b64;

    #[test]
    fn resolve_wait_seconds_defaults_and_clamps_to_one_through_sixty() {
        assert_eq!(resolve_wait_seconds(None, DEFAULT_WAIT_SECONDS), 10);
        assert_eq!(resolve_wait_seconds(Some(0), DEFAULT_WAIT_SECONDS), 1);
        assert_eq!(
            resolve_wait_seconds(Some(600), DEFAULT_VIDEO_WAIT_SECONDS),
            60
        );
        assert_eq!(
            resolve_wait_seconds(Some(30), DEFAULT_VIDEO_WAIT_SECONDS),
            30
        );
    }

    #[test]
    fn encode_preview_blocks_read_existing_skip_missing_and_cap_at_the_limit() {
        let png = base64::engine::general_purpose::STANDARD
            .decode(valid_png_b64())
            .unwrap();
        let dir = std::env::temp_dir();
        let good = dir.join("openrouter-mcp-preview-good.png");
        std::fs::write(&good, &png).unwrap();
        let missing = dir.join("openrouter-mcp-preview-missing.png");
        let _ = std::fs::remove_file(&missing);

        let env = json!({
            "images": [
                { "path": good.to_string_lossy() },
                { "path": missing.to_string_lossy() },
            ]
        });
        let blocks = encode_preview_blocks(&envelope_image_paths(&env));
        assert_eq!(blocks.len(), 1, "only the readable image becomes a block");
        let v = serde_json::to_value(&blocks[0]).unwrap();
        assert_eq!(v["type"], "image");
        assert_eq!(v["mimeType"], "image/png");
        assert!(!v["data"].as_str().unwrap().is_empty());

        assert!(envelope_image_paths(&json!({ "status": "completed" })).is_empty());

        let paths: Vec<String> = (0..MAX_INLINE_PREVIEWS + 3)
            .map(|i| {
                let p = dir.join(format!("openrouter-mcp-cap-{i}.png"));
                std::fs::write(&p, &png).unwrap();
                p.to_string_lossy().into_owned()
            })
            .collect();
        let blocks = encode_preview_blocks(&paths);
        assert_eq!(blocks.len(), MAX_INLINE_PREVIEWS, "preview count is capped");
    }

    #[tokio::test]
    async fn job_call_result_gates_media_blocks_on_the_flag() {
        let clip = std::env::temp_dir().join("openrouter-mcp-clip.mp4");
        std::fs::write(&clip, b"FAKE-MP4-BYTES").unwrap();
        let video = TaskSnapshot {
            kind: TaskKind::Video,
            status: Status::Completed(json!({
                "videos": [ { "path": clip.to_string_lossy() } ],
            })),
        };
        let good = std::env::temp_dir().join("openrouter-mcp-gate-good.png");
        let png = base64::engine::general_purpose::STANDARD
            .decode(valid_png_b64())
            .unwrap();
        std::fs::write(&good, &png).unwrap();
        let image = TaskSnapshot {
            kind: TaskKind::Image,
            status: Status::Completed(json!({
                "images": [ { "path": good.to_string_lossy() } ],
            })),
        };
        let pending = TaskSnapshot {
            kind: TaskKind::Image,
            status: Status::Pending,
        };

        for (case, snap, inline, block_type, present) in [
            ("video inline", &video, true, "resource_link", true),
            ("video not inline", &video, false, "resource_link", false),
            ("image inline", &image, true, "image", true),
            ("image not inline", &image, false, "image", false),
            ("pending inline", &pending, true, "image", false),
        ] {
            let res = job_call_result("task", snap, inline).await.unwrap();
            let content = serde_json::to_value(&res).unwrap()["content"].clone();
            let block = content
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["type"] == block_type)
                .cloned();
            assert_eq!(block.is_some(), present, "{case}: {content}");
            if let Some(link) = block.filter(|_| block_type == "resource_link") {
                assert_eq!(link["mimeType"], "video/mp4", "{case}");
                assert!(
                    link["uri"].as_str().unwrap().starts_with("file://"),
                    "{case}"
                );
            }
        }
    }
}

#[cfg(test)]
mod audit_regression {
    use super::*;
    #[tokio::test]
    async fn generation_failure_is_a_tool_error_but_lookup_still_succeeds() {
        let server = crate::server::test_support::server_for("http://127.0.0.1:9".into());
        let result = server
            .spawn_job_and_wait(TaskKind::Image, 1, false, |_| async {
                Err("synthetic generation failure".into())
            })
            .await
            .unwrap();
        assert_eq!(result.is_error, Some(true));
        let envelope = crate::server::test_support::tool_result_json(&result);
        assert_eq!(envelope["status"], "failed");
        let lookup = server
            .run_get_result(envelope["task_id"].as_str().unwrap().into(), false)
            .await
            .unwrap();
        assert_eq!(lookup.is_error, Some(false));
    }
    #[test]
    fn resource_links_encode_absolute_paths_and_keep_media_types() {
        let relative = "out/a #é.webm";
        let blocks = video_resource_link_blocks(&[(relative.into(), "video/webm".into())]);
        let value = serde_json::to_value(&blocks[0]).unwrap();
        assert_eq!(value["mimeType"], "video/webm");
        let uri = reqwest::Url::parse(value["uri"].as_str().unwrap()).unwrap();
        assert_eq!(uri.host_str(), None);
        assert_eq!(uri.fragment(), None);
        assert_eq!(
            uri.to_file_path().unwrap(),
            std::path::absolute(relative).unwrap()
        );
    }
}
