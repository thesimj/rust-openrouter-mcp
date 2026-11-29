use std::collections::HashMap;

use rmcp::{
    ServerHandler, ServiceExt,
    handler::server::router::tool::ToolRouter,
    model::{Implementation, ProtocolVersion, ServerCapabilities, ServerConfig},
    tool_handler,
    transport::stdio,
};

use crate::openrouter::OpenRouterClient;
use crate::stats::UsageStats;
use crate::tasks::TaskRegistry;

mod account;
pub(crate) mod audio;
pub(crate) mod chat;
pub(crate) mod decisions;
mod embeddings;
mod image;
pub(crate) mod media;
mod models;
mod music;
mod naming;
pub(crate) mod provider;
mod result;
pub(crate) mod schema;
mod video;

#[cfg(test)]
mod test_support;

const MAX_SYNC_CALLS: usize = 8;

#[derive(Clone)]
pub struct OpenRouterServer {
    pub(crate) client: OpenRouterClient,
    pub(crate) tasks: TaskRegistry,
    work: std::sync::Arc<tokio::sync::Semaphore>,
    pub(crate) stats: UsageStats,
    pub(crate) model_caps: std::sync::Arc<tokio::sync::Mutex<HashMap<String, Vec<String>>>>,
    pub(crate) transcript_auto_save: audio::TranscriptAutoSave,
    pub(crate) tool_router: ToolRouter<Self>,
}

impl OpenRouterServer {
    pub(crate) fn admit_work(&self) -> Result<tokio::sync::OwnedSemaphorePermit, rmcp::ErrorData> {
        self.work
            .clone()
            .try_acquire_owned()
            .map_err(|error| match error {
                tokio::sync::TryAcquireError::NoPermits => rmcp::ErrorData::internal_error(
                    "Too many synchronous calls; wait for one to finish before retrying.",
                    None,
                ),
                tokio::sync::TryAcquireError::Closed => rmcp::ErrorData::internal_error(
                    "The server is shutting down and takes no new calls.",
                    None,
                ),
            })
    }

    pub fn new(client: OpenRouterClient) -> Self {
        Self {
            client,
            tasks: TaskRegistry::new(),
            work: std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_SYNC_CALLS)),
            stats: UsageStats::new(),
            model_caps: Default::default(),
            transcript_auto_save: audio::TranscriptAutoSave::from_env(),
            tool_router: Self::models_router()
                + Self::image_router()
                + Self::video_router()
                + Self::audio_router()
                + Self::music_router()
                + Self::chat_router()
                + Self::embeddings_router()
                + Self::decisions_router()
                + Self::account_router(),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for OpenRouterServer {
    /// Pinned to 2025-11-25: rmcp 3.5+ defaults to 2026-07-28, which clients may not speak yet.
    fn get_info(&self) -> ServerConfig {
        let mut info = ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_protocol_version(ProtocolVersion::V_2025_11_25)
            .with_instructions(
                "OpenRouter tools. Find a model id with list_models (filter by \
                output_modalities or input_modalities); describe_model gives one \
                model's full detail and pricing. Text and multimodal prompts: \
                chat_completion (describe_image for questions about images). Images: \
                generate_image; video: generate_video. Both run as jobs: on status \
                \"pending\", poll get_result with the task_id. Speech: generate_audio; \
                music: generate_music; speech-to-text: transcribe_audio. Vectors: \
                embed_text; ranking: rerank_documents. Decisions models (TypeSafe Jev) \
                work only through make_decisions, never chat_completion. Results carry \
                a generation_id; get_generation returns its billed cost. get_account \
                shows the key's credits; get_usage_stats this server process's spend.",
            );
        info.server_info = Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
        info
    }
}

const DEFAULT_SHUTDOWN_GRACE_SECS: u64 = 30;
const MAX_SHUTDOWN_GRACE_SECS: u64 = 300;

pub async fn run() -> anyhow::Result<()> {
    let client = OpenRouterClient::from_env()?;
    let server = OpenRouterServer::new(client);
    let service = server.serve(stdio()).await?;
    let grace_secs = crate::settings::env_number("OPENROUTER_MCP_SHUTDOWN_TIMEOUT")
        .unwrap_or(DEFAULT_SHUTDOWN_GRACE_SECS)
        .min(MAX_SHUTDOWN_GRACE_SECS);
    supervise(service, std::time::Duration::from_secs(grace_secs)).await
}

async fn supervise(
    service: rmcp::service::RunningService<rmcp::RoleServer, OpenRouterServer>,
    grace: std::time::Duration,
) -> anyhow::Result<()> {
    let tasks = service.service().tasks.clone();
    let work = service.service().work.clone();
    let cancellation = service.cancellation_token();
    let waiting = service.waiting();
    tokio::pin!(waiting);
    let outcome = tokio::select! {
        result = &mut waiting => result.map(|_| ()).map_err(anyhow::Error::from),
        signal = tokio::signal::ctrl_c() => {
            tasks.close_admission();
            work.close();
            cancellation.cancel();
            let result = waiting.await;
            signal.map_err(anyhow::Error::from).and_then(|_| result.map(|_| ()).map_err(anyhow::Error::from))
        }
    };
    work.close();
    tasks.shutdown(grace).await;
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn admit_work_shares_capacity_across_clones_and_tells_full_from_shutting_down() {
        let server = test_support::server_for("http://127.0.0.1:9".to_string());
        let clone = server.clone();
        let mut permits: Vec<_> = (0..MAX_SYNC_CALLS)
            .map(|_| server.admit_work().unwrap())
            .collect();
        let full = clone.admit_work().unwrap_err();
        assert!(full.message.contains("Too many"), "{}", full.message);
        permits.pop();
        assert!(clone.admit_work().is_ok());
        server.work.close();
        let closed = server.admit_work().unwrap_err();
        assert!(
            closed.message.contains("shutting down"),
            "{}",
            closed.message
        );
    }

    #[test]
    fn advertises_the_pinned_2025_11_25_protocol_version_and_tools_only() {
        let info =
            crate::server::test_support::server_for("http://127.0.0.1:9".to_string()).get_info();
        assert_eq!(info.protocol_version, ProtocolVersion::V_2025_11_25);
        assert_eq!(info.server_info.name, "openrouter-mcp");
        assert_eq!(info.server_info.version, env!("CARGO_PKG_VERSION"));
        assert!(info.capabilities.tools.is_some(), "tools are advertised");
        assert!(info.capabilities.prompts.is_none());
        assert!(info.capabilities.resources.is_none());
        assert!(info.instructions.is_some());
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

    #[tokio::test]
    async fn transport_eof_drains_generation_jobs() {
        let server = test_support::server_for("http://127.0.0.1:9".into());
        let tasks = server.tasks.clone();
        let reservation = tasks.reserve(crate::tasks::TaskKind::Image).unwrap();
        let id = reservation.id().to_string();
        let (finish, finish_rx) = tokio::sync::oneshot::channel();
        let done = tasks
            .start(reservation, async move {
                finish_rx.await.unwrap();
                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                Ok(serde_json::json!({"saved":true}))
            })
            .unwrap();
        let (client_io, server_io) = tokio::io::duplex(8192);
        let service = tokio::spawn(async move {
            let service = server.serve(server_io).await.unwrap();
            supervise(service, std::time::Duration::from_secs(1))
                .await
                .unwrap();
        });
        let (reader, mut writer) = tokio::io::split(client_io);
        writer.write_all(b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-11-25\",\"capabilities\":{},\"clientInfo\":{\"name\":\"test\",\"version\":\"1\"}}}\n").await.unwrap();
        let mut reader = BufReader::new(reader);
        let mut response = String::new();
        reader.read_line(&mut response).await.unwrap();
        assert!(response.contains("result"));
        writer
            .write_all(b"{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n")
            .await
            .unwrap();
        drop(writer);
        drop(reader);
        finish.send(()).unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(3), service)
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            tasks.snapshot(&id).unwrap().status,
            crate::tasks::Status::Completed(_)
        ));
        done.await.unwrap();
        assert!(tasks.reserve(crate::tasks::TaskKind::Image).is_none());
    }
}
