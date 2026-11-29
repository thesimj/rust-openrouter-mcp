mod audio_container;
mod audio_gen;
mod base64_codec;
mod billing;
mod chat_gen;
mod decision_gen;
mod embed_gen;
mod image_gen;
mod image_io;
mod manifest;
mod music_gen;
mod openrouter;
mod output;
mod pricing;
mod resources;
mod server;
mod settings;
mod stats;
mod tasks;
mod transcript;
mod video_gen;

const LEGACY_MCP_SUBCOMMAND: &str = "mcp";

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    match (args.next(), args.next()) {
        (None, None) => {}
        (Some(arg), None) if arg == LEGACY_MCP_SUBCOMMAND => {}
        (Some(arg), None) if arg == "--version" || arg == "-V" => {
            println!("{} {}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {
            eprintln!(
                "Use no arguments (or `mcp`) for MCP, or --version / -V to print the version."
            );
            std::process::exit(2);
        }
    }

    load_dotenv_without_overriding_env();
    server::run().await
}

/// A malformed `.env` stops loading at the bad line; warn so a later "key is not set" does not mislead.
fn load_dotenv_without_overriding_env() {
    if let Err(e) = dotenvy::dotenv()
        && !e.not_found()
    {
        eprintln!("warning: could not load .env: {e}");
    }
}
