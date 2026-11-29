mod chat;
mod decisions;
mod embeddings;
mod images;
mod key;
mod models;
mod provider;
mod rerank;
mod speech;
mod video;

pub(crate) use chat::*;
pub(crate) use decisions::*;
pub(crate) use embeddings::*;
pub(crate) use images::*;
pub(crate) use key::*;
pub(crate) use models::*;
pub(crate) use provider::*;
pub(crate) use rerank::*;
pub(crate) use speech::*;
pub(crate) use video::*;

pub(crate) fn error_text(error: &serde_json::Value) -> String {
    match error {
        serde_json::Value::String(text) => text.clone(),
        other => other
            .get("message")
            .and_then(serde_json::Value::as_str)
            .map_or_else(|| other.to_string(), str::to_string),
    }
}

fn null_as_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Default + serde::Deserialize<'de>,
{
    Ok(<Option<T> as serde::Deserialize>::deserialize(deserializer)?.unwrap_or_default())
}
