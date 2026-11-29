use serde::{Deserialize, Serialize};

use super::provider::ProviderRouting;

#[derive(Debug, Serialize)]
pub struct EmbeddingsBody {
    pub model: String,
    pub input: EmbeddingsInput,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dimensions: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderRouting>,
}

/// One text goes out as a bare string, the shape every provider accepts.
#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum EmbeddingsInput {
    Text(String),
    Texts(Vec<String>),
}

impl EmbeddingsInput {
    pub fn from_texts(texts: Vec<String>) -> Self {
        match <[String; 1]>::try_from(texts) {
            Ok([text]) => Self::Text(text),
            Err(texts) => Self::Texts(texts),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Text(_) => 1,
            Self::Texts(texts) => texts.len(),
        }
    }
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingsResponse {
    /// The generation id; /embeddings sends no X-Generation-Id header.
    #[serde(default)]
    pub id: Option<String>,
    pub model: Option<String>,
    pub data: Vec<EmbeddingItem>,
    pub usage: Option<EmbeddingsUsage>,
}

#[derive(Debug, Deserialize)]
pub struct EmbeddingItem {
    pub index: Option<usize>,
    pub embedding: Vec<f64>,
}

#[derive(Debug, Default, Deserialize)]
pub struct EmbeddingsUsage {
    pub prompt_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cost: Option<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::ProviderRouting;
    use serde_json::json;

    fn request(input: Vec<&str>, provider: Option<ProviderRouting>) -> EmbeddingsBody {
        EmbeddingsBody {
            model: "openai/text-embedding-3-small".into(),
            input: EmbeddingsInput::from_texts(input.into_iter().map(str::to_string).collect()),
            dimensions: None,
            input_type: None,
            provider,
        }
    }

    #[test]
    fn request_matches_the_documented_wire_shape() {
        let one = serde_json::to_value(request(vec!["hello"], None)).unwrap();
        assert_eq!(
            one,
            json!({"model": "openai/text-embedding-3-small", "input": "hello"})
        );
        let two = serde_json::to_value(request(vec!["a", "b"], None)).unwrap();
        assert_eq!(two["input"], json!(["a", "b"]));
        assert!(two.get("dimensions").is_none());
        assert!(two.get("input_type").is_none());
        assert!(two.get("provider").is_none());

        let mut req = request(
            vec!["q"],
            Some(ProviderRouting {
                order: vec!["openai".into()],
                ..Default::default()
            }),
        );
        req.dimensions = Some(256);
        req.input_type = Some("query".into());
        let v = serde_json::to_value(req).unwrap();
        assert_eq!(v["dimensions"], 256);
        assert_eq!(v["input_type"], "query");
        assert_eq!(v["provider"], json!({"order": ["openai"]}));
    }

    #[test]
    fn response_parses_vectors_and_usage() {
        let r: EmbeddingsResponse = serde_json::from_value(json!({
            "object": "list",
            "model": "openai/text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [0.5, -0.25]},
                {"object": "embedding", "index": 0, "embedding": [1.0, 2.0]}
            ],
            "usage": {"prompt_tokens": 4, "total_tokens": 4, "cost": 0.0001}
        }))
        .unwrap();
        assert_eq!(r.model.as_deref(), Some("openai/text-embedding-3-small"));
        assert_eq!(r.data.len(), 2);
        assert_eq!(r.data[0].index, Some(1));
        assert_eq!(r.data[0].embedding, vec![0.5, -0.25]);
        let usage = r.usage.unwrap();
        assert_eq!(usage.prompt_tokens, Some(4));
        assert_eq!(usage.total_tokens, Some(4));
        assert_eq!(usage.cost, Some(0.0001));

        let bare: EmbeddingsResponse =
            serde_json::from_value(json!({"data": [{"embedding": [0.1]}]})).unwrap();
        assert!(bare.usage.is_none());
        assert_eq!(bare.data[0].index, None);
    }
}
