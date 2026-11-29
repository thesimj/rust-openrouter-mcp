use anyhow::{Result, bail};
use serde_json::{Value, json};

use crate::openrouter::{EmbeddingsBody, OpenRouterClient, RerankBody};

#[derive(Debug)]
pub struct EmbedResult {
    pub model: String,
    pub embeddings: Vec<Vec<f64>>,
    pub prompt_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
}

impl EmbedResult {
    pub fn dimensions(&self) -> usize {
        self.embeddings.first().map_or(0, Vec::len)
    }

    pub fn to_json(&self) -> Value {
        json!({
            "model": self.model,
            "dimensions": self.dimensions(),
            "count": self.embeddings.len(),
            "embeddings": self.embeddings,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "total_tokens": self.total_tokens,
                "cost": self.cost,
            },
            "generation_id": self.generation_id,
        })
    }
}

#[derive(Debug)]
pub struct RankedDocument {
    pub index: usize,
    pub relevance_score: f64,
    pub text: Option<String>,
}

#[derive(Debug)]
pub struct RerankResult {
    pub model: String,
    pub results: Vec<RankedDocument>,
    pub cost: Option<f64>,
    pub search_units: Option<u64>,
    pub total_tokens: Option<u64>,
    pub generation_id: Option<String>,
}

impl RerankResult {
    pub fn to_json(&self) -> Value {
        let results: Vec<Value> = self
            .results
            .iter()
            .map(|r| {
                json!({
                    "index": r.index,
                    "relevance_score": r.relevance_score,
                    "text": r.text,
                })
            })
            .collect();
        json!({
            "model": self.model,
            "results": results,
            "usage": {
                "cost": self.cost,
                "search_units": self.search_units,
                "total_tokens": self.total_tokens,
            },
            "generation_id": self.generation_id,
        })
    }
}

pub fn validate_rerank(body: &RerankBody) -> Result<()> {
    if body.query.trim().is_empty() {
        bail!("query must not be blank");
    }
    check_texts(&body.documents, "documents")
}

pub fn check_texts(texts: &[String], field: &str) -> Result<()> {
    if texts.is_empty() {
        bail!("{field} must contain at least one text");
    }
    if let Some(pos) = texts.iter().position(|t| t.trim().is_empty()) {
        bail!("{field}[{pos}] is blank - every entry must contain text");
    }
    Ok(())
}

pub async fn embed(client: &OpenRouterClient, body: &EmbeddingsBody) -> Result<EmbedResult> {
    let (reply, header_id) = client.embeddings(body).await?;
    let generation_id = header_id.or(reply.id);
    let usage = reply.usage.unwrap_or_default();
    let receipt = crate::billing::Receipt {
        cost: usage.cost,
        generation_id: generation_id.clone(),
    };
    if reply.data.is_empty() {
        return Err(receipt.attach(anyhow::anyhow!("model returned no embeddings")));
    }
    let mut data = reply.data;
    let indexed = data.iter().all(|d| d.index.is_some());
    if indexed {
        data.sort_by_key(|d| d.index);
    }
    let inputs = body.input.len();
    let one_per_input = data.len() == inputs
        && (!indexed || data.iter().enumerate().all(|(i, d)| d.index == Some(i)));
    if !one_per_input {
        return Err(receipt.attach(anyhow::anyhow!(
            "model returned {} embeddings for {inputs} inputs (or their indices do not \
             cover 0..{inputs} once each)",
            data.len()
        )));
    }
    Ok(EmbedResult {
        model: reply.model.unwrap_or_else(|| body.model.clone()),
        embeddings: data.into_iter().map(|d| d.embedding).collect(),
        prompt_tokens: usage.prompt_tokens,
        total_tokens: usage.total_tokens,
        cost: usage.cost,
        generation_id,
    })
}

pub async fn rerank(client: &OpenRouterClient, body: &RerankBody) -> Result<RerankResult> {
    let (reply, header_id) = client.rerank(body).await?;
    let generation_id = header_id.or(reply.id);
    let usage = reply.usage.unwrap_or_default();
    let results = reply
        .results
        .into_iter()
        .map(|r| RankedDocument {
            index: r.index,
            text: r
                .document
                .and_then(|d| d.text)
                .or_else(|| body.documents.get(r.index).cloned()),
            relevance_score: r.relevance_score,
        })
        .collect();
    Ok(RerankResult {
        model: reply.model.unwrap_or_else(|| body.model.clone()),
        results,
        cost: usage.cost,
        search_units: usage.search_units,
        total_tokens: usage.total_tokens,
        generation_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openrouter::{EmbeddingsInput, OpenRouterClient};
    use serde_json::json;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn embed_body(input: &[&str]) -> EmbeddingsBody {
        EmbeddingsBody {
            model: "openai/text-embedding-3-small".into(),
            input: EmbeddingsInput::from_texts(strings(input)),
            dimensions: None,
            input_type: None,
            provider: None,
        }
    }

    fn rerank_body(documents: &[&str]) -> RerankBody {
        RerankBody {
            model: "cohere/rerank-v3.5".into(),
            query: "rust".into(),
            documents: strings(documents),
            top_n: None,
            provider: None,
        }
    }

    #[tokio::test]
    async fn embed_rejects_a_reply_that_does_not_match_the_inputs_and_keeps_the_receipt() {
        for (case, data, needle) in [
            ("empty data", json!([]), "no embeddings"),
            (
                "too few vectors",
                json!([{"index": 0, "embedding": [0.1]}]),
                "2 inputs",
            ),
            (
                "duplicate index",
                json!([{"index": 0, "embedding": [0.1]}, {"index": 0, "embedding": [0.2]}]),
                "2 inputs",
            ),
            (
                "index out of range",
                json!([{"index": 0, "embedding": [0.1]}, {"index": 2, "embedding": [0.2]}]),
                "2 inputs",
            ),
            (
                "unindexed and short",
                json!([{"embedding": [0.1]}]),
                "2 inputs",
            ),
        ] {
            let mock = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/embeddings"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("x-generation-id", "gen-bad")
                        .set_body_json(json!({"data": data, "usage": {"cost": 0.00001}})),
                )
                .mount(&mock)
                .await;
            let client = OpenRouterClient::with_base_url(mock.uri(), "test-key");
            let err = embed(&client, &embed_body(&["a", "b"]))
                .await
                .expect_err(case);
            assert!(err.to_string().contains(needle), "{case}: {err}");
            let receipt = crate::billing::Receipt::from_error(&err).expect(case);
            assert_eq!(receipt.cost, Some(0.00001), "{case}");
            assert_eq!(receipt.generation_id.as_deref(), Some("gen-bad"), "{case}");
        }
    }

    #[tokio::test]
    async fn embed_and_rerank_take_the_generation_id_from_the_body() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "gen-emb-1",
                "data": [{"index": 0, "embedding": [0.1]}],
                "usage": {"cost": 0.00000002}
            })))
            .mount(&mock)
            .await;
        Mock::given(method("POST"))
            .and(path("/rerank"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-header")
                    .set_body_json(json!({
                        "id": "gen-rerank-1",
                        "results": [{"index": 0, "relevance_score": 0.9}]
                    })),
            )
            .mount(&mock)
            .await;
        let client = OpenRouterClient::with_base_url(mock.uri(), "test-key");
        let embedded = embed(&client, &embed_body(&["a"])).await.unwrap();
        assert_eq!(embedded.generation_id.as_deref(), Some("gen-emb-1"));
        let ranked = rerank(&client, &rerank_body(&["a"])).await.unwrap();
        assert_eq!(ranked.generation_id.as_deref(), Some("gen-header"));
    }

    #[tokio::test]
    async fn rerank_tolerates_an_out_of_range_index() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/rerank"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "results": [{"index": 7, "relevance_score": 0.5}]
            })))
            .mount(&mock)
            .await;
        let client = OpenRouterClient::with_base_url(mock.uri(), "test-key");
        let result = rerank(&client, &rerank_body(&["only"])).await.unwrap();
        assert_eq!(result.results[0].index, 7);
        assert_eq!(result.results[0].text, None);
        assert_eq!(result.model, "cohere/rerank-v3.5");
        assert_eq!(result.cost, None);
    }
}
