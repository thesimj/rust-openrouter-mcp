use rmcp::{
    ErrorData, handler::server::wrapper::Parameters, model::CallToolResult, tool, tool_router,
};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::embed_gen;
use crate::openrouter::{EmbeddingsBody, EmbeddingsInput, HttpFailure, RerankBody};
use crate::server::provider::ProviderRoutingArgs;
use crate::server::result::{internal_error_from, invalid_params_from, json_text_result};
use crate::server::schema::{de_lenient, de_opt_uint, non_blank, scalarize_nullable};

use super::OpenRouterServer;

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct EmbedTextArgs {
    /// Embeddings model id, e.g. "openai/text-embedding-3-small".
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    /// Texts to embed, none blank.
    #[schemars(length(min = 1))]
    pub input: Vec<String>,
    /// Vector size for models that support truncation; omit for the native size.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub dimensions: Option<u32>,
    /// Input hint such as "query" or "document" (Cohere, Voyage).
    #[serde(default)]
    pub input_type: Option<String>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct RerankDocumentsArgs {
    /// Rerank model id, e.g. "cohere/rerank-v3.5".
    #[serde(deserialize_with = "crate::server::schema::de_model_id")]
    pub model: String,
    pub query: String,
    /// Plain-text candidates, none blank; result `index` points into this list.
    #[schemars(length(min = 1))]
    pub documents: Vec<String>,
    /// Keep only the best N; omit for all.
    #[serde(default, deserialize_with = "de_opt_uint")]
    pub top_n: Option<u32>,
    /// Routing keys and per-provider options.
    #[serde(default, deserialize_with = "de_lenient")]
    pub provider: ProviderRoutingArgs,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct GetGenerationArgs {
    /// The "gen-..." id from a tool result or sidecar manifest.
    pub generation_id: String,
}

#[tool_router(router = embeddings_router, vis = "pub(crate)")]
impl OpenRouterServer {
    #[tool(
        description = "Embed texts with an embeddings model; synchronous. Find models: \
        list_models output_modalities=embeddings. One vector per input text, in input order. \
        Returns JSON: model, dimensions, count, embeddings, usage {prompt_tokens, \
        total_tokens, cost in USD}, generation_id.",
        annotations(
            title = "Embed Text",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    pub(crate) async fn embed_text(
        &self,
        Parameters(args): Parameters<EmbedTextArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        embed_gen::check_texts(&args.input, "input").map_err(|e| invalid_params_from(&e))?;
        let body = EmbeddingsBody {
            model: args.model,
            input: EmbeddingsInput::from_texts(args.input),
            dimensions: args.dimensions,
            input_type: non_blank(args.input_type),
            provider: args.provider.into_routing()?,
        };

        let outcome = embed_gen::embed(&self.client, &body).await;
        self.finish_text_call(
            &body.model,
            outcome,
            |r| r.cost,
            |r| json_text_result(&r.to_json()),
        )
        .await
    }

    #[tool(
        description = "Rank documents against a query with a rerank model; synchronous. \
        Find models: list_models output_modalities=rerank. Returns JSON: model, results \
        best-first (each {index into documents, relevance_score, text}), usage {cost in USD, \
        search_units, total_tokens}, generation_id.",
        annotations(
            title = "Rerank Documents",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    pub(crate) async fn rerank_documents(
        &self,
        Parameters(args): Parameters<RerankDocumentsArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let _work = self.admit_work()?;
        let body = RerankBody {
            model: args.model,
            query: args.query,
            documents: args.documents,
            top_n: args.top_n,
            provider: args.provider.into_routing()?,
        };
        embed_gen::validate_rerank(&body).map_err(|e| invalid_params_from(&e))?;

        let outcome = embed_gen::rerank(&self.client, &body).await;
        self.finish_text_call(
            &body.model,
            outcome,
            |r| r.cost,
            |r| json_text_result(&r.to_json()),
        )
        .await
    }

    #[tool(
        description = "Fetch OpenRouter's stored record for one generation_id, verbatim JSON: \
        total_cost (USD charged), provider_name, model, native token counts, latency and \
        generation_time in ms, finish reason. The id is in the result of chat_completion, \
        describe_image, generate_music, transcribe_audio, embed_text, rerank_documents and \
        make_decisions, and in the sidecar manifest of generate_image, generate_video and \
        generate_audio. Use it when a tool reported usage.cost as null. Records lag the \
        request by a few seconds: an unknown or not-yet-indexed id is an invalid-params \
        error; retry shortly.",
        annotations(
            title = "Get Generation Record",
            read_only_hint = true,
            destructive_hint = false,
            open_world_hint = true
        )
    )]
    pub(crate) async fn get_generation(
        &self,
        Parameters(args): Parameters<GetGenerationArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let id = args.generation_id.trim();
        if id.is_empty() {
            return Err(ErrorData::invalid_params(
                "generation_id is required (the generation_id another tool returned, e.g. \"gen-...\")"
                    .to_string(),
                None,
            ));
        }

        match self.client.get_generation(id).await {
            Ok(record) => {
                self.stats.record_lookup(true);
                json_text_result(&record)
            }
            Err(e) => {
                self.stats.record_lookup(false);
                match e.downcast_ref::<HttpFailure>().map(|f| f.status) {
                    Some(reqwest::StatusCode::NOT_FOUND) => Err(ErrorData::invalid_params(
                        format!(
                            "generation {id:?} was not found (404): the id is unknown, or its \
                             record is not available yet - records can lag the request by a \
                             few seconds, so retry shortly. Upstream: {e:#}"
                        ),
                        None,
                    )),
                    Some(reqwest::StatusCode::FORBIDDEN) => Err(ErrorData::internal_error(
                        format!(
                            "OpenRouter refused to show generation {id:?} (403): the configured \
                             key has no permission to read this record. Set OPENROUTER_API_KEY \
                             to a key with access to it. Upstream: {e:#}"
                        ),
                        None,
                    )),
                    _ => Err(internal_error_from(&e)),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::test_support::{server_for, tool_result_json};
    use rmcp::model::ErrorCode;
    use serde_json::json;
    use wiremock::matchers::{body_partial_json, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn embed_args(v: serde_json::Value) -> Parameters<EmbedTextArgs> {
        Parameters(serde_json::from_value(v).unwrap())
    }

    fn rerank_args(v: serde_json::Value) -> Parameters<RerankDocumentsArgs> {
        Parameters(serde_json::from_value(v).unwrap())
    }

    #[tokio::test]
    async fn embed_text_forwards_the_body_with_provider_routing_and_returns_vectors_in_input_order()
    {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .and(body_partial_json(json!({
                "model": "openai/text-embedding-3-small",
                "input": ["a", "b"],
                "dimensions": 2,
                "input_type": "query",
                "provider": {"order": ["openai"], "options": {"openai": {"user": "u1"}}}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-emb")
                    .set_body_json(json!({
                        "model": "openai/text-embedding-3-small",
                        "data": [
                            {"index": 1, "embedding": [0.3, 0.4]},
                            {"index": 0, "embedding": [0.1, 0.2]}
                        ],
                        "usage": {"prompt_tokens": 2, "total_tokens": 2, "cost": 0.0003}
                    })),
            )
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server
            .embed_text(embed_args(json!({
                "model": "openai/text-embedding-3-small",
                "input": ["a", "b"],
                "dimensions": "2",
                "input_type": "query",
                "provider": {"order": ["openai"], "options": {"openai": {"user": "u1"}}}
            })))
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["model"], "openai/text-embedding-3-small");
        assert_eq!(v["dimensions"], 2);
        assert_eq!(v["count"], 2);
        assert_eq!(v["embeddings"], json!([[0.1, 0.2], [0.3, 0.4]]));
        assert_eq!(
            v["usage"],
            json!({"prompt_tokens": 2, "total_tokens": 2, "cost": 0.0003})
        );
        assert_eq!(v["generation_id"], "gen-emb");

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["text_generations"], 1);
        assert_eq!(stats["actual_cost_usd"], 0.0003);
    }

    #[tokio::test]
    async fn embed_text_sends_a_single_text_as_a_string_and_omits_provider() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .and(body_partial_json(json!({"input": "solo"})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{"index": 0, "embedding": [1.0]}]
            })))
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let res = server
            .embed_text(embed_args(json!({"model": "m", "input": ["solo"]})))
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["count"], 1);
        assert_eq!(v["dimensions"], 1);
        assert!(v["usage"]["cost"].is_null());

        let sent: serde_json::Value =
            serde_json::from_slice(&mock.received_requests().await.unwrap()[0].body).unwrap();
        assert!(sent.get("provider").is_none(), "sent: {sent}");
        assert!(sent.get("dimensions").is_none(), "sent: {sent}");
    }

    #[tokio::test]
    async fn embedding_tools_reject_invalid_inputs_before_any_call() {
        let mock = MockServer::start().await;
        let server = server_for(mock.uri());

        let cases = [
            (
                "empty input",
                server
                    .embed_text(embed_args(json!({"model": "m", "input": []})))
                    .await,
                "input",
            ),
            (
                "blank input entry",
                server
                    .embed_text(embed_args(json!({"model": "m", "input": ["ok", "  "]})))
                    .await,
                "input[1] is blank",
            ),
            (
                "unsupported provider sort",
                server
                    .embed_text(embed_args(json!({
                        "model": "m", "input": ["ok"], "provider": {"sort": "cheapest"}
                    })))
                    .await,
                "sort",
            ),
            (
                "empty documents",
                server
                    .rerank_documents(rerank_args(
                        json!({"model": "m", "query": "q", "documents": []}),
                    ))
                    .await,
                "documents",
            ),
            (
                "blank document entry",
                server
                    .rerank_documents(rerank_args(
                        json!({"model": "m", "query": "q", "documents": ["a", " "]}),
                    ))
                    .await,
                "documents[1] is blank",
            ),
            (
                "blank query",
                server
                    .rerank_documents(rerank_args(
                        json!({"model": "m", "query": "  ", "documents": ["a"]}),
                    ))
                    .await,
                "query",
            ),
        ];
        for (case, result, needle) in cases {
            let err = result.expect_err(case);
            assert_eq!(err.code, ErrorCode::INVALID_PARAMS, "{case}");
            assert!(err.message.contains(needle), "{case}: {}", err.message);
        }

        assert_eq!(mock.received_requests().await.unwrap().len(), 0);
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 0);
    }

    #[tokio::test]
    async fn embed_text_surfaces_upstream_errors_and_counts_the_failure() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/embeddings"))
            .respond_with(ResponseTemplate::new(402).set_body_string("insufficient credits"))
            .mount(&mock)
            .await;
        let server = server_for(mock.uri());
        let err = server
            .embed_text(embed_args(json!({"model": "m", "input": ["x"]})))
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::INTERNAL_ERROR);
        assert!(err.message.contains("402"), "got: {}", err.message);
        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 1);
        assert_eq!(stats["requests_failed"], 1);
    }

    #[tokio::test]
    async fn rerank_documents_forwards_the_body_and_returns_ranked_results() {
        let mock = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/rerank"))
            .and(body_partial_json(json!({
                "model": "cohere/rerank-v3.5",
                "query": "rust",
                "documents": ["go", "rust lang", "zig"],
                "top_n": 2,
                "provider": {"order": ["cohere"]}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-rr")
                    .set_body_json(json!({
                        "model": "cohere/rerank-v3.5",
                        "results": [
                            {"index": 1, "relevance_score": 0.98, "document": {"text": "rust lang (echoed)"}},
                            {"index": 2, "relevance_score": 0.1}
                        ],
                        "usage": {"cost": 0.002, "search_units": 1, "total_tokens": 9}
                    })),
            )
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server
            .rerank_documents(rerank_args(json!({
                "model": "cohere/rerank-v3.5",
                "query": "rust",
                "documents": ["go", "rust lang", "zig"],
                "top_n": 2,
                "provider": {"order": ["cohere"]}
            })))
            .await
            .unwrap();
        let v = tool_result_json(&res);
        assert_eq!(v["model"], "cohere/rerank-v3.5");
        assert_eq!(
            v["results"],
            json!([
                {"index": 1, "relevance_score": 0.98, "text": "rust lang (echoed)"},
                {"index": 2, "relevance_score": 0.1, "text": "zig"}
            ])
        );
        assert_eq!(
            v["usage"],
            json!({"cost": 0.002, "search_units": 1, "total_tokens": 9})
        );
        assert_eq!(v["generation_id"], "gen-rr");

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["text_generations"], 1);
        assert_eq!(stats["actual_cost_usd"], 0.002);
    }

    #[tokio::test]
    async fn get_generation_sends_the_id_and_returns_the_record_verbatim() {
        let mock = MockServer::start().await;
        let record = json!({
            "id": "gen-1",
            "total_cost": 0.0042,
            "provider_name": "OpenAI",
            "native_tokens_prompt": 12,
            "native_tokens_completion": 30,
            "latency": 812,
            "generation_time": 1530,
            "api_type": "chat.completions",
            "some_future_field": {"nested": true}
        });
        Mock::given(method("GET"))
            .and(path("/generation"))
            .and(query_param("id", "gen-1"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": record})))
            .mount(&mock)
            .await;

        let server = server_for(mock.uri());
        let res = server
            .get_generation(Parameters(GetGenerationArgs {
                generation_id: " gen-1 ".to_string(),
            }))
            .await
            .unwrap();
        assert_eq!(tool_result_json(&res), record);

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 1);
        assert_eq!(stats["requests_failed"], 0);
        assert_eq!(stats["text_generations"], 0);
        assert_eq!(stats["actual_cost_usd"], 0.0);
        assert_eq!(stats["unknown_cost_count"], 0);
    }

    #[tokio::test]
    async fn get_generation_rejects_a_blank_id_and_explains_upstream_failures() {
        let mock = MockServer::start().await;
        for (id, status, body) in [
            ("gen-missing", 404, "not found"),
            ("gen-locked", 403, "forbidden"),
            ("gen-boom", 500, "boom"),
        ] {
            Mock::given(method("GET"))
                .and(path("/generation"))
                .and(query_param("id", id))
                .respond_with(ResponseTemplate::new(status).set_body_string(body))
                .mount(&mock)
                .await;
        }
        let server = server_for(mock.uri());
        let lookup = |id: &str| {
            server.get_generation(Parameters(GetGenerationArgs {
                generation_id: id.to_string(),
            }))
        };

        let err = lookup("   ").await.unwrap_err();
        assert_eq!(err.code, ErrorCode::INVALID_PARAMS);
        assert!(
            err.message.contains("generation_id"),
            "got: {}",
            err.message
        );
        assert_eq!(mock.received_requests().await.unwrap().len(), 0);

        for (id, code, needles) in [
            (
                "gen-missing",
                ErrorCode::INVALID_PARAMS,
                &["gen-missing", "404"][..],
            ),
            (
                "gen-locked",
                ErrorCode::INTERNAL_ERROR,
                &["gen-locked", "OPENROUTER_API_KEY"][..],
            ),
            ("gen-boom", ErrorCode::INTERNAL_ERROR, &["500"][..]),
        ] {
            let err = lookup(id).await.unwrap_err();
            assert_eq!(err.code, code, "{id}");
            for needle in needles {
                assert!(err.message.contains(needle), "{id}: {}", err.message);
            }
        }

        let stats = tool_result_json(&server.get_usage_stats().await.unwrap());
        assert_eq!(stats["requests_total"], 3);
        assert_eq!(stats["requests_failed"], 3);
    }
}
