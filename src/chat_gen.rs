use anyhow::{Context, Result};

use crate::image_gen::{self, InputImage};
use crate::openrouter::{
    ChatRequest, Choice, Content, ContentPart, FilePart, ImageUrl, InputAudio, Message,
    OpenRouterClient, Plugin, ProviderRouting, Reasoning, ResponseFormat, VideoUrl,
    WebSearchOptions,
};

#[derive(Debug)]
pub struct ChatResult {
    pub text: String,
    pub cost: Option<f64>,
    pub generation_id: Option<String>,
    pub reasoning: Option<String>,
    pub annotations: Vec<serde_json::Value>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

/// Sent as given: the caller has already dropped blanks and rejected contradictions.
#[derive(Default)]
pub struct ChatInputs<'a> {
    pub model: &'a str,
    pub system: Option<&'a str>,
    pub prompt: &'a str,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub images: &'a [InputImage],
    pub max_image_dimension: u32,
    pub files: Vec<FilePart>,
    pub audio: Vec<InputAudio>,
    pub videos: Vec<VideoUrl>,
    pub reasoning_effort: Option<&'a str>,
    pub reasoning_max_tokens: Option<u64>,
    pub reasoning_exclude: Option<bool>,
    pub seed: Option<u64>,
    pub top_p: Option<f64>,
    pub top_k: Option<u32>,
    pub stop: &'a [String],
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub verbosity: Option<&'a str>,
    pub response_format: Option<ResponseFormat>,
    pub plugins: Vec<Plugin>,
    pub web_search_options: Option<WebSearchOptions>,
    pub provider: Option<ProviderRouting>,
}

/// An absent `reasoning` keeps the model's catalog default_effort, which is not "off".
fn reasoning(inputs: &ChatInputs<'_>) -> Option<Reasoning> {
    let block = Reasoning {
        effort: inputs.reasoning_effort.map(str::to_string),
        max_tokens: inputs.reasoning_max_tokens,
        exclude: inputs.reasoning_exclude,
    };
    (block.effort.is_some() || block.max_tokens.is_some() || block.exclude.is_some())
        .then_some(block)
}

pub async fn complete(client: &OpenRouterClient, inputs: ChatInputs<'_>) -> Result<ChatResult> {
    let reasoning = reasoning(&inputs);
    let mut messages = Vec::new();
    if let Some(system) = inputs.system {
        messages.push(Message {
            role: "system".to_string(),
            content: Content::Text(system.to_string()),
        });
    }
    let multimodal = !inputs.images.is_empty()
        || !inputs.files.is_empty()
        || !inputs.audio.is_empty()
        || !inputs.videos.is_empty();
    let user_content = if !multimodal {
        Content::Text(inputs.prompt.to_string())
    } else {
        let prepared =
            image_gen::prepare_inputs_async(inputs.images, inputs.max_image_dimension).await?;
        let mut parts = vec![ContentPart::Text {
            text: inputs.prompt.to_string(),
        }];
        for input in prepared {
            parts.push(ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: input.data_url,
                },
            });
        }
        parts.extend(
            inputs
                .files
                .into_iter()
                .map(|file| ContentPart::File { file }),
        );
        parts.extend(
            inputs
                .audio
                .into_iter()
                .map(|input_audio| ContentPart::InputAudio { input_audio }),
        );
        parts.extend(
            inputs
                .videos
                .into_iter()
                .map(|video_url| ContentPart::VideoUrl { video_url }),
        );
        Content::Parts(parts)
    };
    messages.push(Message {
        role: "user".to_string(),
        content: user_content,
    });

    let req = ChatRequest {
        model: inputs.model.to_string(),
        messages,
        modalities: None,
        seed: inputs.seed,
        temperature: inputs.temperature,
        max_tokens: inputs.max_tokens,
        top_p: inputs.top_p,
        top_k: inputs.top_k,
        stop: inputs
            .stop
            .iter()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect(),
        frequency_penalty: inputs.frequency_penalty,
        presence_penalty: inputs.presence_penalty,
        verbosity: inputs.verbosity.map(str::to_string),
        response_format: inputs.response_format,
        plugins: inputs.plugins,
        web_search_options: inputs.web_search_options,
        reasoning,
        provider: inputs.provider,
        audio: None,
    };

    let completion = client.chat_completion(&req).await?;
    let usage = completion.usage;
    let cost = usage.as_ref().and_then(|u| u.cost);
    let receipt = crate::billing::Receipt {
        cost,
        generation_id: completion.id,
    };
    let generation_id = receipt.generation_id.clone();
    receipt.wrap(|| {
        let choice = first_choice(completion.choices, !inputs.images.is_empty())?;
        Ok(ChatResult {
            text: choice.text,
            cost,
            generation_id,
            reasoning: choice.reasoning,
            annotations: choice.annotations,
            finish_reason: choice.finish_reason,
            prompt_tokens: usage.as_ref().and_then(|u| u.prompt_tokens),
            completion_tokens: usage.as_ref().and_then(|u| u.completion_tokens),
        })
    })
}

struct FirstChoice {
    text: String,
    reasoning: Option<String>,
    annotations: Vec<serde_json::Value>,
    finish_reason: Option<String>,
}

fn first_choice(choices: Vec<Choice>, has_images: bool) -> Result<FirstChoice> {
    let choice = choices
        .into_iter()
        .next()
        .context("OpenRouter returned no choices")?;
    let text = choice
        .message
        .content
        .filter(|t| !t.is_empty())
        .with_context(|| {
            if has_images {
                "model returned no text (it may be an image-output-only model; \
                 use one with text output)"
            } else {
                "model returned no text"
            }
        })?;
    Ok(FirstChoice {
        text,
        reasoning: choice.message.reasoning,
        annotations: choice.message.annotations,
        finish_reason: choice.finish_reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    async fn mock_completion(body: serde_json::Value) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("x-generation-id", "gen-chat-7")
                    .set_body_json(body),
            )
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn complete_carries_the_generation_id_on_success_and_in_the_failure_receipt() {
        let server = mock_completion(serde_json::json!({
            "choices": [{"message": {"content": "hi"}}],
            "usage": {"cost": 0.01}
        }))
        .await;
        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let inputs = || ChatInputs {
            model: "m",
            prompt: "hello",
            ..Default::default()
        };
        let result = complete(&client, inputs()).await.unwrap();
        assert_eq!(result.generation_id.as_deref(), Some("gen-chat-7"));
        assert_eq!(result.cost, Some(0.01));

        let server =
            mock_completion(serde_json::json!({"choices": [], "usage": {"cost": 0.01}})).await;
        let client = OpenRouterClient::with_base_url(server.uri(), "test-key");
        let error = complete(&client, inputs()).await.unwrap_err();
        let receipt = crate::billing::Receipt::from_error(&error).expect("billed failure");
        assert_eq!(receipt.generation_id.as_deref(), Some("gen-chat-7"));
        assert_eq!(receipt.cost, Some(0.01));
    }
}
