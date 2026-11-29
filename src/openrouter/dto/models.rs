use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Serialize)]
pub struct ModelsQuery {
    pub q: Option<String>,
    pub output_modalities: Option<String>,
    pub input_modalities: Option<String>,
    pub supported_parameters: Option<String>,
    pub sort: Option<String>,
    pub context: Option<u64>,
    pub category: Option<String>,
    pub providers: Option<String>,
    pub model_authors: Option<String>,
    pub arch: Option<String>,
    pub min_price: Option<f64>,
    pub max_price: Option<f64>,
    pub min_output_price: Option<f64>,
    pub max_output_price: Option<f64>,
    /// The API accepts only "true", so `Some(false)` is omitted rather than sent.
    #[serde(skip_serializing_if = "is_not_true")]
    pub zdr: Option<bool>,
    pub region: Option<String>,
    pub distillable: Option<bool>,
    pub min_age_days: Option<u64>,
    pub max_age_days: Option<u64>,
    pub limit: Option<u64>,
    pub offset: Option<u64>,
    pub min_intelligence_index: Option<f64>,
    pub max_intelligence_index: Option<f64>,
    pub min_tool_success_rate: Option<f64>,
    pub max_tool_success_rate: Option<f64>,
}

fn is_not_true(v: &Option<bool>) -> bool {
    *v != Some(true)
}

#[derive(Debug, Deserialize)]
pub struct ModelsResponse {
    pub data: Vec<Model>,
    #[serde(default)]
    pub total_count: Option<u64>,
    #[serde(default)]
    pub links: Option<ModelsLinks>,
}

#[derive(Debug, Deserialize)]
pub struct ModelsLinks {
    #[serde(default)]
    pub next: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Model {
    pub id: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expiration_date: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub knowledge_cutoff: Option<String>,
    #[serde(default)]
    pub architecture: Option<Architecture>,
    #[serde(default)]
    pub pricing: Option<Pricing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supported_voices: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Architecture {
    #[serde(default)]
    pub modality: Option<String>,
    #[serde(default)]
    pub input_modalities: Vec<String>,
    #[serde(default)]
    pub output_modalities: Vec<String>,
    #[serde(default)]
    pub tokenizer: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct Pricing {
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub completion: Option<String>,
    #[serde(default)]
    pub request: Option<String>,
    #[serde(default)]
    pub image: Option<String>,
    #[serde(default)]
    pub image_output: Option<String>,
    #[serde(default)]
    pub image_token: Option<String>,
    #[serde(default)]
    pub audio: Option<String>,
    #[serde(default)]
    pub audio_output: Option<String>,
    #[serde(default)]
    pub web_search: Option<String>,
    #[serde(default)]
    pub internal_reasoning: Option<String>,
    #[serde(default)]
    pub input_audio_cache: Option<String>,
    #[serde(default)]
    pub input_cache_read: Option<String>,
    #[serde(default)]
    pub input_cache_write: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_cache_write_1h: Option<String>,
    #[serde(default)]
    pub discount: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overrides: Option<serde_json::Value>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn models_response_decodes_and_round_trips_every_optional_block() {
        let bare: ModelsResponse =
            serde_json::from_str(r#"{"data": [{"id": "provider/minimal"}]}"#).unwrap();
        assert!(bare.total_count.is_none());
        assert!(bare.links.is_none());
        let minimal = &bare.data[0];
        assert_eq!(minimal.id, "provider/minimal");
        assert!(minimal.name.is_none());
        assert!(minimal.architecture.is_none());
        assert!(minimal.pricing.is_none());
        assert!(minimal.expiration_date.is_none());
        assert!(minimal.knowledge_cutoff.is_none());
        let out = serde_json::to_value(minimal).unwrap();
        for key in [
            "expiration_date",
            "knowledge_cutoff",
            "reasoning",
            "supported_voices",
        ] {
            assert!(out.get(key).is_none(), "minimal model leaked {key}");
        }

        let json = r#"{
          "data": [
            {
              "id": "openai/example",
              "name": "OpenAI Example",
              "description": "Example model",
              "context_length": 400000,
              "expiration_date": "2027-03-01",
              "knowledge_cutoff": "2026-01-31",
              "architecture": {
                "modality": "text+image->text",
                "input_modalities": ["text", "image"],
                "output_modalities": ["text"],
                "tokenizer": "GPT"
              },
              "pricing": {
                "prompt": "0.00000125",
                "completion": "0.00001",
                "web_search": "0.01",
                "discount": 0.5,
                "overrides": [
                  {"condition": "peak_hours", "prompt": "0.000002"}
                ]
              },
              "reasoning": {
                "mandatory": false,
                "default_enabled": true,
                "supported_efforts": ["max", "high", "low", "none"],
                "default_effort": "medium"
              }
            },
            {
              "id": "provider/undated",
              "expiration_date": null,
              "knowledge_cutoff": null,
              "pricing": { "prompt": "0.000001" }
            }
          ],
          "total_count": 546,
          "links": { "next": null }
        }"#;
        let parsed: ModelsResponse = serde_json::from_str(json).unwrap();
        assert_eq!(parsed.total_count, Some(546));
        assert!(parsed.links.as_ref().unwrap().next.is_none());

        let full = &parsed.data[0];
        assert_eq!(full.context_length, Some(400_000));
        assert_eq!(full.expiration_date.as_deref(), Some("2027-03-01"));
        assert_eq!(full.knowledge_cutoff.as_deref(), Some("2026-01-31"));
        let arch = full.architecture.as_ref().unwrap();
        assert_eq!(arch.input_modalities, vec!["text", "image"]);
        assert_eq!(arch.output_modalities, vec!["text"]);
        assert_eq!(arch.tokenizer.as_deref(), Some("GPT"));
        let pricing = full.pricing.as_ref().unwrap();
        assert_eq!(pricing.prompt.as_deref(), Some("0.00000125"));
        assert_eq!(pricing.completion.as_deref(), Some("0.00001"));
        assert_eq!(pricing.web_search.as_deref(), Some("0.01"));
        assert_eq!(pricing.discount, Some(0.5));
        assert!(pricing.image.is_none());
        assert_eq!(
            pricing.overrides.as_ref().unwrap()[0]["condition"],
            "peak_hours"
        );
        let reasoning = full.reasoning.as_ref().unwrap();
        assert_eq!(reasoning["default_effort"], "medium");
        assert_eq!(reasoning["supported_efforts"][3], "none");

        let out = serde_json::to_value(full).unwrap();
        assert_eq!(out["expiration_date"], "2027-03-01");
        assert_eq!(out["knowledge_cutoff"], "2026-01-31");
        assert_eq!(out["reasoning"]["supported_efforts"][0], "max");
        assert_eq!(out["pricing"]["overrides"][0]["prompt"], "0.000002");

        let undated = serde_json::to_value(&parsed.data[1]).unwrap();
        assert!(undated.get("expiration_date").is_none());
        assert!(undated.get("knowledge_cutoff").is_none());
        assert!(undated.get("reasoning").is_none());
        assert!(undated["pricing"].get("overrides").is_none());
    }
}
