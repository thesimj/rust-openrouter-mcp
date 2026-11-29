use std::collections::BTreeMap;

use serde::Serialize;

pub type ProviderOptionsMap = BTreeMap<String, serde_json::Value>;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ProviderSort {
    By(String),
    Partitioned { by: String, partition: String },
}

/// Chat declares `provider` with `additionalProperties: false`: send only these keys.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProviderRouting {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub options: ProviderOptionsMap,
}

impl ProviderRouting {
    pub fn non_empty(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ImageProvider {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<ProviderSort>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub options: ProviderOptionsMap,
}

impl ImageProvider {
    pub fn non_empty(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct AudioProvider {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<DataCollection>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub options: ProviderOptionsMap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DataCollection {
    Allow,
    Deny,
}

impl std::str::FromStr for DataCollection {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "allow" => Ok(Self::Allow),
            "deny" => Ok(Self::Deny),
            _ => Err(format!("must be one of allow, deny; got {value:?}")),
        }
    }
}

impl AudioProvider {
    pub fn non_empty(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct VideoProvider {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<DataCollection>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub options: ProviderOptionsMap,
}

impl VideoProvider {
    pub fn non_empty(self) -> Option<Self> {
        (self != Self::default()).then_some(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn options(slug: &str, v: serde_json::Value) -> ProviderOptionsMap {
        let mut m = BTreeMap::new();
        m.insert(slug.to_string(), v);
        m
    }

    fn wire<T: Serialize>(value: T) -> serde_json::Value {
        serde_json::to_value(value).unwrap()
    }

    #[test]
    fn provider_blocks_serialize_to_the_documented_wire_shape_and_drop_when_empty() {
        for (case, got, want) in [
            ("empty routing", wire(ProviderRouting::default()), json!({})),
            (
                "full routing",
                wire(ProviderRouting {
                    order: vec!["anthropic".into(), "google-vertex".into()],
                    only: vec![],
                    ignore: vec!["deepinfra".into()],
                    allow_fallbacks: Some(false),
                    require_parameters: Some(true),
                    zdr: Some(true),
                    sort: Some(ProviderSort::By("price".into())),
                    options: options("anthropic", json!({"max_tokens": 100})),
                }),
                json!({
                    "order": ["anthropic", "google-vertex"],
                    "ignore": ["deepinfra"],
                    "allow_fallbacks": false,
                    "require_parameters": true,
                    "zdr": true,
                    "sort": "price",
                    "options": {"anthropic": {"max_tokens": 100}}
                }),
            ),
            (
                "routing without options",
                wire(ProviderRouting {
                    zdr: Some(true),
                    ..Default::default()
                }),
                json!({"zdr": true}),
            ),
            (
                "partitioned sort",
                wire(ProviderRouting {
                    sort: Some(ProviderSort::Partitioned {
                        by: "throughput".into(),
                        partition: "none".into(),
                    }),
                    ..Default::default()
                }),
                json!({"sort": {"by": "throughput", "partition": "none"}}),
            ),
            (
                "image subset plus options",
                wire(ImageProvider {
                    order: vec!["black-forest-labs".into()],
                    options: options("black-forest-labs", json!({"steps": 28, "guidance": 3.5})),
                    ..Default::default()
                }),
                json!({
                    "order": ["black-forest-labs"],
                    "options": {"black-forest-labs": {"steps": 28, "guidance": 3.5}}
                }),
            ),
            (
                "audio data policy plus options",
                wire(AudioProvider {
                    zdr: Some(true),
                    data_collection: Some(DataCollection::Deny),
                    options: options("deepgram", json!({"diarize": true})),
                }),
                json!({
                    "zdr": true,
                    "data_collection": "deny",
                    "options": {"deepgram": {"diarize": true}}
                }),
            ),
            (
                "options only",
                wire(
                    VideoProvider {
                        options: options("openai", json!({"instructions": "cheerful"})),
                        ..Default::default()
                    }
                    .non_empty()
                    .unwrap(),
                ),
                json!({"options": {"openai": {"instructions": "cheerful"}}}),
            ),
        ] {
            assert_eq!(got, want, "{case}");
        }

        assert_eq!(ProviderRouting::default().non_empty(), None);
        assert_eq!(ImageProvider::default().non_empty(), None);
        assert_eq!(AudioProvider::default().non_empty(), None);
        assert_eq!(VideoProvider::default().non_empty(), None);
    }
}
