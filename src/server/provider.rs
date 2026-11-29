use std::collections::BTreeMap;

use rmcp::ErrorData;
use schemars::JsonSchema;
use serde::Deserialize;

use crate::openrouter::{
    AudioProvider, DataCollection, ImageProvider, ProviderOptionsMap, ProviderRouting,
    ProviderSort, VideoProvider,
};
use crate::server::schema::{clean_list, de_lenient, de_opt_bool, non_blank, scalarize_nullable};

const SORT_VALUES: [&str; 4] = ["price", "throughput", "latency", "exacto"];
const SORT_PARTITIONS: [&str; 2] = ["model", "none"];

#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct ProviderRoutingArgs {
    /// Provider slugs to try in order; disables load balancing.
    #[serde(default)]
    pub order: Vec<String>,
    /// Use only these provider slugs.
    #[serde(default)]
    pub only: Vec<String>,
    /// Never use these provider slugs.
    #[serde(default)]
    pub ignore: Vec<String>,
    /// false: fail instead of falling back to other providers (default true).
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub allow_fallbacks: Option<bool>,
    /// Only providers that support every request parameter.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub require_parameters: Option<bool>,
    /// Zero-data-retention endpoints only.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub zdr: Option<bool>,
    /// "price", "throughput", "latency", or "exacto".
    #[serde(default)]
    pub sort: Option<String>,
    /// Needs sort: "model" (default) or "none".
    #[serde(default)]
    pub sort_partition: Option<String>,
    /// {"<slug>": {"<param>": value}}; only the serving provider's entry is forwarded.
    #[serde(default, deserialize_with = "de_lenient")]
    pub options: BTreeMap<String, serde_json::Value>,
}

impl ProviderRoutingArgs {
    pub(crate) fn into_routing(self) -> Result<Option<ProviderRouting>, ErrorData> {
        let sort = parse_sort(self.sort, self.sort_partition)?;
        Ok(ProviderRouting {
            order: clean_list(self.order),
            only: clean_list(self.only),
            ignore: clean_list(self.ignore),
            allow_fallbacks: self.allow_fallbacks,
            require_parameters: self.require_parameters,
            zdr: self.zdr,
            sort,
            options: validate_options(self.options)?,
        }
        .non_empty())
    }
}

#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct ImageProviderArgs {
    /// Provider slugs to try in order; disables load balancing.
    #[serde(default)]
    pub order: Vec<String>,
    /// Use only these provider slugs.
    #[serde(default)]
    pub only: Vec<String>,
    /// Never use these provider slugs.
    #[serde(default)]
    pub ignore: Vec<String>,
    /// false: fail instead of falling back to other providers (default true).
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub allow_fallbacks: Option<bool>,
    /// "price", "throughput", "latency", or "exacto".
    #[serde(default)]
    pub sort: Option<String>,
    /// Needs sort: "model" (default) or "none".
    #[serde(default)]
    pub sort_partition: Option<String>,
    /// {"<slug>": {"<param>": value}}; only the serving provider's entry is forwarded.
    #[serde(default, deserialize_with = "de_lenient")]
    pub options: BTreeMap<String, serde_json::Value>,
}

impl ImageProviderArgs {
    pub(crate) fn into_image_provider(self) -> Result<Option<ImageProvider>, ErrorData> {
        let sort = parse_sort(self.sort, self.sort_partition)?;
        Ok(ImageProvider {
            order: clean_list(self.order),
            only: clean_list(self.only),
            ignore: clean_list(self.ignore),
            allow_fallbacks: self.allow_fallbacks,
            sort,
            options: validate_options(self.options)?,
        }
        .non_empty())
    }
}

#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct AudioProviderArgs {
    /// Zero-data-retention endpoints only.
    #[serde(default, deserialize_with = "de_opt_bool")]
    pub zdr: Option<bool>,
    /// "allow" (default) or "deny": only providers that store no user data; fails if none serves the model.
    #[serde(default)]
    pub data_collection: Option<String>,
    /// {"<slug>": {"<param>": value}}; only the serving provider's entry is forwarded.
    #[serde(default, deserialize_with = "de_lenient")]
    pub options: BTreeMap<String, serde_json::Value>,
}

impl AudioProviderArgs {
    pub(crate) fn into_audio_provider(self) -> Result<Option<AudioProvider>, ErrorData> {
        Ok(AudioProvider {
            zdr: self.zdr,
            data_collection: parse_data_collection(self.data_collection)?,
            options: validate_options(self.options)?,
        }
        .non_empty())
    }
}

#[derive(Debug, Default, Clone, Deserialize, JsonSchema)]
#[schemars(transform = scalarize_nullable)]
pub(crate) struct VideoProviderArgs {
    /// Preferred provider slugs. A failed submission is not retried elsewhere:
    /// use `only` to force one provider.
    #[serde(default)]
    pub order: Vec<String>,
    /// Use only these provider slugs.
    #[serde(default)]
    pub only: Vec<String>,
    /// Never use these provider slugs.
    #[serde(default)]
    pub ignore: Vec<String>,
    /// "allow" (default) or "deny": only providers that do not train on your data.
    #[serde(default)]
    pub data_collection: Option<String>,
    /// {"<slug>": {"<param>": value}}; only the serving provider's entry is forwarded.
    #[serde(default, deserialize_with = "de_lenient")]
    pub options: BTreeMap<String, serde_json::Value>,
}

impl VideoProviderArgs {
    pub(crate) fn into_video_provider(self) -> Result<Option<VideoProvider>, ErrorData> {
        Ok(VideoProvider {
            order: clean_list(self.order),
            only: clean_list(self.only),
            ignore: clean_list(self.ignore),
            data_collection: parse_data_collection(self.data_collection)?,
            options: validate_options(self.options)?,
        }
        .non_empty())
    }
}

fn parse_data_collection(value: Option<String>) -> Result<Option<DataCollection>, ErrorData> {
    non_blank(value)
        .map(|value| value.parse::<DataCollection>())
        .transpose()
        .map_err(|e| ErrorData::invalid_params(format!("provider.data_collection {e}"), None))
}

fn parse_sort(
    sort: Option<String>,
    partition: Option<String>,
) -> Result<Option<ProviderSort>, ErrorData> {
    let normalize = |s: Option<String>| non_blank(s).map(|s| s.to_ascii_lowercase());
    let sort = normalize(sort);
    let partition = normalize(partition);
    if let Some(s) = &sort
        && !SORT_VALUES.contains(&s.as_str())
    {
        return Err(ErrorData::invalid_params(
            format!(
                "provider.sort must be one of {}; got {s:?}",
                SORT_VALUES.join(", ")
            ),
            None,
        ));
    }
    if let Some(p) = &partition
        && !SORT_PARTITIONS.contains(&p.as_str())
    {
        return Err(ErrorData::invalid_params(
            format!(
                "provider.sort_partition must be one of {}; got {p:?}",
                SORT_PARTITIONS.join(", ")
            ),
            None,
        ));
    }
    Ok(match (sort, partition) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(ErrorData::invalid_params(
                "provider.sort_partition is only meaningful together with provider.sort",
                None,
            ));
        }
        (Some(by), None) => Some(ProviderSort::By(by)),
        (Some(by), Some(partition)) => Some(ProviderSort::Partitioned { by, partition }),
    })
}

fn validate_options(
    options: BTreeMap<String, serde_json::Value>,
) -> Result<ProviderOptionsMap, ErrorData> {
    let mut out = ProviderOptionsMap::new();
    for (slug, value) in options {
        let slug = slug.trim().to_string();
        if slug.is_empty() {
            return Err(ErrorData::invalid_params(
                "provider.options keys must be provider slugs (e.g. \"deepgram\"), got a blank key",
                None,
            ));
        }
        if !value.is_object() {
            return Err(ErrorData::invalid_params(
                format!(
                    "provider.options.{slug} must be an object of that provider's parameters \
                     (e.g. {{\"{slug}\": {{\"param\": value}}}}), got {value}"
                ),
                None,
            ));
        }
        out.insert(slug, value);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::schema::schema_json;
    use serde_json::json;

    fn opts(slug: &str, v: serde_json::Value) -> ProviderOptionsMap {
        let mut m = ProviderOptionsMap::new();
        m.insert(slug.to_string(), v);
        m
    }

    #[test]
    fn empty_or_blank_args_convert_to_none() {
        for (case, converted_to_none) in [
            (
                "routing default",
                ProviderRoutingArgs::default()
                    .into_routing()
                    .unwrap()
                    .is_none(),
            ),
            (
                "image default",
                ImageProviderArgs::default()
                    .into_image_provider()
                    .unwrap()
                    .is_none(),
            ),
            (
                "options default",
                VideoProviderArgs::default()
                    .into_video_provider()
                    .unwrap()
                    .is_none(),
            ),
            (
                "audio default",
                AudioProviderArgs::default()
                    .into_audio_provider()
                    .unwrap()
                    .is_none(),
            ),
            (
                "blank order",
                ProviderRoutingArgs {
                    order: vec!["  ".into(), String::new()],
                    ..Default::default()
                }
                .into_routing()
                .unwrap()
                .is_none(),
            ),
            (
                "blank sort",
                ProviderRoutingArgs {
                    sort: Some("  ".into()),
                    ..Default::default()
                }
                .into_routing()
                .unwrap()
                .is_none(),
            ),
            (
                "blank data_collection",
                AudioProviderArgs {
                    data_collection: Some("  ".into()),
                    ..Default::default()
                }
                .into_audio_provider()
                .unwrap()
                .is_none(),
            ),
        ] {
            assert!(converted_to_none, "{case}");
        }
    }

    #[test]
    fn provider_args_map_onto_the_wire_types_with_trimmed_values() {
        let args = ProviderRoutingArgs {
            order: vec![" anthropic ".into(), "google-vertex".into()],
            only: vec![],
            ignore: vec!["deepinfra".into()],
            allow_fallbacks: Some(false),
            require_parameters: Some(true),
            zdr: Some(true),
            sort: Some("price".into()),
            sort_partition: None,
            options: opts("anthropic", json!({"max_tokens": 100})),
        };
        assert_eq!(
            args.into_routing().unwrap().unwrap(),
            ProviderRouting {
                order: vec!["anthropic".into(), "google-vertex".into()],
                only: vec![],
                ignore: vec!["deepinfra".into()],
                allow_fallbacks: Some(false),
                require_parameters: Some(true),
                zdr: Some(true),
                sort: Some(ProviderSort::By("price".into())),
                options: opts("anthropic", json!({"max_tokens": 100})),
            }
        );

        let image = ImageProviderArgs {
            order: vec!["black-forest-labs".into()],
            sort: Some("price".into()),
            options: opts("black-forest-labs", json!({"steps": 20})),
            ..Default::default()
        }
        .into_image_provider()
        .unwrap()
        .unwrap();
        assert_eq!(image.order, vec!["black-forest-labs".to_string()]);
        assert_eq!(image.sort, Some(ProviderSort::By("price".into())));
        assert_eq!(image.options["black-forest-labs"], json!({"steps": 20}));

        let audio = AudioProviderArgs {
            zdr: Some(true),
            data_collection: Some(" Deny ".into()),
            options: opts("deepgram", json!({"diarize": true})),
        };
        assert_eq!(
            audio.into_audio_provider().unwrap(),
            Some(AudioProvider {
                zdr: Some(true),
                data_collection: Some(DataCollection::Deny),
                options: opts("deepgram", json!({"diarize": true})),
            })
        );

        let options = VideoProviderArgs {
            options: opts("deepgram", json!({"diarize": true})),
            ..Default::default()
        }
        .into_video_provider()
        .unwrap()
        .unwrap();
        assert_eq!(options.options["deepgram"], json!({"diarize": true}));
    }

    #[test]
    fn routing_sort_and_partition_are_validated_case_insensitively() {
        let by = |s: &str| Ok(ProviderSort::By(s.into()));
        let partitioned = |by: &str, partition: &str| {
            Ok(ProviderSort::Partitioned {
                by: by.into(),
                partition: partition.into(),
            })
        };
        type Case<'a> = (
            &'a str,
            Option<&'a str>,
            Option<&'a str>,
            Result<ProviderSort, &'a [&'a str]>,
        );
        let cases: [Case; 9] = [
            ("lowercase", Some("price"), None, by("price")),
            ("mixed case", Some("Throughput"), None, by("throughput")),
            ("padded", Some(" latency "), None, by("latency")),
            ("exacto", Some("exacto"), None, by("exacto")),
            (
                "partition none",
                Some("throughput"),
                Some("None"),
                partitioned("throughput", "none"),
            ),
            (
                "partition model",
                Some("latency"),
                Some("model"),
                partitioned("latency", "model"),
            ),
            (
                "unknown sort",
                Some("cheapest"),
                None,
                Err(&["sort", "price"]),
            ),
            (
                "partition without sort",
                None,
                Some("model"),
                Err(&["sort_partition"]),
            ),
            (
                "unknown partition",
                Some("price"),
                Some("region"),
                Err(&["model"]),
            ),
        ];
        for (case, sort, partition, want) in cases {
            let result = ProviderRoutingArgs {
                sort: sort.map(str::to_string),
                sort_partition: partition.map(str::to_string),
                ..Default::default()
            }
            .into_routing();
            match want {
                Ok(expected) => assert_eq!(result.unwrap().unwrap().sort, Some(expected), "{case}"),
                Err(needles) => {
                    let err = result.unwrap_err();
                    for needle in needles {
                        assert!(err.message.contains(needle), "{case}: {}", err.message);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_non_object_options_and_unknown_policy_values() {
        for bad in [json!(true), json!("diarize"), json!([1]), json!(null)] {
            let err = VideoProviderArgs {
                options: opts("deepgram", bad.clone()),
                ..Default::default()
            }
            .into_video_provider()
            .unwrap_err();
            assert!(err.message.contains("deepgram"), "{bad}: {}", err.message);
            assert!(err.message.contains("object"), "{bad}: {}", err.message);
        }

        let err = AudioProviderArgs {
            data_collection: Some("never".into()),
            ..Default::default()
        }
        .into_audio_provider()
        .unwrap_err();
        assert!(
            err.message.contains("data_collection"),
            "got: {}",
            err.message
        );
        assert!(err.message.contains("allow, deny"), "got: {}", err.message);

        for (case, rejected) in [
            (
                "blank options slug",
                VideoProviderArgs {
                    options: opts("  ", json!({"k": 1})),
                    ..Default::default()
                }
                .into_video_provider()
                .is_err(),
            ),
            (
                "image non-object option",
                ImageProviderArgs {
                    options: opts("acme", json!(3)),
                    ..Default::default()
                }
                .into_image_provider()
                .is_err(),
            ),
            (
                "image partition without sort",
                ImageProviderArgs {
                    sort_partition: Some("model".into()),
                    ..Default::default()
                }
                .into_image_provider()
                .is_err(),
            ),
            (
                "routing non-object option",
                ProviderRoutingArgs {
                    options: opts("openai", json!("fast")),
                    ..Default::default()
                }
                .into_routing()
                .is_err(),
            ),
            (
                "audio non-object option",
                AudioProviderArgs {
                    options: opts("openai", json!("cheerful")),
                    ..Default::default()
                }
                .into_audio_provider()
                .is_err(),
            ),
        ] {
            assert!(rejected, "{case}");
        }
    }

    #[test]
    fn args_deserialize_leniently() {
        for (case, input) in [
            (
                "object",
                json!({"options": {"deepgram": {"diarize": true}}}),
            ),
            (
                "stringified object",
                json!({"options": "{\"deepgram\":{\"diarize\":true}}"}),
            ),
        ] {
            let args: VideoProviderArgs = serde_json::from_value(input).unwrap();
            assert_eq!(args.options["deepgram"], json!({"diarize": true}), "{case}");
        }
        for (case, input) in [("null", json!({"options": null})), ("absent", json!({}))] {
            let args: VideoProviderArgs = serde_json::from_value(input).unwrap();
            assert!(args.options.is_empty(), "{case}");
        }

        let r: ProviderRoutingArgs =
            serde_json::from_value(json!({"zdr": "true", "order": ["a"]})).unwrap();
        assert_eq!(r.zdr, Some(true));
        assert_eq!(r.order, vec!["a".to_string()]);
        let img: ImageProviderArgs = serde_json::from_value(json!({})).unwrap();
        assert!(img.options.is_empty());
    }

    #[test]
    fn provider_schemas_are_optional_open_objects_and_client_safe() {
        let schema = schema_json::<crate::server::audio::TranscribeAudioArgs>();
        let provider = &schema["properties"]["provider"];
        assert_eq!(
            provider["$ref"],
            json!("#/$defs/AudioProviderArgs"),
            "got: {provider}"
        );
        assert!(
            provider["description"]
                .as_str()
                .is_some_and(|d| d.contains("deepgram")),
            "field doc carries the diarization recipe: {provider}"
        );
        assert!(schema["$defs"]["AudioProviderArgs"].is_object());
        let required = schema["required"].as_array().cloned().unwrap_or_default();
        assert!(!required.contains(&json!("provider")), "{required:?}");

        let expected = json!({"type": "object", "additionalProperties": true});
        for (name, schema) in [
            ("ProviderRoutingArgs", schema_json::<ProviderRoutingArgs>()),
            ("ImageProviderArgs", schema_json::<ImageProviderArgs>()),
            ("AudioProviderArgs", schema_json::<AudioProviderArgs>()),
            ("VideoProviderArgs", schema_json::<VideoProviderArgs>()),
        ] {
            let mut options = schema["properties"]["options"].clone();
            options.as_object_mut().map(|m| {
                m.remove("description");
                m.remove("default")
            });
            assert_eq!(options, expected, "{name}");
            let text = schema.to_string();
            assert!(!text.contains("anyOf"), "{name}: {text}");
            assert!(!text.contains("oneOf"), "{name}: {text}");
            assert!(
                schema.get("required").is_none()
                    || schema["required"].as_array().unwrap().is_empty(),
                "{name}: nothing may be required: {schema}"
            );
            crate::server::schema::assert_client_safe_schema(&schema, name);
        }
    }
}
