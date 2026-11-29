use rmcp::ErrorData;

/// Some MCP clients stringify values for `["T", "null"]` unions; every nested type must opt in itself.
pub(crate) fn scalarize_nullable(schema: &mut schemars::Schema) {
    use schemars::transform::transform_subschemas;
    if let Some(obj) = schema.as_object_mut()
        && let Some(serde_json::Value::Array(types)) = obj.get("type")
    {
        let non_null: Vec<serde_json::Value> = types
            .iter()
            .filter(|t| t.as_str() != Some("null"))
            .cloned()
            .collect();
        if let [only] = non_null.as_slice() {
            obj.insert("type".to_string(), only.clone());
            if obj.get("default") == Some(&serde_json::Value::Null) {
                obj.remove("default");
            }
        }
    }
    transform_subschemas(&mut scalarize_nullable, schema);
}

pub(crate) struct RequireFields(pub(crate) &'static [&'static str]);

fn assert_props(obj: &serde_json::Map<String, serde_json::Value>, names: &[&str], ctx: &str) {
    for name in names {
        debug_assert!(
            obj.get("properties").and_then(|p| p.get(*name)).is_some(),
            "{ctx}: {name:?} is not a property of this schema"
        );
    }
}

impl schemars::transform::Transform for RequireFields {
    fn transform(&mut self, schema: &mut schemars::Schema) {
        if let Some(obj) = schema.as_object_mut() {
            assert_props(obj, self.0, "RequireFields");
            let required = obj
                .entry("required")
                .or_insert_with(|| serde_json::Value::Array(Vec::new()));
            if let serde_json::Value::Array(arr) = required {
                for name in self.0 {
                    let v = serde_json::Value::String((*name).to_string());
                    if !arr.contains(&v) {
                        arr.push(v);
                    }
                }
            }
        }
    }
}

/// Nested types only: real clients reject an `anyOf` on a tool-args root.
pub(crate) struct AtLeastOneOf(pub(crate) &'static [&'static str]);

impl schemars::transform::Transform for AtLeastOneOf {
    fn transform(&mut self, schema: &mut schemars::Schema) {
        if let Some(obj) = schema.as_object_mut() {
            assert_props(obj, self.0, "AtLeastOneOf");
            let branches: Vec<serde_json::Value> = self
                .0
                .iter()
                .map(|name| serde_json::json!({ "type": "object", "required": [name] }))
                .collect();
            obj.insert("anyOf".to_string(), serde_json::Value::Array(branches));
        }
    }
}

fn coerce_bool<E: serde::de::Error>(v: &serde_json::Value) -> Result<bool, E> {
    match v {
        serde_json::Value::Bool(b) => Ok(*b),
        serde_json::Value::String(s) => match s.trim().to_ascii_lowercase().as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            other => Err(E::custom(format!(
                "expected a boolean or \"true\"/\"false\", got string {other:?}"
            ))),
        },
        other => Err(E::custom(format!("expected a boolean, got {other}"))),
    }
}

pub(crate) fn de_model_id<'de, D>(d: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    let model = String::deserialize(d)?;
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err(serde::de::Error::custom(
            "model is required: an exact id such as \"author/slug\" (list_models finds one)",
        ));
    }
    Ok(trimmed.to_string())
}

pub(crate) fn de_bool<'de, D>(d: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    coerce_bool(&serde_json::Value::deserialize(d)?)
}

pub(crate) fn de_opt_bool<'de, D>(d: D) -> Result<Option<bool>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    match Option::<serde_json::Value>::deserialize(d)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => coerce_bool(&v).map(Some),
    }
}

pub(crate) fn de_opt_uint<'de, D, T>(d: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: TryFrom<u64>,
    <T as TryFrom<u64>>::Error: std::fmt::Display,
{
    use serde::Deserialize as _;
    use serde::de::Error as _;
    let n: u64 = match Option::<serde_json::Value>::deserialize(d)? {
        None | Some(serde_json::Value::Null) => return Ok(None),
        Some(serde_json::Value::Number(num)) => num.as_u64().ok_or_else(|| {
            D::Error::custom(format!("expected a non-negative integer, got {num}"))
        })?,
        Some(serde_json::Value::String(s)) => s
            .trim()
            .parse()
            .map_err(|_| D::Error::custom(format!("expected an integer, got string {s:?}")))?,
        Some(other) => {
            return Err(D::Error::custom(format!(
                "expected an integer, got {other}"
            )));
        }
    };
    T::try_from(n)
        .map(Some)
        .map_err(|e| D::Error::custom(format!("integer {n} out of range: {e}")))
}

pub(crate) fn de_opt_f64<'de, D>(d: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize as _;
    use serde::de::Error as _;
    match Option::<serde_json::Value>::deserialize(d)? {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::Number(num)) => num
            .as_f64()
            .map(Some)
            .ok_or_else(|| D::Error::custom(format!("expected a number, got {num}"))),
        Some(serde_json::Value::String(s)) => s
            .trim()
            .parse()
            .map(Some)
            .map_err(|_| D::Error::custom(format!("expected a number, got string {s:?}"))),
        Some(other) => Err(D::Error::custom(format!("expected a number, got {other}"))),
    }
}

pub(crate) fn de_lenient<'de, D, T>(d: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned + Default,
{
    use serde::Deserialize as _;
    use serde::de::Error as _;
    match serde_json::Value::deserialize(d)? {
        serde_json::Value::Null => Ok(T::default()),
        serde_json::Value::String(s) if s.trim().is_empty() => Ok(T::default()),
        serde_json::Value::String(s) => serde_json::from_str(&s)
            .map_err(|e| D::Error::custom(format!("invalid JSON in string argument: {e}"))),
        other => serde_json::from_value(other).map_err(D::Error::custom),
    }
}

pub(crate) fn non_blank(value: Option<String>) -> Option<String> {
    value
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

pub(crate) fn clean_list(items: Vec<String>) -> Vec<String> {
    items
        .into_iter()
        .filter_map(|s| non_blank(Some(s)))
        .collect()
}

pub(crate) fn require_all(tool: &str, modality: &str, missing: &[&str]) -> Result<(), ErrorData> {
    if missing.is_empty() {
        return Ok(());
    }
    Err(missing_params(tool, modality, missing))
}

pub(crate) fn require_text(
    tool: &str,
    modality: &str,
    param: &str,
    value: Option<String>,
) -> Result<String, ErrorData> {
    value
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| missing_params(tool, modality, &[param]))
}

fn missing_params(tool: &str, modality: &str, missing: &[&str]) -> ErrorData {
    ErrorData::invalid_params(
        format!(
            "{tool} has no defaults - specify every parameter explicitly. Missing: {}. \
             Use list_models with output_modalities=\"{modality}\" to choose a model.",
            missing.join("; ")
        ),
        None,
    )
}

#[cfg(test)]
pub(crate) fn schema_json<T: schemars::JsonSchema + std::any::Any>() -> serde_json::Value {
    let schema = rmcp::handler::server::common::schema_for_type::<T>();
    serde_json::Value::Object((*schema).clone())
}

#[cfg(test)]
pub(crate) fn assert_client_safe_schema(root: &serde_json::Value, name: &str) {
    assert!(
        root.get("anyOf").is_none() && root.get("oneOf").is_none(),
        "{name}: tool-args root carries a union"
    );
    walk(root, name);
    for key in ["$defs", "definitions"] {
        if let Some(defs) = root.get(key).and_then(|d| d.as_object()) {
            for (def_name, def) in defs {
                walk(def, &format!("{name}.{key}.{def_name}"));
            }
        }
    }

    fn is_null_branch(v: &serde_json::Value) -> bool {
        v.get("type").and_then(|t| t.as_str()) == Some("null")
    }

    fn walk(node: &serde_json::Value, path: &str) {
        let Some(obj) = node.as_object() else { return };
        for key in ["anyOf", "oneOf"] {
            if let Some(branches) = obj.get(key).and_then(|b| b.as_array()) {
                assert!(
                    !branches.iter().any(is_null_branch),
                    "{path}: {key} has a null branch: {node}"
                );
            }
        }
        if let Some(types) = obj.get("type").and_then(|t| t.as_array()) {
            assert!(
                !types.iter().any(|t| t.as_str() == Some("null")),
                "{path}: nullable type union {types:?}"
            );
        }
        if let Some(props) = obj.get("properties").and_then(|p| p.as_object()) {
            for (prop, schema) in props {
                assert!(
                    !schema.is_boolean(),
                    "{path}.{prop}: bare boolean property schema"
                );
                let typed = ["type", "$ref", "anyOf", "oneOf", "allOf", "enum", "const"]
                    .iter()
                    .any(|k| schema.get(k).is_some());
                assert!(typed, "{path}.{prop}: untyped property schema {schema}");
                walk(schema, &format!("{path}.{prop}"));
            }
        }
        for key in ["items", "additionalProperties", "not"] {
            if let Some(sub) = obj.get(key) {
                walk(sub, &format!("{path}.{key}"));
            }
        }
        for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
            if let Some(branches) = obj.get(key).and_then(|b| b.as_array()) {
                for (i, b) in branches.iter().enumerate() {
                    walk(b, &format!("{path}.{key}[{i}]"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::schema_json;
    use crate::server::account::{GetResultArgs, ResetUsageStatsArgs};
    use crate::server::audio::{GenerateAudioArgs, TranscribeAudioArgs};
    use crate::server::chat::{ChatCompletionArgs, WebSearchArgs};
    use crate::server::decisions::{MakeDecisionsArgs, QuestionArgs};
    use crate::server::embeddings::{EmbedTextArgs, GetGenerationArgs, RerankDocumentsArgs};
    use crate::server::image::{DescribeImageArgs, GenerateImageArgs, ImageInput};
    use crate::server::models::{DescribeModelArgs, ListModelsArgs};
    use crate::server::music::GenerateMusicArgs;
    use crate::server::provider::{
        AudioProviderArgs, ImageProviderArgs, ProviderRoutingArgs, VideoProviderArgs,
    };
    use crate::server::video::GenerateVideoArgs;
    use rmcp::handler::server::common::schema_for_type;
    use schemars::JsonSchema;
    use serde_json::json;

    fn prop_type<T: JsonSchema + std::any::Any>(prop: &str) -> serde_json::Value {
        let schema = schema_for_type::<T>();
        schema
            .get("properties")
            .and_then(|p| p.get(prop))
            .and_then(|p| p.get("type"))
            .cloned()
            .unwrap_or(serde_json::Value::Null)
    }

    fn prop<T: JsonSchema + std::any::Any>(name: &str) -> serde_json::Value {
        schema_for_type::<T>()
            .get("properties")
            .and_then(|p| p.get(name))
            .cloned()
            .unwrap_or(serde_json::Value::Null)
    }

    fn required_fields<T: JsonSchema + std::any::Any>() -> Vec<String> {
        schema_for_type::<T>()
            .get("required")
            .and_then(|r| r.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn every_tool_args_schema_is_client_safe() {
        let chat = schema_json::<ChatCompletionArgs>();
        for nested in ["ImageInput", "FileInput", "AudioInput", "VideoInput"] {
            assert!(
                chat["$defs"][nested].is_object(),
                "{nested} must be linted through ChatCompletionArgs.$defs"
            );
        }
        let schemas: Vec<(&str, serde_json::Value)> = vec![
            ("EmbedTextArgs", schema_json::<EmbedTextArgs>()),
            ("RerankDocumentsArgs", schema_json::<RerankDocumentsArgs>()),
            ("GetGenerationArgs", schema_json::<GetGenerationArgs>()),
            ("MakeDecisionsArgs", schema_json::<MakeDecisionsArgs>()),
            ("QuestionArgs", schema_json::<QuestionArgs>()),
            ("ChatCompletionArgs", chat),
            ("WebSearchArgs", schema_json::<WebSearchArgs>()),
            ("DescribeImageArgs", schema_json::<DescribeImageArgs>()),
            ("GenerateImageArgs", schema_json::<GenerateImageArgs>()),
            ("GenerateVideoArgs", schema_json::<GenerateVideoArgs>()),
            ("GenerateAudioArgs", schema_json::<GenerateAudioArgs>()),
            ("TranscribeAudioArgs", schema_json::<TranscribeAudioArgs>()),
            ("GenerateMusicArgs", schema_json::<GenerateMusicArgs>()),
            ("ListModelsArgs", schema_json::<ListModelsArgs>()),
            ("DescribeModelArgs", schema_json::<DescribeModelArgs>()),
            ("GetResultArgs", schema_json::<GetResultArgs>()),
            ("ResetUsageStatsArgs", schema_json::<ResetUsageStatsArgs>()),
            ("ProviderRoutingArgs", schema_json::<ProviderRoutingArgs>()),
            ("ImageProviderArgs", schema_json::<ImageProviderArgs>()),
            ("AudioProviderArgs", schema_json::<AudioProviderArgs>()),
            ("VideoProviderArgs", schema_json::<VideoProviderArgs>()),
        ];
        for (name, schema) in &schemas {
            super::assert_client_safe_schema(schema, name);
        }
    }

    #[test]
    fn client_safe_lint_rejects_option_struct_and_option_value() {
        use serde::Deserialize;
        #[derive(Deserialize, JsonSchema, Default)]
        struct Inner {
            #[allow(dead_code)]
            #[serde(default)]
            k: Option<String>,
        }
        #[derive(Deserialize, JsonSchema)]
        #[schemars(transform = super::scalarize_nullable)]
        struct BadStruct {
            #[allow(dead_code)]
            #[serde(default)]
            inner: Option<Inner>,
        }
        #[derive(Deserialize, JsonSchema)]
        #[schemars(transform = super::scalarize_nullable)]
        struct BadValue {
            #[allow(dead_code)]
            #[serde(default)]
            v: Option<serde_json::Value>,
        }
        let bad_struct = schema_json::<BadStruct>();
        let r =
            std::panic::catch_unwind(|| super::assert_client_safe_schema(&bad_struct, "BadStruct"));
        assert!(r.is_err(), "Option<Struct> must be rejected: {bad_struct}");
        let bad_value = schema_json::<BadValue>();
        let r =
            std::panic::catch_unwind(|| super::assert_client_safe_schema(&bad_value, "BadValue"));
        assert!(r.is_err(), "Option<Value> must be rejected: {bad_value}");
    }

    #[cfg(debug_assertions)]
    #[test]
    fn schema_transforms_reject_unknown_property_names() {
        #[derive(serde::Deserialize, JsonSchema)]
        #[schemars(transform = super::RequireFields(&["does_not_exist"]))]
        struct BogusRequired {
            #[allow(dead_code)]
            #[serde(default)]
            real_field: Option<String>,
        }
        #[derive(serde::Deserialize, JsonSchema)]
        #[schemars(transform = super::AtLeastOneOf(&["nope"]))]
        struct BogusAtLeastOne {
            #[allow(dead_code)]
            real: Option<String>,
        }
        let cases: [(&str, fn(), &str); 2] = [
            (
                "RequireFields",
                || {
                    schema_for_type::<BogusRequired>();
                },
                "is not a property of this schema",
            ),
            (
                "AtLeastOneOf",
                || {
                    schema_for_type::<BogusAtLeastOne>();
                },
                "AtLeastOneOf",
            ),
        ];
        for (case, build, expected) in cases {
            let payload = std::panic::catch_unwind(build).expect_err(case);
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            assert!(message.contains(expected), "{case}: {message}");
        }
    }

    #[test]
    fn model_ids_and_optional_strings_are_trimmed_and_blanks_rejected_or_dropped() {
        #[derive(serde::Deserialize)]
        struct Args {
            #[serde(deserialize_with = "super::de_model_id")]
            model: String,
        }
        let parse =
            |model: &str| serde_json::from_value::<Args>(serde_json::json!({"model": model}));
        assert_eq!(parse(" openai/gpt-5 ").unwrap().model, "openai/gpt-5");
        let err = parse("  ").err().expect("blank model must fail");
        assert!(err.to_string().contains("model is required"), "{err}");

        for (case, input, want) in [
            ("padded", Some(" en "), Some("en")),
            ("whitespace", Some(" \t"), None),
            ("absent", None, None),
        ] {
            assert_eq!(
                super::non_blank(input.map(str::to_string)).as_deref(),
                want,
                "{case}"
            );
        }
    }

    #[test]
    fn de_lenient_accepts_object_string_and_null() {
        use std::collections::BTreeMap;
        #[derive(serde::Deserialize, Debug)]
        struct Holder {
            #[serde(default, deserialize_with = "super::de_lenient")]
            opts: BTreeMap<String, serde_json::Value>,
        }
        for (case, input) in [
            ("object", json!({"opts": {"deepgram": {"diarize": true}}})),
            (
                "stringified object",
                json!({"opts": "{\"deepgram\":{\"diarize\":true}}"}),
            ),
        ] {
            let holder: Holder = serde_json::from_value(input).unwrap();
            assert_eq!(holder.opts["deepgram"], json!({"diarize": true}), "{case}");
        }
        for (case, input) in [
            ("null", json!({"opts": null})),
            ("blank", json!({"opts": "  "})),
            ("absent", json!({})),
        ] {
            let holder: Holder = serde_json::from_value(input).unwrap();
            assert!(holder.opts.is_empty(), "{case}");
        }
        for (case, input) in [
            ("invalid json string", json!({"opts": "{not json"})),
            ("array", json!({"opts": [1, 2]})),
        ] {
            assert!(serde_json::from_value::<Holder>(input).is_err(), "{case}");
        }
    }

    #[test]
    fn tool_schemas_mark_required_and_optional_fields() {
        type Case<'a> = (&'a str, Vec<String>, &'a [&'a str], &'a [&'a str]);
        let cases: Vec<Case> = vec![
            (
                "EmbedTextArgs",
                required_fields::<EmbedTextArgs>(),
                &["model", "input"],
                &["provider"],
            ),
            (
                "RerankDocumentsArgs",
                required_fields::<RerankDocumentsArgs>(),
                &["model", "query", "documents"],
                &[],
            ),
            (
                "ChatCompletionArgs",
                required_fields::<ChatCompletionArgs>(),
                &["prompt"],
                &[],
            ),
            (
                "GenerateAudioArgs",
                required_fields::<GenerateAudioArgs>(),
                &["input"],
                &["voice", "voice_reference"],
            ),
            (
                "GenerateMusicArgs",
                required_fields::<GenerateMusicArgs>(),
                &["prompt"],
                &[],
            ),
            (
                "GenerateImageArgs",
                required_fields::<GenerateImageArgs>(),
                &["model", "prompt"],
                &["aspect_ratio", "image_size", "size", "provider"],
            ),
            (
                "GenerateVideoArgs",
                required_fields::<GenerateVideoArgs>(),
                &["duration", "with_audio"],
                &["aspect_ratio", "prompt"],
            ),
            (
                "ResetUsageStatsArgs",
                required_fields::<ResetUsageStatsArgs>(),
                &["confirm"],
                &[],
            ),
        ];
        for (case, required, present, absent) in cases {
            for name in present {
                assert!(
                    required.iter().any(|r| r == name),
                    "{case}: {name} must be required: {required:?}"
                );
            }
            for name in absent {
                assert!(
                    !required.iter().any(|r| r == name),
                    "{case}: {name} must be optional: {required:?}"
                );
            }
        }
        assert_eq!(
            required_fields::<GetGenerationArgs>(),
            vec!["generation_id".to_string()]
        );

        for (case, schema, field, def) in [
            (
                "EmbedTextArgs",
                schema_json::<EmbedTextArgs>(),
                "provider",
                "ProviderRoutingArgs",
            ),
            (
                "RerankDocumentsArgs",
                schema_json::<RerankDocumentsArgs>(),
                "provider",
                "ProviderRoutingArgs",
            ),
            (
                "GenerateAudioArgs",
                schema_json::<GenerateAudioArgs>(),
                "voice_reference",
                "AudioInput",
            ),
        ] {
            assert_eq!(
                schema["properties"][field]["$ref"],
                json!(format!("#/$defs/{def}")),
                "{case}.{field}: {schema}"
            );
            assert!(schema["$defs"][def].is_object(), "{case}: {schema}");
        }
    }

    #[test]
    fn schema_bounds_match_runtime_limits() {
        for (case, value, want) in [
            (
                "EmbedTextArgs.input.minItems",
                prop::<EmbedTextArgs>("input")["minItems"].clone(),
                1,
            ),
            (
                "RerankDocumentsArgs.documents.minItems",
                prop::<RerankDocumentsArgs>("documents")["minItems"].clone(),
                1,
            ),
            (
                "DescribeImageArgs.images.minItems",
                prop::<DescribeImageArgs>("images")["minItems"].clone(),
                1,
            ),
            (
                "ChatCompletionArgs.top_k.minimum",
                prop::<ChatCompletionArgs>("top_k")["minimum"].clone(),
                1,
            ),
            (
                "ListModelsArgs.limit.minimum",
                prop::<ListModelsArgs>("limit")["minimum"].clone(),
                1,
            ),
            (
                "ListModelsArgs.limit.maximum",
                prop::<ListModelsArgs>("limit")["maximum"].clone(),
                1000,
            ),
            (
                "ChatCompletionArgs.max_image_dimension.maximum",
                prop::<ChatCompletionArgs>("max_image_dimension")["maximum"].clone(),
                4096,
            ),
            (
                "GenerateImageArgs.max_image_dimension.maximum",
                prop::<GenerateImageArgs>("max_image_dimension")["maximum"].clone(),
                4096,
            ),
            (
                "DescribeImageArgs.max_image_dimension.maximum",
                prop::<DescribeImageArgs>("max_image_dimension")["maximum"].clone(),
                4096,
            ),
            (
                "GenerateVideoArgs.max_image_dimension.maximum",
                prop::<GenerateVideoArgs>("max_image_dimension")["maximum"].clone(),
                4096,
            ),
        ] {
            assert_eq!(value, json!(want), "{case}");
        }
    }

    #[test]
    fn optional_params_use_scalar_types_without_a_null_default() {
        for (case, ty, want) in [
            (
                "EmbedTextArgs.dimensions",
                prop_type::<EmbedTextArgs>("dimensions"),
                "integer",
            ),
            (
                "RerankDocumentsArgs.top_n",
                prop_type::<RerankDocumentsArgs>("top_n"),
                "integer",
            ),
            (
                "GenerateImageArgs.seed",
                prop_type::<GenerateImageArgs>("seed"),
                "integer",
            ),
            (
                "GenerateImageArgs.image_size",
                prop_type::<GenerateImageArgs>("image_size"),
                "string",
            ),
            (
                "GenerateImageArgs.variants",
                prop_type::<GenerateImageArgs>("variants"),
                "integer",
            ),
            (
                "ListModelsArgs.min_context",
                prop_type::<ListModelsArgs>("min_context"),
                "integer",
            ),
            (
                "DescribeImageArgs.max_image_dimension",
                prop_type::<DescribeImageArgs>("max_image_dimension"),
                "integer",
            ),
            (
                "GenerateVideoArgs.with_audio",
                prop_type::<GenerateVideoArgs>("with_audio"),
                "boolean",
            ),
            (
                "GenerateVideoArgs.duration",
                prop_type::<GenerateVideoArgs>("duration"),
                "integer",
            ),
            (
                "GenerateVideoArgs.creativity",
                prop_type::<GenerateVideoArgs>("creativity"),
                "integer",
            ),
            (
                "GenerateVideoArgs.upscale_factor",
                prop_type::<GenerateVideoArgs>("upscale_factor"),
                "number",
            ),
            (
                "GenerateAudioArgs.speed",
                prop_type::<GenerateAudioArgs>("speed"),
                "number",
            ),
            (
                "GenerateMusicArgs.seed",
                prop_type::<GenerateMusicArgs>("seed"),
                "integer",
            ),
            (
                "ImageInput.label",
                prop_type::<ImageInput>("label"),
                "string",
            ),
        ] {
            assert_eq!(ty, json!(want), "{case}");
        }
        let seed = prop::<GenerateImageArgs>("seed");
        assert!(
            seed.get("default").is_none(),
            "expected no `default` on seed, got {seed}"
        );
    }
}
