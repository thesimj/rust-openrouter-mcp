use serde_json::{Map, Value};

use crate::openrouter::Model;

fn trim_num(v: f64) -> String {
    let s = format!("{v:.8}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

fn video_unit(key: &str) -> Option<(f64, &'static str)> {
    let task_free = key
        .strip_prefix("text_to_video_")
        .or_else(|| key.strip_prefix("image_to_video_"))
        .or_else(|| key.strip_prefix("reference_"))
        .unwrap_or(key);
    if key.starts_with("cents_per_megapixel_second") {
        Some((0.01, "/MP-s"))
    } else if task_free.starts_with("duration_seconds") {
        Some((1.0, "/s"))
    } else if key.starts_with("second_")
        || key == "second"
        || key.starts_with("cents_per_second")
        || key.starts_with("cents_per_video_output_second")
        || key == "per-video-second"
    {
        Some((0.01, "/s"))
    } else if key == "reference_images" || key == "reference_input_images" {
        Some((1.0, "/reference image"))
    } else if key == "cents_per_image_input" {
        Some((0.01, "/input image"))
    } else if key == "minimum_cents_per_generation" {
        Some((0.01, " minimum/video"))
    } else if key.starts_with("video_tokens") || key == "video_token" {
        Some((1_000_000.0, "/M vid-tok"))
    } else if key == "generate" {
        Some((1.0, "/video"))
    } else {
        None
    }
}

fn humanize_price(key: &str, raw: &str) -> Option<String> {
    let v: f64 = raw.parse().ok()?;
    if !v.is_finite() || v <= 0.0 {
        return None;
    }
    let per_m = |n: f64, unit: &str| format!("${}/M {unit}", trim_num(n * 1_000_000.0));
    Some(match key {
        "prompt" | "completion" | "input_cache_read" | "input_cache_write"
        | "internal_reasoning" | "image_token" => per_m(v, "tokens"),
        "image_output" => format!("${}/unit (see image endpoint)", trim_num(v)),
        "audio" | "audio_output" | "input_audio_cache" => per_m(v, "audio tokens"),
        "request" => format!("${}/request", trim_num(v)),
        "image" => format!("${}/image", trim_num(v)),
        "web_search" => format!("${}/call", trim_num(v)),
        k if k.starts_with("input_cache_write") => per_m(v, "tokens"),
        k => match video_unit(k) {
            Some((scale, unit)) => format!("${}{unit}", trim_num(v * scale)),
            None => format!("${}/unit (unit unknown)", trim_num(v)),
        },
    })
}

pub(crate) fn humanize_pricing(pricing: &Value) -> Option<Value> {
    let obj = pricing.as_object()?;
    let mut out = Map::new();
    for (k, val) in obj {
        if k == "discount" {
            continue;
        }
        if k == "overrides" {
            if let Some(arr) = val.as_array() {
                let hum: Vec<Value> = arr
                    .iter()
                    .filter_map(|o| {
                        let ov = o.as_object()?;
                        let mut m = Map::new();
                        let mut priced = false;
                        for (ok, oval) in ov {
                            if ok == "discount" {
                                continue;
                            }
                            if obj.contains_key(ok) {
                                if let Some(h) = oval.as_str().and_then(|s| humanize_price(ok, s)) {
                                    m.insert(ok.clone(), Value::String(h));
                                    priced = true;
                                }
                            } else {
                                m.insert(ok.clone(), oval.clone());
                            }
                        }
                        (priced && !m.is_empty()).then_some(Value::Object(m))
                    })
                    .collect();
                if !hum.is_empty() {
                    out.insert(k.clone(), Value::Array(hum));
                }
            }
            continue;
        }
        if let Some(human) = val.as_str().and_then(|s| humanize_price(k, s)) {
            out.insert(k.clone(), Value::String(human));
        }
    }
    (!out.is_empty()).then_some(Value::Object(out))
}

pub(crate) fn attach_pricing_human(obj: &mut Value) {
    if let Some(human) = obj.get("pricing").and_then(humanize_pricing)
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("pricing_human".to_string(), human);
    }
}

pub(crate) fn attach_image_pricing_human(endpoint: &mut Value) {
    let Some(lines) = endpoint.get("pricing").and_then(Value::as_array) else {
        return;
    };
    let human: Vec<Value> = lines
        .iter()
        .filter_map(|l| {
            let billable = l.get("billable")?.as_str()?;
            let cost = l.get("cost_usd")?.as_f64()?;
            if !(cost > 0.0 && cost.is_finite()) {
                return None;
            }
            let rendered = match l.get("unit").and_then(Value::as_str) {
                Some("token") => format!("${}/M tokens", trim_num(cost * 1_000_000.0)),
                Some("image") => format!("${}/image", trim_num(cost)),
                Some("megapixel") => format!("${}/MP", trim_num(cost)),
                Some("request") => format!("${}/request", trim_num(cost)),
                Some(unit) => format!("${}/{unit}", trim_num(cost)),
                None => format!("${}/unit (unit unknown)", trim_num(cost)),
            };
            let variant = match l.get("variant") {
                None | Some(Value::Null) => String::new(),
                Some(Value::String(s)) => format!(" [{s}]"),
                Some(other) => format!(" [{other}]"),
            };
            Some(Value::String(format!("{billable}{variant}: {rendered}")))
        })
        .collect();
    if !human.is_empty()
        && let Some(map) = endpoint.as_object_mut()
    {
        map.insert("pricing_human".to_string(), Value::Array(human));
    }
}

pub(crate) fn models_to_json(models: &[Model]) -> serde_json::Result<Value> {
    let mut v = serde_json::to_value(models)?;
    if let Some(arr) = v.as_array_mut() {
        for m in arr {
            attach_pricing_human(m);
        }
    }
    Ok(v)
}

/// Zero means "not priced here", not free: Lyria reports 0 token prices and bills per track.
pub(crate) fn is_zero_priced(pricing: &Value) -> bool {
    let Some(map) = pricing.as_object() else {
        return true;
    };
    map.iter()
        .filter(|(key, _)| !matches!(key.as_str(), "discount" | "overrides"))
        .all(|(_, v)| match v {
            Value::String(s) => s.trim().parse::<f64>().is_ok_and(|n| n == 0.0),
            Value::Number(n) => n.as_f64().is_some_and(|n| n == 0.0),
            _ => true,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn is_zero_priced_only_when_every_price_is_zero() {
        for (case, pricing, want) in [
            (
                "string zeros",
                json!({"prompt": "0", "completion": "0"}),
                true,
            ),
            (
                "discount and overrides ignored",
                json!({"prompt": "0", "completion": "0.0", "discount": 0.25, "overrides": {}}),
                true,
            ),
            ("numeric price", json!({"prompt": 0.0000025}), false),
            (
                "numeric zeros",
                json!({"prompt": 0, "completion": 0.0}),
                true,
            ),
            ("empty object", json!({}), true),
            ("null", Value::Null, true),
            (
                "one priced field",
                json!({"prompt": "0", "audio_output": "0.000064"}),
                false,
            ),
            ("negative sentinel", json!({"prompt": "-1"}), false),
            ("unparseable", json!({"prompt": "n/a"}), false),
        ] {
            assert_eq!(is_zero_priced(&pricing), want, "{case}");
        }
    }

    #[test]
    fn humanize_price_renders_each_unit_family_and_skips_non_positive() {
        for (key, raw, want) in [
            ("prompt", "0.000005", Some("$5/M tokens")),
            ("completion", "0.000025", Some("$25/M tokens")),
            ("input_cache_read", "0.0000005", Some("$0.5/M tokens")),
            ("input_cache_write", "0.0000125", Some("$12.5/M tokens")),
            ("input_cache_write_1h", "0.00002", Some("$20/M tokens")),
            ("image", "0.01", Some("$0.01/image")),
            (
                "image_output",
                "0.0000119760479041916",
                Some("$0.00001198/unit (see image endpoint)"),
            ),
            (
                "image_output",
                "0.00006",
                Some("$0.00006/unit (see image endpoint)"),
            ),
            ("request", "0.01", Some("$0.01/request")),
            ("video_tokens", "0.000007", Some("$7/M vid-tok")),
            ("duration_seconds", "0.12", Some("$0.12/s")),
            ("second_with_audio", "5", Some("$0.05/s")),
            (
                "cents_per_megapixel_second_precise",
                "7.5",
                Some("$0.075/MP-s"),
            ),
            (
                "cents_per_megapixel_second_creative",
                "10.5",
                Some("$0.105/MP-s"),
            ),
            ("cents_per_video_output_second_1080p", "25", Some("$0.25/s")),
            ("cents_per_video_output_second_480p", "8", Some("$0.08/s")),
            ("cents_per_image_input", "1", Some("$0.01/input image")),
            (
                "minimum_cents_per_generation",
                "56",
                Some("$0.56 minimum/video"),
            ),
            (
                "text_to_video_duration_seconds_720p",
                "0.112",
                Some("$0.112/s"),
            ),
            (
                "image_to_video_duration_seconds_1080p",
                "0.084",
                Some("$0.084/s"),
            ),
            ("duration_seconds_with_audio_4k", "0.30", Some("$0.3/s")),
            ("reference_duration_seconds_480p", "0.07", Some("$0.07/s")),
            ("reference_images", "0.04", Some("$0.04/reference image")),
            (
                "reference_input_images",
                "0.04",
                Some("$0.04/reference image"),
            ),
            (
                "unrecognized_second_unit",
                "2",
                Some("$2/unit (unit unknown)"),
            ),
            ("prompt", "0", None),
            ("prompt", "-1", None),
            ("prompt", "NaN", None),
            ("prompt", "abc", None),
        ] {
            assert_eq!(humanize_price(key, raw).as_deref(), want, "{key}={raw}");
        }
    }

    #[test]
    fn humanize_pricing_renders_priced_fields_and_priced_overrides_only() {
        for (case, pricing, want) in [
            (
                "discount and zero dropped",
                json!({"prompt": "0.000005", "completion": "0", "discount": 0.5}),
                Some(json!({"prompt": "$5/M tokens"})),
            ),
            (
                "overrides schedule keeps its conditions",
                json!({
                    "prompt": "0.000005",
                    "overrides": [
                        {"min_prompt_tokens": 200000, "prompt": "0.00001"},
                        {"start_time": "18:30", "end_time": "23:30", "prompt": "0.0000025"}
                    ]
                }),
                Some(json!({
                    "prompt": "$5/M tokens",
                    "overrides": [
                        {"min_prompt_tokens": 200000, "prompt": "$10/M tokens"},
                        {"start_time": "18:30", "end_time": "23:30", "prompt": "$2.5/M tokens"}
                    ]
                })),
            ),
            (
                "string conditions are never priced and priceless overrides drop",
                json!({
                    "prompt": "0.000005",
                    "overrides": [
                        {"min_prompt_tokens": "200000", "hours": "18", "prompt": "0.00001"},
                        {"prompt": "0", "completion": "-1"},
                        {"condition": "peak_hours"}
                    ]
                }),
                Some(json!({
                    "prompt": "$5/M tokens",
                    "overrides": [
                        {"min_prompt_tokens": "200000", "hours": "18", "prompt": "$10/M tokens"}
                    ]
                })),
            ),
            (
                "only unpriced overrides",
                json!({"overrides": [{"condition": "peak_hours"}]}),
                None,
            ),
        ] {
            assert_eq!(humanize_pricing(&pricing), want, "{case}");
        }
    }

    #[test]
    fn attach_image_pricing_human_renders_positive_cost_lines_by_explicit_unit() {
        for (case, mut endpoint, want) in [
            (
                "image and token units, zero and negative dropped",
                json!({
                    "provider_name": "OpenAI",
                    "pricing": [
                        {"billable": "output_image", "unit": "image", "cost_usd": 0.00004},
                        {"billable": "input_text_tokens", "unit": "token", "cost_usd": 0.000005},
                        {"billable": "zeroed_tokens", "cost_usd": 0.0},
                        {"billable": "weird", "cost_usd": -1.0}
                    ]
                }),
                Some(json!([
                    "output_image: $0.00004/image",
                    "input_text_tokens: $5/M tokens"
                ])),
            ),
            (
                "unit beats billable name and variants are kept",
                json!({"pricing": [
                    {"billable": "output_image", "unit": "token", "cost_usd": 0.00003, "variant": "high"},
                    {"billable": "input_text", "unit": "token", "cost_usd": 0.000005},
                    {"billable": "input_image", "unit": "megapixel", "cost_usd": 0.02},
                    {"billable": "output_image", "cost_usd": 0.1}
                ]}),
                Some(json!([
                    "output_image [high]: $30/M tokens",
                    "input_text: $5/M tokens",
                    "input_image: $0.02/MP",
                    "output_image: $0.1/unit (unit unknown)"
                ])),
            ),
            ("no pricing", json!({"provider_name": "X"}), None),
        ] {
            attach_image_pricing_human(&mut endpoint);
            assert_eq!(endpoint.get("pricing_human").cloned(), want, "{case}");
        }
    }

    #[test]
    fn catalog_round_trip_preserves_one_hour_cache_write_pricing() {
        let model: Model = serde_json::from_value(json!({
            "id":"anthropic/example", "pricing":{"input_cache_write_1h":"0.00001"}
        }))
        .unwrap();
        let output = models_to_json(&[model]).unwrap();
        assert_eq!(output[0]["pricing"]["input_cache_write_1h"], "0.00001");
        assert_eq!(
            output[0]["pricing_human"]["input_cache_write_1h"],
            "$10/M tokens"
        );
    }
}
