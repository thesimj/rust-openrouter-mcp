use std::collections::BTreeMap;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde_json::{Value, json};
use std::sync::{Mutex, MutexGuard, PoisonError};

#[derive(Default)]
struct ModelStats {
    requests: u64,
    images_generated: u64,
    videos_generated: u64,
    audio_files: u64,
    actual_cost_usd: f64,
    unknown_cost_count: u64,
}

struct Inner {
    started_at: DateTime<Utc>,
    requests_total: u64,
    requests_failed: u64,
    image_generations: u64,
    images_generated: u64,
    text_generations: u64,
    video_generations: u64,
    videos_generated: u64,
    audio_generations: u64,
    audio_files: u64,
    actual_cost_usd: f64,
    unknown_cost_count: u64,
    by_model: BTreeMap<String, ModelStats>,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            started_at: Utc::now(),
            requests_total: 0,
            requests_failed: 0,
            image_generations: 0,
            images_generated: 0,
            text_generations: 0,
            video_generations: 0,
            videos_generated: 0,
            audio_generations: 0,
            audio_files: 0,
            actual_cost_usd: 0.0,
            unknown_cost_count: 0,
            by_model: BTreeMap::new(),
        }
    }
}

impl Inner {
    fn record_failed_receipt(&mut self, model: &str, error: &anyhow::Error) {
        if let Some(receipt) = crate::billing::Receipt::from_error(error) {
            self.account_cost(model, receipt.cost);
        }
    }

    fn account_cost(&mut self, model: &str, cost: Option<f64>) -> &mut ModelStats {
        let mut totals = crate::billing::Totals::default();
        totals.add_cost(cost);
        self.account_totals(model, &totals)
    }

    fn account_totals(&mut self, model: &str, totals: &crate::billing::Totals) -> &mut ModelStats {
        self.actual_cost_usd += totals.cost;
        self.unknown_cost_count += totals.unknown;
        let m = self.by_model.entry(model.to_string()).or_default();
        m.actual_cost_usd += totals.cost;
        m.unknown_cost_count += totals.unknown;
        m
    }

    fn record_failure(&mut self, model: &str, error: &anyhow::Error) {
        self.requests_total += 1;
        self.requests_failed += 1;
        self.by_model.entry(model.to_string()).or_default().requests += 1;
        self.record_failed_receipt(model, error);
    }
}

fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

#[derive(Clone)]
pub struct UsageStats {
    inner: Arc<Mutex<Inner>>,
}

impl Default for UsageStats {
    fn default() -> Self {
        Self::new()
    }
}

impl UsageStats {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner::default())),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn record_image_job(
        &self,
        model: &str,
        variants: u64,
        images: u64,
        billing: &crate::billing::Totals,
    ) {
        let mut s = self.lock();
        s.requests_total += variants;
        s.requests_failed += variants.saturating_sub(images);
        s.image_generations += variants;
        s.images_generated += images;
        let m = s.account_totals(model, billing);
        m.requests += variants;
        m.images_generated += images;
    }

    pub fn record_text(&self, model: &str, cost: Option<f64>) {
        let mut s = self.lock();
        s.requests_total += 1;
        s.text_generations += 1;
        s.account_cost(model, cost).requests += 1;
    }

    pub fn record_video(&self, model: &str, clips: u64, receipt: Option<&crate::billing::Receipt>) {
        let mut s = self.lock();
        s.requests_total += 1;
        s.video_generations += 1;
        if clips == 0 {
            s.requests_failed += 1;
        }
        s.videos_generated += clips;
        let m = match receipt {
            Some(receipt) => s.account_cost(model, receipt.cost),
            None => s.by_model.entry(model.to_string()).or_default(),
        };
        m.requests += 1;
        m.videos_generated += clips;
    }

    pub fn record_audio(&self, model: &str, cost: Option<f64>) {
        let mut s = self.lock();
        s.requests_total += 1;
        s.audio_generations += 1;
        s.audio_files += 1;
        let m = s.account_cost(model, cost);
        m.requests += 1;
        m.audio_files += 1;
    }

    pub fn record_lookup(&self, success: bool) {
        let mut s = self.lock();
        s.requests_total += 1;
        if !success {
            s.requests_failed += 1;
        }
    }

    pub fn record_text_failure(&self, model: &str, error: &anyhow::Error) {
        self.lock().record_failure(model, error);
    }

    pub fn record_audio_failure(&self, model: &str, error: &anyhow::Error) {
        let mut s = self.lock();
        s.audio_generations += 1;
        s.record_failure(model, error);
    }

    pub fn snapshot(&self) -> Value {
        let s = self.lock();
        let uptime = (Utc::now() - s.started_at).num_seconds().max(0);
        let by_model: serde_json::Map<String, Value> = s
            .by_model
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    json!({
                        "requests": v.requests,
                        "images_generated": v.images_generated,
                        "videos_generated": v.videos_generated,
                        "audio_files": v.audio_files,
                        "actual_cost_usd": round6(v.actual_cost_usd),
                        "unknown_cost_count": v.unknown_cost_count,
                    }),
                )
            })
            .collect();
        json!({
            "version": env!("CARGO_PKG_VERSION"),
            "started_at": s.started_at.to_rfc3339(),
            "uptime_seconds": uptime,
            "requests_total": s.requests_total,
            "requests_failed": s.requests_failed,
            "image_generations": s.image_generations,
            "images_generated": s.images_generated,
            "text_generations": s.text_generations,
            "video_generations": s.video_generations,
            "videos_generated": s.videos_generated,
            "audio_generations": s.audio_generations,
            "audio_files": s.audio_files,
            "actual_cost_usd": round6(s.actual_cost_usd),
            "unknown_cost_count": s.unknown_cost_count,
            "by_model": by_model,
        })
    }

    pub fn reset(&self) {
        *self.lock() = Inner::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::billing::Receipt;

    #[test]
    fn snapshot_aggregates_by_model_rounds_costs_and_reset_clears_it() {
        let stats = UsageStats::new();
        let totals = |cost, unknown| crate::billing::Totals { cost, unknown };
        stats.record_image_job("model-a", 4, 3, &totals(0.20, 1));
        stats.record_image_job("model-b", 1, 1, &totals(0.04, 0));
        stats.record_text("jev", Some(0.000022428));
        stats.record_lookup(true);
        stats.record_lookup(false);

        let s = stats.snapshot();
        assert_eq!(s["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(s["requests_total"], 8);
        assert_eq!(s["requests_failed"], 2);
        assert_eq!(s["images_generated"], 4);
        assert_eq!(s["text_generations"], 1);
        assert_eq!(s["unknown_cost_count"], 1);
        assert_eq!(s["actual_cost_usd"], 0.240022);
        assert_eq!(s["by_model"]["model-a"]["images_generated"], 3);
        assert_eq!(s["by_model"]["model-b"]["actual_cost_usd"], 0.04);
        assert_eq!(s["by_model"]["jev"]["actual_cost_usd"], 0.000022);
        let models: Vec<&String> = s["by_model"].as_object().unwrap().keys().collect();
        assert_eq!(models, ["jev", "model-a", "model-b"]);

        stats.record_text("chat", Some(0.2));
        stats.record_text("chat", Some(0.04));
        assert_eq!(
            stats.snapshot()["by_model"]["chat"]["actual_cost_usd"],
            0.24
        );

        stats.reset();
        let s = stats.snapshot();
        assert_eq!(s["requests_total"], 0);
        assert_eq!(s["actual_cost_usd"], 0.0);
        assert!(s["by_model"].as_object().unwrap().is_empty());
    }

    #[test]
    fn text_calls_count_successes_and_keep_failure_receipts_without_double_counting() {
        let stats = UsageStats::new();
        stats.record_text("vision-a", Some(0.002));
        stats.record_text("vision-a", None);
        let billed = anyhow::anyhow!("empty answer").context(Receipt {
            cost: Some(0.02),
            generation_id: None,
        });
        stats.record_text_failure("chat", &billed);
        stats.record_text_failure("chat", &anyhow::anyhow!("connection reset"));

        let s = stats.snapshot();
        assert_eq!(s["requests_total"], 4);
        assert_eq!(s["requests_failed"], 2);
        assert_eq!(s["text_generations"], 2);
        assert_eq!(s["unknown_cost_count"], 1);
        assert_eq!(s["actual_cost_usd"], 0.022);
        assert_eq!(s["by_model"]["vision-a"]["requests"], 2);
        assert_eq!(s["by_model"]["chat"]["requests"], 2);
        assert_eq!(s["by_model"]["chat"]["actual_cost_usd"], 0.02);
    }

    #[test]
    fn video_billing_is_per_request_and_survives_failed_delivery() {
        let stats = UsageStats::new();
        stats.record_video(
            "video",
            2,
            Some(&Receipt {
                cost: Some(0.9),
                generation_id: None,
            }),
        );
        stats.record_video(
            "video",
            0,
            Some(&Receipt {
                cost: Some(0.4),
                generation_id: None,
            }),
        );
        stats.record_video("video", 0, Some(&Receipt::default()));
        let output = stats.snapshot();
        assert_eq!(output["requests_total"], 3);
        assert_eq!(output["requests_failed"], 2);
        assert_eq!(output["videos_generated"], 2);
        assert_eq!(output["actual_cost_usd"], 1.3);
        assert_eq!(output["unknown_cost_count"], 1);
        assert_eq!(output["by_model"]["video"]["actual_cost_usd"], 1.3);
    }

    #[test]
    fn failed_audio_generation_keeps_receipt_and_counts_no_file() {
        let stats = UsageStats::new();
        let billed = anyhow::anyhow!("no audio").context(Receipt {
            cost: Some(0.04),
            generation_id: Some("gen-music".into()),
        });
        stats.record_audio_failure("lyria", &billed);
        let unknown = anyhow::anyhow!("no audio").context(Receipt::default());
        stats.record_audio_failure("lyria", &unknown);
        let output = stats.snapshot();
        assert_eq!(output["requests_total"], 2);
        assert_eq!(output["requests_failed"], 2);
        assert_eq!(output["audio_generations"], 2);
        assert_eq!(output["audio_files"], 0);
        assert_eq!(output["actual_cost_usd"], 0.04);
        assert_eq!(output["unknown_cost_count"], 1);
        assert_eq!(output["by_model"]["lyria"]["requests"], 2);
        assert_eq!(output["by_model"]["lyria"]["audio_files"], 0);
    }
}
