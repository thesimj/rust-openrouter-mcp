use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize)]
pub struct KeyInfoResponse {
    pub data: KeyInfo,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct KeyInfo {
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub creator_user_id: Option<String>,
    #[serde(default)]
    pub is_free_tier: Option<bool>,
    /// Deprecated upstream alias of `is_management_key`.
    #[serde(default)]
    pub is_provisioning_key: Option<bool>,
    #[serde(default)]
    pub is_management_key: Option<bool>,
    #[serde(default)]
    pub limit: Option<f64>,
    #[serde(default)]
    pub limit_remaining: Option<f64>,
    #[serde(default)]
    pub budgets: Option<Vec<KeyBudget>>,
    #[serde(default)]
    pub effective_budget: Option<KeyBudget>,
    #[serde(default)]
    pub usage: Option<f64>,
    #[serde(default)]
    pub usage_daily: Option<f64>,
    #[serde(default)]
    pub usage_weekly: Option<f64>,
    #[serde(default)]
    pub usage_monthly: Option<f64>,
    #[serde(default)]
    pub byok_usage: Option<f64>,
    #[serde(default)]
    pub rate_limit: Option<RateLimit>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct KeyBudget {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub limit_usd: Option<f64>,
    #[serde(default)]
    pub spend_usd: Option<f64>,
    #[serde(default)]
    pub remaining_usd: Option<f64>,
    #[serde(default)]
    pub reset_interval: Option<String>,
    #[serde(default)]
    pub resets_at: Option<String>,
    #[serde(default)]
    pub include_byok: Option<bool>,
}

/// Deprecated upstream; `requests` is -1 for no limit.
#[derive(Debug, Deserialize, Serialize)]
pub struct RateLimit {
    #[serde(default)]
    pub requests: Option<i64>,
    #[serde(default)]
    pub interval: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct CreditsResponse {
    pub data: Credits,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Credits {
    #[serde(default)]
    pub total_credits: Option<f64>,
    #[serde(default)]
    pub total_usage: Option<f64>,
    #[serde(skip_deserializing)]
    pub remaining: Option<f64>,
}

impl Credits {
    pub fn with_remaining(mut self) -> Self {
        self.remaining = match (self.total_credits, self.total_usage) {
            (Some(c), Some(u)) => Some(c - u),
            _ => None,
        };
        self
    }
}
