//! Brokered Google Gemini quota & rate-limit snapshot fetcher for `oms usage` / `/usage`
//! (RFC-0001 R19, B5, RFC-0002 `CS-34`, `CS-37`, `CS-54`).
//!
//! Supports both:
//! - **Active brokered fetching** via [`GoogleQuotaFetcher`] over [`HttpCredentialBroker`] using
//!   opaque [`oms_contracts::SecretHandleId`] (zero raw keys in URLs, headers, errors, or `Debug`),
//!   targeting Google AI's per-user quota endpoint (`/v1alpha:getUsagePerUserQuota`), Cloud Code
//!   Assist quota summary (`/v1internal:retrieveUserQuotaSummary`), or model-endpoint rate-limit
//!   probes (`GET {base}/models/{model}`).
//! - **Passive snapshot capture** from live inference HTTP response headers (`x-ratelimit-*`,
//!   `retry-after`, `retry-after-ms`) and `429 RESOURCE_EXHAUSTED` `google.rpc.QuotaFailure` /
//!   `RetryInfo` error payloads.

mod parse;
mod time;

use std::{collections::BTreeMap, fmt, sync::Arc};

use oms_contracts::{CredentialScope, HttpBrokerRequest, ProviderAccountAffinity};
use oms_provider_support::retry::{RetryableHttpOutcome, classify_http_response};
use oms_sdk::HttpCredentialBroker;
use serde::{Deserialize, Serialize};
use url::Url;

pub use self::{
    parse::{
        parse_google_per_user_quota_json, parse_google_quota_error_body,
        parse_google_quota_summary_json, parse_google_rate_limit_headers,
    },
    time::{parse_google_duration_ms, parse_iso8601_utc_unix_ms},
};
use crate::{
    config::{
        Clock, EpochProvider, GoogleAuthMode, GoogleGeminiConfig, MAX_API_BASE_URL_LEN,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock, parse_and_validate_raw_url,
        validate_model_id,
    },
    error::{ERROR_FORMAT, GoogleError},
};

/// Maximum number of normalized quota windows retained in one [`GoogleQuotaSnapshot`] (`CS-37`).
pub const MAX_QUOTA_WINDOWS: usize = 64;

/// Maximum number of per-model usage shares retained in one [`GoogleQuotaWindow`] (`CS-37`).
pub const MAX_QUOTA_MODEL_SHARES: usize = 128;

/// Maximum number of `google.rpc.QuotaFailure` violations retained in one snapshot (`CS-37`).
pub const MAX_QUOTA_VIOLATIONS: usize = 32;

/// Maximum response body size in bytes accepted by [`GoogleQuotaFetcher`] (`CS-37`).
pub const MAX_QUOTA_BODY_BYTES: usize = 1_048_576;

/// Google AI per-user quota endpoint path (OAuth `generative-language.peruserquota` scope).
pub const GOOGLE_PER_USER_QUOTA_PATH: &str = "/v1alpha:getUsagePerUserQuota";

/// Cloud Code Assist quota summary endpoint path.
pub const GOOGLE_QUOTA_SUMMARY_PATH: &str = "/v1internal:retrieveUserQuotaSummary";

/// Utilization percentage threshold at or above which a window is classified as
/// [`GoogleQuotaStatus::Warning`].
pub const QUOTA_WARNING_USED_PCT: f64 = 80.0;

/// Health classification for a quota window or aggregate snapshot.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum GoogleQuotaStatus {
    /// Quota headroom is healthy.
    Ok,
    /// Utilization reached or exceeded the warning threshold (`>= 80%`).
    Warning,
    /// Quota is exhausted (`remaining == 0` or `used_pct >= 100%`).
    Exhausted,
    /// Quota state could not be determined.
    #[default]
    Unknown,
}

/// Measurement unit for a [`GoogleQuotaWindow`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoogleQuotaUnit {
    Percent,
    Requests,
    Tokens,
    #[default]
    Unknown,
}

/// Provenance of a [`GoogleQuotaSnapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoogleQuotaSource {
    /// Active fetch from `/v1alpha:getUsagePerUserQuota`.
    PerUserQuotaEndpoint,
    /// Active fetch from `/v1internal:retrieveUserQuotaSummary` or `fetchAvailableModels`.
    QuotaSummaryEndpoint,
    /// Parsed from HTTP response rate-limit headers (`x-ratelimit-*`, `retry-after`).
    ResponseHeaders,
    /// Parsed from an HTTP `429` / `RESOURCE_EXHAUSTED` `google.rpc.QuotaFailure` payload.
    QuotaFailureError,
}

/// Informational per-model share of a shared quota allowance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoogleQuotaModelUsage {
    pub model_id: String,
    pub used_pct: f64,
}

/// Normalized quota or rate-limit window captured for a Google account or model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoogleQuotaWindow {
    /// Stable window identifier (e.g. `"requests"`, `"tokens"`, `"monthly"`, `"daily"`).
    pub id: String,
    /// Human-readable label for `oms usage` / `/usage`.
    pub label: String,
    /// Measurement unit for `limit` / `remaining` / `used`.
    pub unit: GoogleQuotaUnit,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used: Option<u64>,
    /// Utilization percentage in `[0.0, 100.0]`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub used_pct: Option<f64>,
    /// Remaining headroom percentage in `[0.0, 100.0]`, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_pct: Option<f64>,
    /// Absolute window reset time in Unix epoch milliseconds, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resets_at_unix_ms: Option<u64>,
    /// Relative retry delay in milliseconds, when reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Classified quota status for this window.
    pub status: GoogleQuotaStatus,
    /// Optional model identifier scoping this bucket.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional informational breakdown across models sharing this allowance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub model_usages: Vec<GoogleQuotaModelUsage>,
}

/// Structured `google.rpc.QuotaFailure` violation extracted from a `429` error payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleQuotaViolation {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_metric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quota_value: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// `true` when the quota ID indicates a daily/weekly/monthly allowance rather than a per-minute
    /// burst throttle.
    pub is_allowance_limit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// Normalized quota and rate-limit snapshot for a Google Gemini account (`oms usage` / `/usage`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GoogleQuotaSnapshot {
    /// Canonical OMS provider module ID (`"oms/provider-google"`).
    pub provider: String,
    /// Account affinity tag identifying the credential without exposing raw secrets.
    pub account_affinity: ProviderAccountAffinity,
    /// Snapshot capture timestamp in Unix epoch milliseconds.
    pub fetched_at_unix_ms: u64,
    /// Source from which this snapshot was derived.
    pub source: GoogleQuotaSource,
    /// HTTP status observed on the source response, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    /// Scrubbed Google request correlation ID (`x-goog-request-id` / `x-request-id`), if present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_id: Option<String>,
    /// Server-reported retry delay in milliseconds (`Retry-After` / `retry-after-ms` / `RetryInfo`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Aggregate status across all windows and violations.
    pub status: GoogleQuotaStatus,
    /// Normalized rate-limit / quota windows (bounded by [`MAX_QUOTA_WINDOWS`]).
    #[serde(default)]
    pub windows: Vec<GoogleQuotaWindow>,
    /// Structured `QuotaFailure` violations, if derived from a `429` error payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub violations: Vec<GoogleQuotaViolation>,
}

impl GoogleQuotaSnapshot {
    /// Worst observed utilization percentage across all windows (`[0.0, 100.0]`), suitable for
    /// feeding `oms usage` / `/usage` and account pool ranking.
    pub fn max_used_pct(&self) -> Option<f64> {
        self.windows
            .iter()
            .filter_map(|window| window.used_pct)
            .filter(|pct| pct.is_finite())
            .map(|pct| pct.clamp(0.0, 100.0))
            .reduce(f64::max)
    }

    /// Lowest remaining headroom percentage across all windows (`[0.0, 100.0]`).
    pub fn min_remaining_pct(&self) -> Option<f64> {
        self.windows
            .iter()
            .filter_map(|window| window.remaining_pct)
            .filter(|pct| pct.is_finite())
            .map(|pct| pct.clamp(0.0, 100.0))
            .reduce(f64::min)
    }

    /// Earliest window reset timestamp in Unix epoch milliseconds across all windows.
    pub fn earliest_reset_unix_ms(&self) -> Option<u64> {
        self.windows
            .iter()
            .filter_map(|window| window.resets_at_unix_ms)
            .min()
    }

    /// Returns `true` when the aggregate snapshot or any window is exhausted.
    pub fn is_exhausted(&self) -> bool {
        self.status == GoogleQuotaStatus::Exhausted
            || self
                .windows
                .iter()
                .any(|window| window.status == GoogleQuotaStatus::Exhausted)
    }

    /// Returns `true` when any violation or window reports a zero quota (`limit == 0` or
    /// `quotaValue == 0`), indicating plan ineligibility rather than a transient throttle.
    pub fn has_zero_quota_refusal(&self) -> bool {
        self.violations
            .iter()
            .any(|violation| violation.quota_value == Some(0))
            || self.windows.iter().any(|window| window.limit == Some(0))
    }
}

/// Callback subscribed to live [`GoogleQuotaSnapshot`] updates captured during provider turns.
pub type QuotaObserver = Arc<dyn Fn(&GoogleQuotaSnapshot) + Send + Sync>;

/// Endpoint strategy used by [`GoogleQuotaFetcher::fetch_quota`].
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum GoogleQuotaEndpoint {
    /// Automatically choose [`Self::PerUserQuota`] for [`GoogleAuthMode::OAuthBearer`] and
    /// [`Self::ModelProbe`] for [`GoogleAuthMode::ApiKeyHeader`].
    #[default]
    Auto,
    /// `GET {origin}/v1alpha:getUsagePerUserQuota` (Google AI per-user OAuth quota).
    PerUserQuota,
    /// `POST {origin}/v1internal:retrieveUserQuotaSummary` (Cloud Code Assist quota summary).
    QuotaSummary {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        project_id: Option<String>,
    },
    /// `GET {base}/models/{model}` lightweight probe capturing response rate-limit headers and
    /// `429 QuotaFailure` details.
    ModelProbe,
    /// Explicitly validated custom quota URL (must pass `R19` URL safety checks).
    CustomUrl { url: String },
}

impl fmt::Debug for GoogleQuotaEndpoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => formatter.write_str("Auto"),
            Self::PerUserQuota => formatter.write_str("PerUserQuota"),
            Self::QuotaSummary { project_id } => formatter
                .debug_struct("QuotaSummary")
                .field("project_id", project_id)
                .finish(),
            Self::ModelProbe => formatter.write_str("ModelProbe"),
            Self::CustomUrl { .. } => formatter
                .debug_struct("CustomUrl")
                .field("url", &"[REDACTED]")
                .finish(),
        }
    }
}

/// Brokered quota fetcher capturing Google Gemini rate-limit and quota snapshots for `oms usage`
/// and `/usage` without ever touching raw credentials (`R19`, `B5`).
pub struct GoogleQuotaFetcher {
    config: GoogleGeminiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    endpoint: GoogleQuotaEndpoint,
}

impl fmt::Debug for GoogleQuotaFetcher {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleQuotaFetcher")
            .field("model", &self.config.model)
            .field("auth_mode", &self.config.auth_mode)
            .field("account_affinity", &self.config.account_affinity)
            .field("secret_handle", &self.config.secret_handle)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

impl GoogleQuotaFetcher {
    /// Construct a validated [`GoogleQuotaFetcher`] using the host [`HttpCredentialBroker`].
    pub fn new(
        config: GoogleGeminiConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, GoogleError> {
        config.validate()?;
        Ok(Self::from_validated(
            config,
            http_broker,
            Arc::new(StaticEpochProvider::default()),
            Arc::new(SystemClock),
        ))
    }

    pub(crate) const fn from_validated(
        config: GoogleGeminiConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
        epoch_provider: Arc<dyn EpochProvider>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            config,
            http_broker,
            epoch_provider,
            clock,
            endpoint: GoogleQuotaEndpoint::Auto,
        }
    }

    /// Supply a live [`EpochProvider`] stamped onto every brokered HTTP request.
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g. [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Select the [`GoogleQuotaEndpoint`] strategy used by [`Self::fetch_quota`].
    pub fn with_endpoint(mut self, endpoint: GoogleQuotaEndpoint) -> Self {
        self.endpoint = endpoint;
        self
    }

    /// Build the brokered [`HttpBrokerRequest`] for the configured quota endpoint.
    pub fn build_http_request(&self) -> Result<HttpBrokerRequest, GoogleError> {
        let (method, url, body) = self.resolve_request_spec()?;
        let mut headers = BTreeMap::new();
        headers.insert("accept".to_owned(), "application/json".to_owned());
        if method == "POST" {
            headers.insert("content-type".to_owned(), "application/json".to_owned());
        }
        let epochs = self.epoch_provider.current_epochs();

        Ok(HttpBrokerRequest {
            method: method.to_owned(),
            url,
            headers,
            body,
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_mode.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_mode
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Execute a brokered quota query and return the normalized [`GoogleQuotaSnapshot`].
    ///
    /// On HTTP `429`, returns a populated `Exhausted` snapshot when `QuotaFailure` details or
    /// rate-limit headers are present; other non-2xx statuses fail closed with
    /// [`GoogleError::HttpStatus`].
    pub async fn fetch_quota(&self) -> Result<GoogleQuotaSnapshot, GoogleError> {
        let req = self.build_http_request()?;
        let response = self
            .http_broker
            .execute_http(req)
            .await
            .map_err(GoogleError::Broker)?;
        let now_ms = self.clock.now_unix_ms();

        if response.body.len() > MAX_QUOTA_BODY_BYTES {
            return Err(GoogleError::MalformedResponse(format!(
                "Google quota response body length {} exceeds maximum allowed {} bytes",
                response.body.len(),
                MAX_QUOTA_BODY_BYTES
            )));
        }

        let status = response.status;
        if !(200..300).contains(&status) {
            if status == 429 {
                if let Some(snapshot) = parse_google_quota_error_body(
                    &response.body,
                    &response.headers,
                    self.config.account_affinity.clone(),
                    now_ms,
                    status,
                ) {
                    return Ok(snapshot);
                }
            }
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&response.body);
            let (retryable, retry_after) =
                match classify_http_response(status, &response.headers, now_ms) {
                    RetryableHttpOutcome::Retryable { retry_after, .. } => (
                        true,
                        retry_after
                            .or_else(|| crate::provider::parse_google_retry_delay(&response.body)),
                    ),
                    RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                        (false, None)
                    }
                };
            return Err(GoogleError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
                retryable,
                retry_after,
            });
        }

        let resolved_mode = self.effective_endpoint_mode();
        match resolved_mode {
            EffectiveEndpointMode::PerUserQuota => {
                let mut snapshot = parse_google_per_user_quota_json(
                    &response.body,
                    self.config.account_affinity.clone(),
                    now_ms,
                )?;
                snapshot.http_status = Some(status);
                merge_response_header_metadata(&mut snapshot, &response.headers, now_ms);
                Ok(snapshot)
            }
            EffectiveEndpointMode::QuotaSummary => {
                let mut snapshot = parse_google_quota_summary_json(
                    &response.body,
                    self.config.account_affinity.clone(),
                    now_ms,
                )?;
                snapshot.http_status = Some(status);
                merge_response_header_metadata(&mut snapshot, &response.headers, now_ms);
                Ok(snapshot)
            }
            EffectiveEndpointMode::ModelProbe => {
                if let Some(snapshot) = parse_google_rate_limit_headers(
                    &response.headers,
                    self.config.account_affinity.clone(),
                    now_ms,
                    Some(status),
                ) {
                    return Ok(snapshot);
                }
                Ok(GoogleQuotaSnapshot {
                    provider: PROVIDER_MODULE_ID.to_owned(),
                    account_affinity: self.config.account_affinity.clone(),
                    fetched_at_unix_ms: now_ms,
                    source: GoogleQuotaSource::ResponseHeaders,
                    http_status: Some(status),
                    request_id: extract_request_id(&response.headers),
                    retry_after_ms: None,
                    status: GoogleQuotaStatus::Ok,
                    windows: Vec::new(),
                    violations: Vec::new(),
                })
            }
            EffectiveEndpointMode::Custom => {
                if let Ok(mut snapshot) = parse_google_per_user_quota_json(
                    &response.body,
                    self.config.account_affinity.clone(),
                    now_ms,
                ) {
                    snapshot.http_status = Some(status);
                    merge_response_header_metadata(&mut snapshot, &response.headers, now_ms);
                    return Ok(snapshot);
                }
                if let Ok(mut snapshot) = parse_google_quota_summary_json(
                    &response.body,
                    self.config.account_affinity.clone(),
                    now_ms,
                ) {
                    snapshot.http_status = Some(status);
                    merge_response_header_metadata(&mut snapshot, &response.headers, now_ms);
                    return Ok(snapshot);
                }
                if let Some(snapshot) = parse_google_rate_limit_headers(
                    &response.headers,
                    self.config.account_affinity.clone(),
                    now_ms,
                    Some(status),
                ) {
                    return Ok(snapshot);
                }
                Err(GoogleError::MalformedResponse(
                    "Google quota endpoint response did not match any known quota schema or rate-limit header format"
                        .to_owned(),
                ))
            }
        }
    }

    fn effective_endpoint_mode(&self) -> EffectiveEndpointMode {
        match &self.endpoint {
            GoogleQuotaEndpoint::Auto => match self.config.auth_mode {
                GoogleAuthMode::OAuthBearer => EffectiveEndpointMode::PerUserQuota,
                GoogleAuthMode::ApiKeyHeader => EffectiveEndpointMode::ModelProbe,
            },
            GoogleQuotaEndpoint::PerUserQuota => EffectiveEndpointMode::PerUserQuota,
            GoogleQuotaEndpoint::QuotaSummary { .. } => EffectiveEndpointMode::QuotaSummary,
            GoogleQuotaEndpoint::ModelProbe => EffectiveEndpointMode::ModelProbe,
            GoogleQuotaEndpoint::CustomUrl { .. } => EffectiveEndpointMode::Custom,
        }
    }

    fn resolve_request_spec(&self) -> Result<(&'static str, String, Vec<u8>), GoogleError> {
        let base_url = parse_and_validate_raw_url(
            &self.config.api_base_url,
            MAX_API_BASE_URL_LEN,
            "api_base_url",
        )?;
        let origin = url_origin_prefix(&base_url)?;

        match &self.endpoint {
            GoogleQuotaEndpoint::Auto => match self.config.auth_mode {
                GoogleAuthMode::OAuthBearer => Ok((
                    "GET",
                    format!("{origin}{GOOGLE_PER_USER_QUOTA_PATH}"),
                    Vec::new(),
                )),
                GoogleAuthMode::ApiKeyHeader => self.resolve_model_probe_spec(&base_url),
            },
            GoogleQuotaEndpoint::PerUserQuota => Ok((
                "GET",
                format!("{origin}{GOOGLE_PER_USER_QUOTA_PATH}"),
                Vec::new(),
            )),
            GoogleQuotaEndpoint::QuotaSummary { project_id } => {
                let body = match project_id
                    .as_deref()
                    .map(str::trim)
                    .filter(|val| !val.is_empty())
                {
                    Some(project) => serde_json::to_vec(&serde_json::json!({ "project": project }))
                        .map_err(|error| GoogleError::Json(error.to_string()))?,
                    None => b"{}".to_vec(),
                };
                Ok(("POST", format!("{origin}{GOOGLE_QUOTA_SUMMARY_PATH}"), body))
            }
            GoogleQuotaEndpoint::ModelProbe => self.resolve_model_probe_spec(&base_url),
            GoogleQuotaEndpoint::CustomUrl { url } => {
                let validated =
                    parse_and_validate_raw_url(url, MAX_API_BASE_URL_LEN, "quota_endpoint_url")?;
                Ok(("GET", validated.to_string(), Vec::new()))
            }
        }
    }

    fn resolve_model_probe_spec(
        &self,
        base_url: &Url,
    ) -> Result<(&'static str, String, Vec<u8>), GoogleError> {
        let model = validate_model_id(&self.config.model)?;
        let origin = url_origin_prefix(base_url)?;
        let raw_path = base_url.path().trim_end_matches('/');
        let base_path = if let Some((prefix, _)) = raw_path.split_once("/models/") {
            prefix
        } else {
            raw_path
        };
        let target = format!("{origin}{base_path}/models/{model}");
        let validated =
            parse_and_validate_raw_url(&target, MAX_API_BASE_URL_LEN, "quota_probe_url")?;
        Ok(("GET", validated.to_string(), Vec::new()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectiveEndpointMode {
    PerUserQuota,
    QuotaSummary,
    ModelProbe,
    Custom,
}

fn url_origin_prefix(parsed: &Url) -> Result<String, GoogleError> {
    let host = parsed.host_str().ok_or_else(|| {
        GoogleError::InvalidConfig("api_base_url must include a valid host".to_owned())
    })?;
    let host_formatted = if host.contains(':') && !host.starts_with('[') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let origin = match parsed.port() {
        Some(port) => format!("{}://{host_formatted}:{port}", parsed.scheme()),
        None => format!("{}://{host_formatted}", parsed.scheme()),
    };
    Ok(origin)
}

fn extract_request_id(headers: &BTreeMap<String, String>) -> Option<String> {
    parse::extract_scrubbed_request_id(headers)
}

fn merge_response_header_metadata(
    snapshot: &mut GoogleQuotaSnapshot,
    headers: &BTreeMap<String, String>,
    now_ms: u64,
) {
    if snapshot.request_id.is_none() {
        snapshot.request_id = extract_request_id(headers);
    }
    if let Some(header_snapshot) = parse_google_rate_limit_headers(
        headers,
        snapshot.account_affinity.clone(),
        now_ms,
        snapshot.http_status,
    ) {
        if let Some(header_delay) = header_snapshot.retry_after_ms {
            snapshot.retry_after_ms = Some(
                snapshot
                    .retry_after_ms
                    .map_or(header_delay, |existing| existing.max(header_delay)),
            );
        }
        for window in header_snapshot.windows {
            if snapshot.windows.len() >= MAX_QUOTA_WINDOWS {
                break;
            }
            if !snapshot
                .windows
                .iter()
                .any(|existing| existing.id == window.id)
            {
                snapshot.windows.push(window);
            }
        }
        let force_exhausted =
            snapshot.http_status == Some(429) || snapshot.status == GoogleQuotaStatus::Exhausted;
        snapshot.status = parse::aggregate_status(&snapshot.windows, force_exhausted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_response_header_metadata_takes_max_retry_after_and_recomputes_status() {
        let now_ms = 1_767_225_600_000_u64;
        let affinity = ProviderAccountAffinity::new("acct-merge-headers").unwrap();

        let mut snapshot = parse_google_per_user_quota_json(
            br#"{"remainingPercentage":90.0,"resetTime":"2026-02-01T00:00:00Z"}"#,
            affinity,
            now_ms,
        )
        .unwrap();
        snapshot.http_status = Some(200);
        snapshot.retry_after_ms = Some(5_000);
        assert_eq!(snapshot.status, GoogleQuotaStatus::Ok);

        // Header reports larger retry-after (12s > 5s) and an exhausted counter window.
        let headers_larger = BTreeMap::from([
            ("retry-after".to_owned(), "12".to_owned()),
            ("x-ratelimit-limit-requests".to_owned(), "100".to_owned()),
            ("x-ratelimit-remaining-requests".to_owned(), "0".to_owned()),
        ]);
        merge_response_header_metadata(&mut snapshot, &headers_larger, now_ms);
        assert_eq!(snapshot.retry_after_ms, Some(12_000));
        assert_eq!(snapshot.status, GoogleQuotaStatus::Exhausted);
        assert!(snapshot.is_exhausted());
        assert_eq!(snapshot.max_used_pct(), Some(100.0));

        // Subsequent smaller retry-after (3s < 12s) must NOT overwrite the larger 12s delay.
        let headers_smaller = BTreeMap::from([("retry-after".to_owned(), "3".to_owned())]);
        merge_response_header_metadata(&mut snapshot, &headers_smaller, now_ms);
        assert_eq!(snapshot.retry_after_ms, Some(12_000));
        assert_eq!(snapshot.status, GoogleQuotaStatus::Exhausted);
    }
}
