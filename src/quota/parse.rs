//! Pure parsers for Google Gemini rate-limit headers, per-user quota JSON, Cloud Code Assist
//! quota summaries, `google.rpc.QuotaFailure` error payloads, ISO-8601 UTC timestamps, and
//! protobuf duration strings (`CS-34`, `CS-36`, `CS-37`, `CS-54`).

use std::{collections::BTreeMap, time::Duration};

use oms_contracts::ProviderAccountAffinity;
use oms_provider_support::{
    retry::{HARD_MAX_DELAY, parse_retry_after, parse_retry_after_ms},
    scrub_error_label, scrub_error_message,
};
use serde_json::Value;

use super::{
    GoogleQuotaModelUsage, GoogleQuotaSnapshot, GoogleQuotaSource, GoogleQuotaStatus,
    GoogleQuotaUnit, GoogleQuotaViolation, GoogleQuotaWindow, MAX_QUOTA_BODY_BYTES,
    MAX_QUOTA_MODEL_SHARES, MAX_QUOTA_VIOLATIONS, MAX_QUOTA_WINDOWS, QUOTA_WARNING_USED_PCT,
    time::{parse_google_duration_ms, parse_iso8601_utc_unix_ms, parse_reset_timestamp_ms},
};
use crate::{config::PROVIDER_MODULE_ID, error::GoogleError};

/// Parse standard Google/Gemini HTTP rate-limit and retry headers into a [`GoogleQuotaSnapshot`].
///
/// Returns `None` when no rate-limit or retry headers are present.
pub fn parse_google_rate_limit_headers(
    headers: &BTreeMap<String, String>,
    account_affinity: ProviderAccountAffinity,
    now_unix_ms: u64,
    http_status: Option<u16>,
) -> Option<GoogleQuotaSnapshot> {
    let mut windows = Vec::new();

    if let Some(req_window) = parse_counter_window(
        headers,
        now_unix_ms,
        &CounterHeaderSpec {
            id: "requests",
            label: "Requests",
            unit: GoogleQuotaUnit::Requests,
            limit_keys: &[
                "x-ratelimit-limit-requests",
                "x-goog-ratelimit-limit-requests",
            ],
            remaining_keys: &[
                "x-ratelimit-remaining-requests",
                "x-goog-ratelimit-remaining-requests",
            ],
            reset_keys: &[
                "x-ratelimit-reset-requests",
                "x-goog-ratelimit-reset-requests",
            ],
        },
    ) {
        windows.push(req_window);
    }

    if let Some(tok_window) = parse_counter_window(
        headers,
        now_unix_ms,
        &CounterHeaderSpec {
            id: "tokens",
            label: "Tokens",
            unit: GoogleQuotaUnit::Tokens,
            limit_keys: &["x-ratelimit-limit-tokens", "x-goog-ratelimit-limit-tokens"],
            remaining_keys: &[
                "x-ratelimit-remaining-tokens",
                "x-goog-ratelimit-remaining-tokens",
            ],
            reset_keys: &["x-ratelimit-reset-tokens", "x-goog-ratelimit-reset-tokens"],
        },
    ) {
        windows.push(tok_window);
    }

    let retry_after_ms = parse_retry_delay_ms(headers, now_unix_ms);

    if windows.is_empty() && retry_after_ms.is_none() {
        return None;
    }

    if windows.is_empty() {
        if let Some(delay_ms) = retry_after_ms {
            windows.push(GoogleQuotaWindow {
                id: "retry-after".to_owned(),
                label: "Retry-After".to_owned(),
                unit: GoogleQuotaUnit::Unknown,
                limit: None,
                remaining: Some(0),
                used: None,
                used_pct: if http_status == Some(429) {
                    Some(100.0)
                } else {
                    None
                },
                remaining_pct: if http_status == Some(429) {
                    Some(0.0)
                } else {
                    None
                },
                resets_at_unix_ms: Some(now_unix_ms.saturating_add(delay_ms)),
                retry_after_ms: Some(delay_ms),
                status: if http_status == Some(429) {
                    GoogleQuotaStatus::Exhausted
                } else {
                    GoogleQuotaStatus::Warning
                },
                model_id: None,
                model_usages: Vec::new(),
            });
        }
    }

    let status = aggregate_status(&windows, http_status == Some(429));

    Some(GoogleQuotaSnapshot {
        provider: PROVIDER_MODULE_ID.to_owned(),
        account_affinity,
        fetched_at_unix_ms: now_unix_ms,
        source: GoogleQuotaSource::ResponseHeaders,
        http_status,
        request_id: extract_scrubbed_request_id(headers),
        retry_after_ms,
        status,
        windows,
        violations: Vec::new(),
    })
}

/// Parse a Google AI `/v1alpha:getUsagePerUserQuota` JSON body into a [`GoogleQuotaSnapshot`].
///
/// Mirrors Google's tenths-of-a-percent precision so subtracting `remainingPercentage` from
/// `100.0` preserves the final `0.1%` accurately, and fails closed on missing or non-finite
/// `remainingPercentage`.
pub fn parse_google_per_user_quota_json(
    body: &[u8],
    account_affinity: ProviderAccountAffinity,
    now_unix_ms: u64,
) -> Result<GoogleQuotaSnapshot, GoogleError> {
    if body.len() > MAX_QUOTA_BODY_BYTES {
        return Err(GoogleError::MalformedResponse(format!(
            "Google per-user quota body length {} exceeds maximum allowed {} bytes",
            body.len(),
            MAX_QUOTA_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(body).map_err(|error| {
        GoogleError::MalformedResponse(format!("invalid Google per-user quota JSON: {error}"))
    })?;
    let Some(obj) = payload.as_object() else {
        return Err(GoogleError::MalformedResponse(
            "expected JSON object for Google per-user quota response".to_owned(),
        ));
    };

    let remaining_tenths = obj
        .get("remainingPercentage")
        .and_then(Value::as_f64)
        .and_then(percent_to_tenths)
        .ok_or_else(|| {
            GoogleError::MalformedResponse(
                "Google per-user quota response missing finite remainingPercentage".to_owned(),
            )
        })?;

    let used_tenths = 1_000_u32.saturating_sub(remaining_tenths);
    let remaining_pct = f64::from(remaining_tenths) / 10.0;
    let used_pct = f64::from(used_tenths) / 10.0;
    let resets_at_unix_ms = obj
        .get("resetTime")
        .and_then(Value::as_str)
        .and_then(parse_iso8601_utc_unix_ms);

    let mut model_usages = Vec::new();
    if remaining_tenths < 1_000 {
        if let Some(items) = obj.get("modelUsages").and_then(Value::as_array) {
            for item in items.iter().take(MAX_QUOTA_MODEL_SHARES) {
                let Some(model_id) = item
                    .get("modelId")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                else {
                    continue;
                };
                let Some(share_tenths) = item
                    .get("usedPercentage")
                    .and_then(Value::as_f64)
                    .and_then(percent_to_tenths)
                else {
                    continue;
                };
                model_usages.push(GoogleQuotaModelUsage {
                    model_id: scrub_error_label(model_id),
                    used_pct: f64::from(share_tenths) / 10.0,
                });
            }
        }
    }

    let status = status_from_used_pct(used_pct);
    let window = GoogleQuotaWindow {
        id: "monthly".to_owned(),
        label: "Monthly allowance".to_owned(),
        unit: GoogleQuotaUnit::Percent,
        limit: Some(100),
        remaining: None,
        used: None,
        used_pct: Some(used_pct),
        remaining_pct: Some(remaining_pct),
        resets_at_unix_ms,
        retry_after_ms: None,
        status,
        model_id: None,
        model_usages,
    };

    Ok(GoogleQuotaSnapshot {
        provider: PROVIDER_MODULE_ID.to_owned(),
        account_affinity,
        fetched_at_unix_ms: now_unix_ms,
        source: GoogleQuotaSource::PerUserQuotaEndpoint,
        http_status: None,
        request_id: None,
        retry_after_ms: None,
        status,
        windows: vec![window],
        violations: Vec::new(),
    })
}

/// Parse a Cloud Code Assist quota summary (`buckets`, `groups[].buckets`, or `models.*.quotaInfo`)
/// JSON body into a bounded [`GoogleQuotaSnapshot`].
pub fn parse_google_quota_summary_json(
    body: &[u8],
    account_affinity: ProviderAccountAffinity,
    now_unix_ms: u64,
) -> Result<GoogleQuotaSnapshot, GoogleError> {
    if body.len() > MAX_QUOTA_BODY_BYTES {
        return Err(GoogleError::MalformedResponse(format!(
            "Google quota summary body length {} exceeds maximum allowed {} bytes",
            body.len(),
            MAX_QUOTA_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(body).map_err(|error| {
        GoogleError::MalformedResponse(format!("invalid Google quota summary JSON: {error}"))
    })?;
    let Some(obj) = payload.as_object() else {
        return Err(GoogleError::MalformedResponse(
            "expected JSON object for Google quota summary response".to_owned(),
        ));
    };

    let mut windows = Vec::new();

    if let Some(buckets) = obj.get("buckets").and_then(Value::as_array) {
        for bucket in buckets {
            if windows.len() >= MAX_QUOTA_WINDOWS {
                break;
            }
            if let Some(win) = parse_summary_bucket(bucket, None) {
                windows.push(win);
            }
        }
    }

    if let Some(groups) = obj.get("groups").and_then(Value::as_array) {
        for group in groups {
            let group_label = group
                .get("displayName")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|name| !name.is_empty());
            if let Some(buckets) = group.get("buckets").and_then(Value::as_array) {
                for bucket in buckets {
                    if windows.len() >= MAX_QUOTA_WINDOWS {
                        break;
                    }
                    if let Some(win) = parse_summary_bucket(bucket, group_label) {
                        windows.push(win);
                    }
                }
            }
        }
    }

    if let Some(models) = obj.get("models").and_then(Value::as_object) {
        for (model_id, info) in models {
            if windows.len() >= MAX_QUOTA_WINDOWS {
                break;
            }
            parse_model_quota_infos(model_id, info, &mut windows);
        }
    }

    if windows.is_empty() {
        return Err(GoogleError::MalformedResponse(
            "Google quota summary response contained zero quota buckets or model quotas".to_owned(),
        ));
    }

    let status = aggregate_status(&windows, false);

    Ok(GoogleQuotaSnapshot {
        provider: PROVIDER_MODULE_ID.to_owned(),
        account_affinity,
        fetched_at_unix_ms: now_unix_ms,
        source: GoogleQuotaSource::QuotaSummaryEndpoint,
        http_status: None,
        request_id: None,
        retry_after_ms: None,
        status,
        windows,
        violations: Vec::new(),
    })
}

/// Parse a `429 RESOURCE_EXHAUSTED` HTTP error body (`google.rpc.QuotaFailure`,
/// `google.rpc.RetryInfo`, `google.rpc.ErrorInfo`) combined with response headers into a
/// [`GoogleQuotaSnapshot`].
///
/// Only emits [`GoogleQuotaSource::QuotaFailureError`] / [`GoogleQuotaStatus::Exhausted`] when
/// `http_status == 429` (with a body quota or retry signal), `error.status == "RESOURCE_EXHAUSTED"`,
/// or `google.rpc.QuotaFailure` violations are present. Non-429 transient errors carrying only
/// `google.rpc.RetryInfo` (such as `503 UNAVAILABLE`, `504 DEADLINE_EXCEEDED`, or `409 ABORTED`)
/// fall back to any rate-limit headers without fabricating an exhausted quota snapshot.
///
/// Returns `None` when neither the body nor headers carry quota or rate-limit signals.
pub fn parse_google_quota_error_body(
    body: &[u8],
    headers: &BTreeMap<String, String>,
    account_affinity: ProviderAccountAffinity,
    now_unix_ms: u64,
    http_status: u16,
) -> Option<GoogleQuotaSnapshot> {
    let mut header_snapshot = parse_google_rate_limit_headers(
        headers,
        account_affinity.clone(),
        now_unix_ms,
        Some(http_status),
    );

    let parsed = (body.len() <= MAX_QUOTA_BODY_BYTES)
        .then(|| serde_json::from_slice::<Value>(body).ok())
        .flatten();

    let mut violations = Vec::new();
    let mut rpc_retry_delay_ms: Option<u64> = None;
    let mut is_resource_exhausted = false;

    if let Some(err_obj) = parsed.as_ref().and_then(|val| val.get("error")) {
        if err_obj
            .get("status")
            .and_then(Value::as_str)
            .is_some_and(|status| status.eq_ignore_ascii_case("RESOURCE_EXHAUSTED"))
        {
            is_resource_exhausted = true;
        }
        if let Some(details) = err_obj.get("details").and_then(Value::as_array) {
            for detail in details {
                let type_url = detail.get("@type").and_then(Value::as_str).unwrap_or("");
                if type_url.ends_with("google.rpc.QuotaFailure") {
                    if let Some(items) = detail.get("violations").and_then(Value::as_array) {
                        for item in items {
                            if violations.len() >= MAX_QUOTA_VIOLATIONS {
                                break;
                            }
                            if let Some(violation) = parse_quota_violation(item) {
                                violations.push(violation);
                            }
                        }
                    }
                } else if type_url.ends_with("google.rpc.RetryInfo") {
                    if let Some(delay_str) = detail.get("retryDelay").and_then(Value::as_str) {
                        if let Some(delay_ms) = parse_google_duration_ms(delay_str) {
                            rpc_retry_delay_ms = Some(
                                rpc_retry_delay_ms.map_or(delay_ms, |prev| prev.max(delay_ms)),
                            );
                        }
                    }
                }
            }
        }
    }

    let has_quota_failure_body = is_resource_exhausted
        || !violations.is_empty()
        || (http_status == 429 && rpc_retry_delay_ms.is_some());
    if !has_quota_failure_body {
        return header_snapshot;
    }

    let retry_after_ms = match (
        header_snapshot
            .as_ref()
            .and_then(|snap| snap.retry_after_ms),
        rpc_retry_delay_ms,
    ) {
        (Some(left), Some(right)) => Some(left.max(right)),
        (Some(delay), None) | (None, Some(delay)) => Some(delay),
        (None, None) => None,
    };

    let mut windows = header_snapshot
        .as_mut()
        .map_or_default(|snap| std::mem::take(&mut snap.windows));

    for violation in &violations {
        if windows.len() >= MAX_QUOTA_WINDOWS {
            break;
        }
        let id = violation
            .quota_id
            .clone()
            .or_else(|| violation.quota_metric.clone())
            .unwrap_or_else(|| "quota_exhausted".to_owned());
        if windows.iter().any(|existing| existing.id == id) {
            continue;
        }
        let label = if violation.is_allowance_limit {
            "Quota allowance".to_owned()
        } else {
            "Rate limit".to_owned()
        };
        windows.push(GoogleQuotaWindow {
            id,
            label,
            unit: infer_unit_from_quota_id(
                violation.quota_id.as_deref(),
                violation.quota_metric.as_deref(),
            ),
            limit: violation.quota_value,
            remaining: Some(0),
            used: violation.quota_value,
            used_pct: Some(100.0),
            remaining_pct: Some(0.0),
            resets_at_unix_ms: retry_after_ms.map(|delay| now_unix_ms.saturating_add(delay)),
            retry_after_ms,
            status: GoogleQuotaStatus::Exhausted,
            model_id: violation.model.clone(),
            model_usages: Vec::new(),
        });
    }

    if windows.is_empty() {
        windows.push(GoogleQuotaWindow {
            id: "resource_exhausted".to_owned(),
            label: "Rate limit".to_owned(),
            unit: GoogleQuotaUnit::Unknown,
            limit: None,
            remaining: Some(0),
            used: None,
            used_pct: Some(100.0),
            remaining_pct: Some(0.0),
            resets_at_unix_ms: retry_after_ms.map(|delay| now_unix_ms.saturating_add(delay)),
            retry_after_ms,
            status: GoogleQuotaStatus::Exhausted,
            model_id: None,
            model_usages: Vec::new(),
        });
    }

    Some(GoogleQuotaSnapshot {
        provider: PROVIDER_MODULE_ID.to_owned(),
        account_affinity,
        fetched_at_unix_ms: now_unix_ms,
        source: GoogleQuotaSource::QuotaFailureError,
        http_status: Some(http_status),
        request_id: extract_scrubbed_request_id(headers),
        retry_after_ms,
        status: GoogleQuotaStatus::Exhausted,
        windows,
        violations,
    })
}

pub(super) fn extract_scrubbed_request_id(headers: &BTreeMap<String, String>) -> Option<String> {
    find_header(
        headers,
        &["x-goog-request-id", "x-request-id", "request-id"],
    )
    .map(str::trim)
    .filter(|val| !val.is_empty())
    .map(scrub_error_label)
}

struct CounterHeaderSpec<'a> {
    id: &'a str,
    label: &'a str,
    unit: GoogleQuotaUnit,
    limit_keys: &'a [&'a str],
    remaining_keys: &'a [&'a str],
    reset_keys: &'a [&'a str],
}

fn parse_counter_window(
    headers: &BTreeMap<String, String>,
    now_unix_ms: u64,
    spec: &CounterHeaderSpec<'_>,
) -> Option<GoogleQuotaWindow> {
    let limit = find_header(headers, spec.limit_keys).and_then(parse_u64_header);
    let remaining = find_header(headers, spec.remaining_keys).and_then(parse_u64_header);
    let reset_raw = find_header(headers, spec.reset_keys);
    let resets_at_unix_ms = reset_raw.and_then(|val| parse_reset_timestamp_ms(val, now_unix_ms));

    if limit.is_none() && remaining.is_none() && resets_at_unix_ms.is_none() {
        return None;
    }

    let used = match (limit, remaining) {
        (Some(lim), Some(rem)) => Some(lim.saturating_sub(rem)),
        _ => None,
    };

    let (used_pct, remaining_pct, status) = match (limit, remaining) {
        (Some(0), _) | (None, Some(0)) => (Some(100.0), Some(0.0), GoogleQuotaStatus::Exhausted),
        (Some(lim), Some(rem)) => {
            let clamped_rem = rem.min(lim);
            let used_count = lim.saturating_sub(clamped_rem);
            let pct_used = ratio_to_percent(used_count, lim);
            let pct_rem = round_tenths(100.0 - pct_used);
            (
                Some(pct_used),
                Some(pct_rem),
                status_from_used_pct(pct_used),
            )
        }
        _ => (None, None, GoogleQuotaStatus::Unknown),
    };

    Some(GoogleQuotaWindow {
        id: spec.id.to_owned(),
        label: spec.label.to_owned(),
        unit: spec.unit,
        limit,
        remaining,
        used,
        used_pct,
        remaining_pct,
        resets_at_unix_ms,
        retry_after_ms: resets_at_unix_ms.map(|ts| ts.saturating_sub(now_unix_ms)),
        status,
        model_id: None,
        model_usages: Vec::new(),
    })
}

fn parse_summary_bucket(bucket: &Value, group_label: Option<&str>) -> Option<GoogleQuotaWindow> {
    let obj = bucket.as_object()?;
    let disabled = obj.get("disabled").and_then(Value::as_bool) == Some(true);
    let raw_id = obj
        .get("bucketId")
        .or_else(|| obj.get("window"))
        .or_else(|| obj.get("displayName"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())?;
    let raw_label = obj
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .or(group_label)
        .unwrap_or(raw_id);
    let resets_at_unix_ms = obj
        .get("resetTime")
        .and_then(Value::as_str)
        .and_then(parse_iso8601_utc_unix_ms);

    let remaining_fraction = obj
        .get("remainingFraction")
        .and_then(Value::as_f64)
        .filter(|val| val.is_finite())
        .map(|val| val.clamp(0.0, 1.0))
        .or_else(|| {
            if disabled || resets_at_unix_ms.is_some() {
                Some(0.0)
            } else {
                None
            }
        });

    let remaining_amount = obj.get("remainingAmount").and_then(parse_u64_json_value);
    let (used_pct, remaining_pct, status) = match remaining_fraction {
        Some(rem_frac) => {
            let rem_pct = round_tenths(rem_frac * 100.0);
            let used_pct = round_tenths(100.0 - rem_pct);
            let status = if disabled || rem_frac <= 0.0 {
                GoogleQuotaStatus::Exhausted
            } else {
                status_from_used_pct(used_pct)
            };
            (Some(used_pct), Some(rem_pct), status)
        }
        None => (None, None, GoogleQuotaStatus::Unknown),
    };

    Some(GoogleQuotaWindow {
        id: scrub_error_label(raw_id),
        label: scrub_error_label(raw_label),
        unit: GoogleQuotaUnit::Percent,
        limit: Some(100),
        remaining: remaining_amount,
        used: None,
        used_pct,
        remaining_pct,
        resets_at_unix_ms,
        retry_after_ms: None,
        status,
        model_id: None,
        model_usages: Vec::new(),
    })
}

fn parse_model_quota_infos(model_id: &str, info: &Value, windows: &mut Vec<GoogleQuotaWindow>) {
    let Some(obj) = info.as_object() else {
        return;
    };
    let clean_model = scrub_error_label(model_id.trim());
    if clean_model.is_empty() {
        return;
    }
    let display = obj
        .get("displayName")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map_or_else(|| clean_model.clone(), scrub_error_label);

    let mut entries: Vec<&Value> = Vec::new();
    for key in [
        "quotaInfo",
        "quotaInfos",
        "dailyQuotaInfo",
        "weeklyQuotaInfo",
    ] {
        match obj.get(key) {
            Some(Value::Object(_)) => {
                if let Some(entry) = obj.get(key) {
                    entries.push(entry);
                }
            }
            Some(Value::Array(arr)) => entries.extend(arr.iter()),
            _ => {}
        }
    }

    for (idx, entry) in entries.into_iter().enumerate() {
        if windows.len() >= MAX_QUOTA_WINDOWS {
            break;
        }
        let Some(entry_obj) = entry.as_object() else {
            continue;
        };
        let resets_at_unix_ms = entry_obj
            .get("resetTime")
            .and_then(Value::as_str)
            .and_then(parse_iso8601_utc_unix_ms);
        let remaining_fraction = entry_obj
            .get("remainingFraction")
            .and_then(Value::as_f64)
            .filter(|val| val.is_finite())
            .map(|val| val.clamp(0.0, 1.0))
            .or_else(|| resets_at_unix_ms.map(|_| 0.0));
        let Some(rem_frac) = remaining_fraction else {
            continue;
        };
        let rem_pct = round_tenths(rem_frac * 100.0);
        let used_pct = round_tenths(100.0 - rem_pct);
        let window_suffix = entry_obj
            .get("windowId")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .map_or_else(|| format!("w{idx}"), scrub_error_label);
        let label = entry_obj
            .get("windowLabel")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|val| !val.is_empty())
            .map_or_else(
                || display.clone(),
                |wlabel| format!("{display} ({})", scrub_error_label(wlabel)),
            );
        windows.push(GoogleQuotaWindow {
            id: format!("{clean_model}:{window_suffix}"),
            label,
            unit: GoogleQuotaUnit::Percent,
            limit: Some(100),
            remaining: None,
            used: None,
            used_pct: Some(used_pct),
            remaining_pct: Some(rem_pct),
            resets_at_unix_ms,
            retry_after_ms: None,
            status: status_from_used_pct(used_pct),
            model_id: Some(clean_model.clone()),
            model_usages: Vec::new(),
        });
    }
}

fn parse_quota_violation(item: &Value) -> Option<GoogleQuotaViolation> {
    let obj = item.as_object()?;
    let quota_metric = obj
        .get("quotaMetric")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(scrub_error_label);
    let quota_id = obj
        .get("quotaId")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(scrub_error_label);
    let quota_value = obj.get("quotaValue").and_then(parse_u64_json_value);
    let model = obj
        .get("quotaDimensions")
        .and_then(|dims| dims.get("model"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(scrub_error_label);
    let description = obj
        .get("description")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(scrub_error_message);

    if quota_metric.is_none()
        && quota_id.is_none()
        && quota_value.is_none()
        && description.is_none()
    {
        return None;
    }

    let is_allowance_limit = quota_id.as_deref().is_some_and(is_allowance_quota_id);

    Some(GoogleQuotaViolation {
        quota_metric,
        quota_id,
        quota_value,
        model,
        is_allowance_limit,
        description,
    })
}

fn is_allowance_quota_id(quota_id: &str) -> bool {
    quota_id.contains("Month")
        || quota_id.contains("Per30Days")
        || quota_id.contains("Week")
        || quota_id.contains("PerDay")
        || quota_id.to_ascii_lowercase().contains("daily")
        || quota_id.to_ascii_lowercase().contains("monthly")
}

fn infer_unit_from_quota_id(quota_id: Option<&str>, quota_metric: Option<&str>) -> GoogleQuotaUnit {
    let combined = format!(
        "{} {}",
        quota_id.unwrap_or_default(),
        quota_metric.unwrap_or_default()
    )
    .to_ascii_lowercase();
    if combined.contains("token") {
        GoogleQuotaUnit::Tokens
    } else if combined.contains("request") {
        GoogleQuotaUnit::Requests
    } else {
        GoogleQuotaUnit::Unknown
    }
}

fn parse_retry_delay_ms(headers: &BTreeMap<String, String>, now_unix_ms: u64) -> Option<u64> {
    let from_ms = find_header(headers, &["retry-after-ms"])
        .and_then(|val| parse_retry_after_ms(val, HARD_MAX_DELAY))
        .map(duration_to_u64_ms);
    let from_std = find_header(headers, &["retry-after"])
        .and_then(|val| parse_retry_after(val, now_unix_ms, HARD_MAX_DELAY))
        .map(duration_to_u64_ms);
    match (from_ms, from_std) {
        (Some(left), Some(right)) => Some(left.max(right)),
        (Some(delay), None) | (None, Some(delay)) => Some(delay),
        (None, None) => None,
    }
}

fn find_header<'a>(headers: &'a BTreeMap<String, String>, names: &[&str]) -> Option<&'a str> {
    for target in names {
        if let Some((_, value)) = headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(target))
        {
            return Some(value.as_str());
        }
    }
    None
}

fn parse_u64_header(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

fn parse_u64_json_value(value: &Value) -> Option<u64> {
    match value {
        Value::Number(num) => num.as_u64(),
        Value::String(text) => parse_u64_header(text),
        _ => None,
    }
}

fn percent_to_tenths(value: f64) -> Option<u32> {
    if !value.is_finite() {
        return None;
    }
    let clamped = value.clamp(0.0, 100.0);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "clamped is finite and within [0.0, 100.0], so (clamped * 10.0).round() fits strictly in 0..=1000"
    )]
    let tenths = (clamped * 10.0).round() as u32;
    Some(tenths.min(1_000))
}

fn round_tenths(pct: f64) -> f64 {
    let tenths = percent_to_tenths(pct).unwrap_or(0);
    f64::from(tenths) / 10.0
}

fn ratio_to_percent(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        return 100.0;
    }
    // Scale numerator by 1000 for tenths-of-percent precision with saturating u128 arithmetic.
    let scaled_tenths = u128::from(numerator)
        .saturating_mul(1_000)
        .checked_div(u128::from(denominator))
        .unwrap_or(1_000)
        .min(1_000);
    let tenths_u32 = u32::try_from(scaled_tenths).unwrap_or(1_000);
    f64::from(tenths_u32) / 10.0
}

fn status_from_used_pct(used_pct: f64) -> GoogleQuotaStatus {
    if !used_pct.is_finite() {
        GoogleQuotaStatus::Unknown
    } else if used_pct >= 100.0 {
        GoogleQuotaStatus::Exhausted
    } else if used_pct >= QUOTA_WARNING_USED_PCT {
        GoogleQuotaStatus::Warning
    } else {
        GoogleQuotaStatus::Ok
    }
}

pub(super) fn aggregate_status(
    windows: &[GoogleQuotaWindow],
    force_exhausted: bool,
) -> GoogleQuotaStatus {
    if force_exhausted {
        return GoogleQuotaStatus::Exhausted;
    }
    let mut saw_ok = false;
    let mut saw_warning = false;
    for window in windows {
        match window.status {
            GoogleQuotaStatus::Exhausted => return GoogleQuotaStatus::Exhausted,
            GoogleQuotaStatus::Warning => saw_warning = true,
            GoogleQuotaStatus::Ok => saw_ok = true,
            GoogleQuotaStatus::Unknown => {}
        }
    }
    if saw_warning {
        GoogleQuotaStatus::Warning
    } else if saw_ok {
        GoogleQuotaStatus::Ok
    } else {
        GoogleQuotaStatus::Unknown
    }
}

fn duration_to_u64_ms(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}
