//! Multimodal `ImageRef` wire encoding, tool-output image extraction, model-aware Gemini
//! thinking budget/level resolution, `ServiceTier`, and `CacheRetention` / `cachedContent`
//! mapping for Google Gemini `GenerateContent` requests (RFC-0001 §4.4 Slot 1, `P1-04`, `CS-34`,
//! `CS-37`).

use oms_contracts::{
    BlobRef, CacheRetention, ContentBlock, ModelRequestOptions, SamplingParams, ServiceTier,
    ToolOutcome,
};
use oms_provider_support::media::{
    ImageEncodeError, ImagePayloadResolver, resolve_and_encode_image_ref, validate_image_media_type,
};
use serde_json::{Map, Value, json};

use super::EncodeOptions;
use crate::{
    config::{GoogleGeminiConfig, GoogleThinkingConfig, validate_cached_content_name},
    error::GoogleError,
    thinking::resolve_google_thinking,
};

/// Resolve and encode a canonical `ImageRef` into a native Gemini `inlineData` part object:
/// `{"inlineData": {"mimeType": ..., "data": ...}}`.
///
/// Fails closed on unsupported MIME types, missing resolvers/payloads, empty payloads,
/// SHA-256 digest mismatches, or payloads exceeding `MAX_INLINE_IMAGE_BYTES`.
pub(super) fn encode_image_ref_part(
    blob_ref: &BlobRef,
    media_type: &str,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<Value, GoogleError> {
    let Some(resolver) = image_resolver else {
        let _ = validate_image_media_type(media_type)?;
        return Err(GoogleError::ImageEncode(ImageEncodeError::MissingPayload {
            blob_ref: blob_ref.clone(),
        }));
    };
    let encoded = resolve_and_encode_image_ref(blob_ref, media_type, resolver, None)?;
    Ok(encoded.to_google_inline_data_block())
}

/// Format collected text segments and fallback `details_json` into Gemini's
/// `functionResponse.response` JSON object (`{"output": ...}` or `{"error": "<non-empty>"}`).
pub(super) fn format_completed_tool_response(
    text_segments: &[String],
    details_json: &Value,
    is_error: bool,
) -> Value {
    let joined = text_segments.join("\n");
    let text_value = if !joined.trim().is_empty() {
        joined
    } else if !details_json.is_null() {
        serde_json::to_string(details_json).unwrap_or_else(|_| "{}".to_owned())
    } else if is_error {
        "tool execution failed".to_owned()
    } else {
        String::new()
    };
    if is_error {
        let non_empty = if text_value.trim().is_empty() {
            "tool execution failed".to_owned()
        } else {
            text_value
        };
        json!({ "error": non_empty })
    } else {
        json!({ "output": text_value })
    }
}

/// Encode a canonical [`ToolOutcome`] into Gemini's `functionResponse.response` JSON object plus
/// any resolved native `inlineData` parts for [`ContentBlock::ImageRef`] blocks inside
/// [`ToolOutcome::Completed`].
///
/// Fails closed via [`encode_image_ref_part`] whenever a tool output contains a
/// [`ContentBlock::ImageRef`] that fails MIME allowlist validation, payload resolution, size
/// bounds, or SHA-256 integrity checks.
pub(super) fn encode_tool_outcome_with_images(
    outcome: &ToolOutcome,
    image_resolver: Option<&dyn ImagePayloadResolver>,
) -> Result<(Value, Vec<Value>), GoogleError> {
    let ToolOutcome::Completed { output } = outcome else {
        return Ok((super::encode_tool_outcome(outcome), Vec::new()));
    };

    let has_images = output
        .content_blocks
        .iter()
        .any(|block| matches!(block, ContentBlock::ImageRef { .. }));
    if !has_images {
        return Ok((super::encode_tool_outcome(outcome), Vec::new()));
    }

    let mut text_segments: Vec<String> = Vec::new();
    let mut inline_image_parts: Vec<Value> = Vec::new();
    for block in &output.content_blocks {
        match block {
            ContentBlock::Text { text } => text_segments.push(text.clone()),
            ContentBlock::Redacted { reason, .. } => {
                text_segments.push(format!("[redacted: {reason}]"));
            }
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                text_segments.push(format!("[artifact: {display} ({media_type})]"));
            }
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => {
                inline_image_parts.push(encode_image_ref_part(
                    blob_ref,
                    media_type,
                    image_resolver,
                )?);
            }
            ContentBlock::Reasoning { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => {}
        }
    }

    let response_obj =
        format_completed_tool_response(&text_segments, &output.details_json, output.is_error);
    Ok((response_obj, inline_image_parts))
}

/// Resolve the effective [`GoogleThinkingConfig`] for a request targeting `model`:
///
/// 1. Per-request `encode_options.effort_policy` (highest precedence, model-aware).
/// 2. Explicit static `config.thinking` (preserves 100% Wave 1 backwards compatibility).
/// 3. Config-level `config.effort_policy` (model-aware Gemini 2.5 `thinkingBudget` / 3.x+
///    `thinkingLevel` clamping).
/// 4. `None` when neither thinking config nor effort policy is set.
pub(super) fn resolve_request_thinking_config(
    config: &GoogleGeminiConfig,
    model: &str,
    encode_options: &EncodeOptions<'_>,
) -> Option<GoogleThinkingConfig> {
    let hide_summary = encode_options
        .hide_thinking_summary
        .unwrap_or(config.hide_thinking_summary);

    if let Some(policy) = encode_options.effort_policy {
        return resolve_google_thinking(model, policy, encode_options.parent_effort, hide_summary)
            .thinking_config;
    }

    if let Some(ref explicit) = config.thinking {
        let mut resolved = explicit.clone();
        if hide_summary {
            resolved.include_thoughts = false;
        }
        return Some(resolved);
    }

    config.effort_policy.and_then(|policy| {
        resolve_google_thinking(model, policy, encode_options.parent_effort, hide_summary)
            .thinking_config
    })
}

/// Build Gemini `generationConfig` combining static provider defaults with per-request
/// [`SamplingParams`] overrides (`temperature`, `topP`, `topK`, `maxOutputTokens`,
/// `stopSequences`) and model-aware `thinkingConfig`.
pub(super) fn build_generation_config(
    config: &GoogleGeminiConfig,
    model: &str,
    encode_options: &EncodeOptions<'_>,
) -> Option<Value> {
    let sampling = encode_options
        .model_options
        .and_then(|opts| opts.sampling.as_ref());
    let mut cfg = Map::new();

    if let Some(temperature) = sampling.and_then(SamplingParams::temperature) {
        cfg.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = sampling.and_then(SamplingParams::top_p) {
        cfg.insert("topP".to_owned(), json!(top_p));
    }
    if let Some(top_k) = sampling.and_then(SamplingParams::top_k) {
        cfg.insert("topK".to_owned(), json!(top_k));
    }
    if let Some(max_tokens) = sampling
        .and_then(SamplingParams::max_output_tokens)
        .or(config.max_output_tokens)
    {
        cfg.insert("maxOutputTokens".to_owned(), json!(max_tokens));
    }
    if let Some(stop_sequences) = sampling
        .map(SamplingParams::stop_sequences)
        .filter(|sequences| !sequences.is_empty())
    {
        cfg.insert("stopSequences".to_owned(), json!(stop_sequences));
    }

    if let Some(thinking) = resolve_request_thinking_config(config, model, encode_options) {
        let mut thinking_cfg = Map::new();
        thinking_cfg.insert(
            "includeThoughts".to_owned(),
            Value::Bool(thinking.include_thoughts),
        );
        if let Some(budget) = thinking.thinking_budget {
            thinking_cfg.insert("thinkingBudget".to_owned(), json!(budget));
        }
        if let Some(level) = thinking.thinking_level {
            thinking_cfg.insert(
                "thinkingLevel".to_owned(),
                Value::String(level.as_wire_str().to_owned()),
            );
        }
        cfg.insert("thinkingConfig".to_owned(), Value::Object(thinking_cfg));
    }

    if cfg.is_empty() {
        None
    } else {
        Some(Value::Object(cfg))
    }
}

/// Resolve effective [`ServiceTier`], letting non-default per-request [`ModelRequestOptions`]
/// override `config.service_tier`.
pub const fn effective_service_tier(
    config: &GoogleGeminiConfig,
    model_options: Option<&ModelRequestOptions>,
) -> ServiceTier {
    match model_options {
        Some(opts) if !matches!(opts.service_tier, ServiceTier::Default) => opts.service_tier,
        _ => config.service_tier,
    }
}

/// Map canonical [`ServiceTier`] to Google Gemini's top-level `serviceTier` wire token.
///
/// Returns `None` for [`ServiceTier::Default`] so default requests omit `serviceTier` and
/// remain 100% wire-compatible with standard Gemini endpoints.
pub const fn encode_service_tier(service_tier: ServiceTier) -> Option<&'static str> {
    match service_tier {
        ServiceTier::Default => None,
        ServiceTier::Fast | ServiceTier::UltraFast => Some("priority"),
        ServiceTier::Slow => Some("flex"),
    }
}

/// Resolve effective [`CacheRetention`], letting non-default per-request [`ModelRequestOptions`]
/// override `config.cache_retention`.
pub const fn effective_cache_retention(
    config: &GoogleGeminiConfig,
    model_options: Option<&ModelRequestOptions>,
) -> CacheRetention {
    match model_options {
        Some(opts) if !matches!(opts.cache_retention, CacheRetention::Default) => {
            opts.cache_retention
        }
        _ => config.cache_retention,
    }
}

/// Validate and resolve a caller-owned Google `cachedContent` resource reference for a
/// `GenerateContent` request.
///
/// Enforces fail-closed validation (non-blank, bounded, no control chars/query/traversal) and
/// rejects combining `cachedContent` with request-level `systemInstruction` or `tools` (which the
/// Gemini `GenerateContent` API rejects with HTTP 400).
pub(super) fn resolve_cached_content(
    config: &GoogleGeminiConfig,
    encode_options: &EncodeOptions<'_>,
    has_system_instruction: bool,
    has_tools: bool,
) -> Result<Option<String>, GoogleError> {
    let raw_ref = encode_options
        .cached_content
        .or(config.cached_content.as_deref());
    let Some(raw) = raw_ref else {
        return Ok(None);
    };

    let validated = validate_cached_content_name(raw)?;

    let mut conflicts: Vec<&'static str> = Vec::new();
    if has_system_instruction {
        conflicts.push("systemInstruction");
    }
    if has_tools {
        conflicts.push("tools");
    }
    if !conflicts.is_empty() {
        return Err(GoogleError::InvalidConfig(format!(
            "cachedContent cannot be combined with request-level {}",
            conflicts.join(", ")
        )));
    }

    Ok(Some(validated.to_owned()))
}
