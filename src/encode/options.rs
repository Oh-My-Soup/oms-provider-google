//! Multimodal `ImageRef` wire encoding, tool-output image extraction, and Wave 0
//! [`ModelRequestOptions`] mapping for Google Gemini `GenerateContent` requests
//! (RFC-0001 §4.4 Slot 1, `CS-34`, `CS-37`).

use oms_contracts::{
    BlobRef, ContentBlock, ModelRequestOptions, SamplingParams, ServiceTier, ToolOutcome,
};
use oms_provider_support::media::{
    ImageEncodeError, ImagePayloadResolver, resolve_and_encode_image_ref, validate_image_media_type,
};
use serde_json::{Map, Value, json};

use crate::{config::GoogleGeminiConfig, error::GoogleError};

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

/// Build Gemini `generationConfig` combining static provider defaults with per-request
/// [`SamplingParams`] overrides (`temperature`, `topP`, `topK`, `maxOutputTokens`,
/// `stopSequences`) and `thinkingConfig`.
pub(super) fn build_generation_config(
    config: &GoogleGeminiConfig,
    model_options: Option<&ModelRequestOptions>,
) -> Option<Value> {
    let sampling = model_options.and_then(|opts| opts.sampling.as_ref());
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

    if let Some(ref thinking) = config.thinking {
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

/// Map canonical [`ServiceTier`] to Google Gemini's top-level `serviceTier` wire token.
///
/// Returns `None` for [`ServiceTier::Default`] so default requests omit `serviceTier` and
/// remain 100% wire-compatible with standard Gemini endpoints.
pub(super) const fn encode_service_tier(service_tier: ServiceTier) -> Option<&'static str> {
    match service_tier {
        ServiceTier::Default => None,
        ServiceTier::Fast | ServiceTier::UltraFast => Some("priority"),
        ServiceTier::Slow => Some("flex"),
    }
}
