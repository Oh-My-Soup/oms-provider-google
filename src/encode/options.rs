//! Multimodal `ImageRef` wire encoding, request-wide image byte budgeting, tool-output
//! formatting, model-aware Gemini thinking budget/level resolution, `ServiceTier`, and
//! `CacheRetention` / `cachedContent` mapping for Google Gemini `GenerateContent` requests
//! (RFC-0001 §4.4 Slot 1, `CS-34`, `CS-37`, `CS-85`).

use std::collections::HashMap;

use oms_contracts::{
    BlobRef, CacheRetention, CanonicalMessage, ContentBlock, MessageRole, ModelRequestOptions,
    SamplingParams, ServiceTier, ToolOutcome,
};
use oms_provider_support::media::{
    AllowedImageMime, ImageEncodeError, ImagePayloadResolver,
    resolve_and_encode_image_ref_with_limit,
};
use serde_json::{Map, Value, json};

use super::EncodeOptions;
use crate::{
    config::{GoogleGeminiConfig, GoogleThinkingConfig, validate_cached_content_name},
    error::GoogleError,
    thinking::resolve_google_thinking,
};

/// Maximum number of `stopSequences` accepted by the Google Gemini `GenerateContent` API.
pub const MAX_GOOGLE_STOP_SEQUENCES: usize = 5;

/// Maximum number of images in one request (`CS-37`):
/// <https://ai.google.dev/gemini-api/docs/image-understanding#file-limit>
pub const MAX_GOOGLE_REQUEST_IMAGES: usize = 3_600;

/// Total base64-encoded byte budget across all inline `inlineData` images in a single Gemini
/// `GenerateContent` request (`CS-37`).
///
/// Follows Google's 20 MB inline request ceiling for `generateContent` image understanding
/// (rather than the 100 MB File API upload ceiling), counting wire-encoded base64 bytes and
/// reserving > 3.2 MB of headroom below 20 MB for prompt text and JSON framing. Images are
/// budgeted newest-first. An image that does not fit into the rest of the budget degrades cleanly
/// to `[image_ref: <mime> <blob_ref>]` placeholder text, and smaller older images are still sent.
pub const MAX_TOTAL_INLINE_IMAGE_BYTES: usize = 16 * 1024 * 1024;

/// Result of resolving one [`ContentBlock::ImageRef`] slot for wire encoding.
#[derive(Debug, Clone)]
pub(super) enum ResolvedImagePart {
    /// Resolved native Gemini `{"inlineData": {"mimeType": ..., "data": ...}}` part.
    Inline(Value),
    /// Placeholder text used when no resolver is configured, the blob is unavailable/oversized,
    /// the image format is unsupported by Gemini (such as `image/gif`), or the request-wide
    /// image limits have been reached by newer images.
    Placeholder(String),
}

impl ResolvedImagePart {
    /// Convert into a Gemini content `parts` entry (`inlineData` or `{"text": ...}`).
    pub(super) fn into_content_part(self) -> Value {
        match self {
            Self::Inline(part) => part,
            Self::Placeholder(text) => json!({ "text": text }),
        }
    }
}

/// Stable coordinate of a [`ContentBlock::ImageRef`] inside `plan.messages`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct ImageSlotKey {
    pub(super) message: usize,
    pub(super) block: usize,
    pub(super) tool_result_part: Option<usize>,
}

/// Pre-resolved multimodal image table enforcing [`MAX_GOOGLE_REQUEST_IMAGES`] and
/// [`MAX_TOTAL_INLINE_IMAGE_BYTES`] newest-first.
pub(super) enum RequestImagePlan {
    /// No [`ImagePayloadResolver`] was configured; every `ImageRef` degrades to placeholder text.
    NoResolver,
    /// All reachable `ImageRef` slots have been resolved or degraded into owned wire parts.
    Resolved(HashMap<ImageSlotKey, ResolvedImagePart>),
}

impl RequestImagePlan {
    /// Resolve all [`ContentBlock::ImageRef`] occurrences from `msg_start_idx..` newest-first.
    ///
    /// - When `image_resolver` is `None`, returns [`Self::NoResolver`] so every image degrades to
    ///   `[image_ref: ...]` placeholder text and sessions remain operable without a resolver.
    /// - When `image_resolver` is `Some`:
    ///   - Fails closed on SHA-256 digest mismatches.
    ///   - Degrades unsupported/disallowed MIME types (including `image/gif` and legacy
    ///     `application/octet-stream`), non-content-addressed `BlobRef`s, empty payloads,
    ///     missing/evicted blobs, and images beyond [`MAX_GOOGLE_REQUEST_IMAGES`] or the rest of
    ///     [`MAX_TOTAL_INLINE_IMAGE_BYTES`] (measured in base64-encoded wire bytes) to placeholder
    ///     text so session history never bricks subsequent turns.
    pub(super) fn resolve(
        messages: &[CanonicalMessage],
        msg_start_idx: usize,
        image_resolver: Option<&dyn ImagePayloadResolver>,
    ) -> Result<Self, GoogleError> {
        let Some(resolver) = image_resolver else {
            return Ok(Self::NoResolver);
        };

        let mut slots: Vec<(ImageSlotKey, &BlobRef, &str)> = Vec::new();
        for (msg_idx, msg) in messages.iter().enumerate().skip(msg_start_idx) {
            match msg.role {
                MessageRole::System | MessageRole::Developer | MessageRole::User => {
                    for (block_idx, block) in msg.content.iter().enumerate() {
                        match block {
                            ContentBlock::ImageRef {
                                blob_ref,
                                media_type,
                            } => slots.push((
                                ImageSlotKey {
                                    message: msg_idx,
                                    block: block_idx,
                                    tool_result_part: None,
                                },
                                blob_ref,
                                media_type,
                            )),
                            ContentBlock::ToolResult(result) => {
                                collect_tool_outcome_image_slots(
                                    msg_idx,
                                    block_idx,
                                    &result.outcome,
                                    &mut slots,
                                );
                            }
                            ContentBlock::Text { .. }
                            | ContentBlock::Reasoning { .. }
                            | ContentBlock::ToolCall(_)
                            | ContentBlock::ArtifactRef { .. }
                            | ContentBlock::Redacted { .. } => {}
                        }
                    }
                }
                MessageRole::Assistant => {
                    for (block_idx, block) in msg.content.iter().enumerate() {
                        if let ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } = block
                        {
                            slots.push((
                                ImageSlotKey {
                                    message: msg_idx,
                                    block: block_idx,
                                    tool_result_part: None,
                                },
                                blob_ref,
                                media_type,
                            ));
                        }
                    }
                }
                MessageRole::Tool => {
                    for (block_idx, block) in msg.content.iter().enumerate() {
                        if let ContentBlock::ToolResult(result) = block {
                            collect_tool_outcome_image_slots(
                                msg_idx,
                                block_idx,
                                &result.outcome,
                                &mut slots,
                            );
                        }
                    }
                }
            }
        }

        let mut encoded_slots = HashMap::with_capacity(slots.len());
        let mut remaining_encoded_bytes = MAX_TOTAL_INLINE_IMAGE_BYTES;
        let mut inline_images = 0usize;

        // Walk newest -> oldest so recent images consume the 16 MiB base64 budget first. The
        // resolver gets the rest of the budget as its limit, so an image that does not fit is
        // neither read nor encoded, and takes nothing from older images.
        for (key, blob_ref, media_type) in slots.into_iter().rev() {
            let Ok(parsed_mime) = AllowedImageMime::parse(media_type) else {
                encoded_slots.insert(
                    key,
                    ResolvedImagePart::Placeholder(image_placeholder_text(blob_ref, media_type)),
                );
                continue;
            };
            if parsed_mime == AllowedImageMime::Gif || inline_images >= MAX_GOOGLE_REQUEST_IMAGES {
                encoded_slots.insert(
                    key,
                    ResolvedImagePart::Placeholder(image_placeholder_text(blob_ref, media_type)),
                );
                continue;
            }

            if remaining_encoded_bytes == 0 {
                encoded_slots.insert(
                    key,
                    ResolvedImagePart::Placeholder(image_placeholder_text(blob_ref, media_type)),
                );
                continue;
            }
            let max_raw_bytes =
                (MAX_TOTAL_INLINE_IMAGE_BYTES / 4 * 3).min(remaining_encoded_bytes / 4 * 3);
            match resolve_and_encode_image_ref_with_limit(
                blob_ref,
                media_type,
                resolver,
                max_raw_bytes,
                None,
            ) {
                Ok(encoded) if encoded.base64_data().len() <= remaining_encoded_bytes => {
                    inline_images += 1;
                    remaining_encoded_bytes -= encoded.base64_data().len();
                    encoded_slots.insert(
                        key,
                        ResolvedImagePart::Inline(encoded.to_google_inline_data_block()),
                    );
                }
                Ok(_)
                | Err(
                    ImageEncodeError::MissingPayload { .. }
                    | ImageEncodeError::PayloadTooLarge { .. }
                    | ImageEncodeError::UnsupportedMediaType { .. }
                    | ImageEncodeError::EmptyPayload { .. }
                    | ImageEncodeError::NotContentAddressed { .. },
                ) => {
                    encoded_slots.insert(
                        key,
                        ResolvedImagePart::Placeholder(image_placeholder_text(
                            blob_ref, media_type,
                        )),
                    );
                }
                Err(err @ ImageEncodeError::DigestMismatch(_)) => {
                    return Err(GoogleError::ImageEncode(err));
                }
            }
        }

        Ok(Self::Resolved(encoded_slots))
    }

    /// Take ownership of the resolved part for `key` without cloning base64 image payloads.
    ///
    /// Returns placeholder text under [`Self::NoResolver`]; fails closed if a pre-resolved key is
    /// unexpectedly absent under [`Self::Resolved`].
    pub(super) fn take(
        &mut self,
        key: ImageSlotKey,
        blob_ref: &BlobRef,
        media_type: &str,
    ) -> Result<ResolvedImagePart, GoogleError> {
        match self {
            Self::NoResolver => Ok(ResolvedImagePart::Placeholder(image_placeholder_text(
                blob_ref, media_type,
            ))),
            Self::Resolved(slots) => slots.remove(&key).ok_or_else(|| {
                GoogleError::InvalidConfig(format!(
                    "internal encoder mismatch: missing pre-resolved image slot {key:?}"
                ))
            }),
        }
    }
}

fn collect_tool_outcome_image_slots<'a>(
    msg_idx: usize,
    block_idx: usize,
    outcome: &'a ToolOutcome,
    out: &mut Vec<(ImageSlotKey, &'a BlobRef, &'a str)>,
) {
    let ToolOutcome::Completed { output } = outcome else {
        return;
    };
    for (sub_idx, block) in output.content_blocks.iter().enumerate() {
        if let ContentBlock::ImageRef {
            blob_ref,
            media_type,
        } = block
        {
            out.push((
                ImageSlotKey {
                    message: msg_idx,
                    block: block_idx,
                    tool_result_part: Some(sub_idx),
                },
                blob_ref,
                media_type,
            ));
        }
    }
}

/// Canonical placeholder text emitted when an `ImageRef` cannot be sent inline.
pub(super) fn image_placeholder_text(blob_ref: &BlobRef, media_type: &str) -> String {
    format!("[image_ref: {media_type} {blob_ref}]")
}

/// Format collected text segments and fallback `details_json` into Gemini's
/// `functionResponse.response` JSON object (`{"output": ...}` or `{"error": "<non-empty>"}`).
fn format_completed_tool_response(
    text_segments: &[String],
    details_json: &Value,
    is_error: bool,
    inline_image_count: usize,
) -> Value {
    let joined = text_segments.join("\n");
    let text_value = if !joined.trim().is_empty() {
        joined
    } else if !details_json.is_null() {
        serde_json::to_string(details_json).unwrap_or_else(|_| "{}".to_owned())
    } else if is_error {
        "tool execution failed".to_owned()
    } else if inline_image_count == 1 {
        "Returned 1 image.".to_owned()
    } else if inline_image_count > 1 {
        format!("Returned {inline_image_count} images.")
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

/// Encoded Gemini `functionResponse.response` JSON object plus any resolved inline image parts.
pub(super) struct EncodedToolOutcome {
    pub(super) response: Value,
    pub(super) inline_images: Vec<(Option<String>, Value)>,
}

/// Single implementation encoding a canonical [`ToolOutcome`] into Gemini's
/// `functionResponse.response` JSON object plus any resolved native `inlineData` parts (`CS-85`).
///
/// When `next_image_label` is `Some`, each resolved inline image receives a sequential `[image N]`
/// label embedded both in `response.output` and paired with its returned `inlineData` part so
/// older Gemini models (which lack `functionResponse.parts`) can correlate images delivered in a
/// separate follow-up `user` turn.
pub(super) fn encode_tool_outcome_parts<E>(
    outcome: &ToolOutcome,
    mut resolve_image: impl FnMut(usize, &BlobRef, &str) -> Result<ResolvedImagePart, E>,
    mut next_image_label: Option<&mut usize>,
) -> Result<EncodedToolOutcome, E> {
    match outcome {
        ToolOutcome::Completed { output } => {
            let mut text_segments: Vec<String> = Vec::new();
            let mut inline_images: Vec<(Option<String>, Value)> = Vec::new();
            for (sub_idx, block) in output.content_blocks.iter().enumerate() {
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
                    } => match resolve_image(sub_idx, blob_ref, media_type)? {
                        ResolvedImagePart::Placeholder(placeholder) => {
                            text_segments.push(placeholder);
                        }
                        ResolvedImagePart::Inline(inline_part) => {
                            if let Some(counter) = next_image_label.as_deref_mut() {
                                *counter += 1;
                                let label = format!("[image {counter}]");
                                text_segments.push(label.clone());
                                inline_images.push((Some(label), inline_part));
                            } else {
                                inline_images.push((None, inline_part));
                            }
                        }
                    },
                    ContentBlock::Reasoning { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::ToolResult(_) => {}
                }
            }
            let response = format_completed_tool_response(
                &text_segments,
                &output.details_json,
                output.is_error,
                inline_images.len(),
            );
            Ok(EncodedToolOutcome {
                response,
                inline_images,
            })
        }
        ToolOutcome::Failed {
            error_code,
            message,
            retryable,
        } => {
            let non_empty = if message.trim().is_empty() {
                "tool execution failed"
            } else {
                message.as_str()
            };
            let code = if error_code.trim().is_empty() {
                "tool_failed"
            } else {
                error_code.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "failed",
                    "error_code": code,
                    "retryable": retryable,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::Denied {
            reason,
            hard_denial,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution denied"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "denied",
                    "hard_denial": hard_denial,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::Cancelled {
            reason,
            non_execution_proven,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution cancelled"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "cancelled",
                    "non_execution_proven": non_execution_proven,
                }),
                inline_images: Vec::new(),
            })
        }
        ToolOutcome::OutcomeUnknown {
            reason,
            last_observed_state,
        } => {
            let non_empty = if reason.trim().is_empty() {
                "tool execution outcome unknown"
            } else {
                reason.as_str()
            };
            Ok(EncodedToolOutcome {
                response: json!({
                    "error": non_empty,
                    "status": "outcome_unknown",
                    "last_observed_state": last_observed_state,
                }),
                inline_images: Vec::new(),
            })
        }
    }
}

/// Resolve the effective [`GoogleThinkingConfig`] for a request targeting `model`:
///
/// 1. Per-request `encode_options.effort_policy` (highest precedence, model-aware).
/// 2. Explicit static `config.thinking` (preserves pinned static thinking configuration).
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
///
/// Rejects more than [`MAX_GOOGLE_STOP_SEQUENCES`] (5) stop sequences fail-closed.
pub(super) fn build_generation_config(
    config: &GoogleGeminiConfig,
    model: &str,
    encode_options: &EncodeOptions<'_>,
) -> Result<Option<Value>, GoogleError> {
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
        if stop_sequences.len() > MAX_GOOGLE_STOP_SEQUENCES {
            return Err(GoogleError::InvalidConfig(format!(
                "Google Gemini accepts at most {MAX_GOOGLE_STOP_SEQUENCES} stop sequences, got {}",
                stop_sequences.len()
            )));
        }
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
        Ok(None)
    } else {
        Ok(Some(Value::Object(cfg)))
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
