//! Multimodal `ImageRef` wire encoding and Wave 0 [`ModelRequestOptions`] mapping for
//! Google Gemini `GenerateContent` requests (RFC-0001 §4.4 Slot 1, `CS-34`, `CS-37`).

use oms_contracts::{BlobRef, ModelRequestOptions, SamplingParams, ServiceTier};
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
