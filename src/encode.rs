//! Google Gemini `GenerateContent` API request encoder (RFC-0001 §4.4 Slot 1, R9–R11, B4).
//!
//! Guarantees:
//! - Encodes `systemInstruction`, `contents` (`user` / `model` roles), `tools: [{ functionDeclarations }]`,
//!   top-level `serviceTier` (when non-default), and `generationConfig` (`temperature`, `topP`,
//!   `topK`, `maxOutputTokens`, `stopSequences`, `thinkingConfig`).
//! - Resolves and encodes canonical [`ContentBlock::ImageRef`] blocks into native Gemini
//!   `{"inlineData": {"mimeType": ..., "data": ...}}` parts within [`MAX_TOTAL_INLINE_IMAGE_BYTES`],
//!   degrading gracefully to `[image_ref: ...]` placeholder text when no resolver is configured or
//!   when an image is unavailable, oversized, `image/gif`, or outside the request budget.
//! - Preserves verbatim `thoughtSignature` values from compatible `ReplayMode::SignedBlock`
//!   attachments on `thought`, `text`, and `functionCall` parts without moving, reformatting,
//!   or downgrading them; cleanly ignores/strips foreign or incompatible signed attachments.
//! - Merges contiguous `MessageRole::Tool` results into a single `user` turn with
//!   `functionResponse` parts ordered strictly in canonical `functionCall` order (supporting
//!   both explicit `functionCall.id` and positional id-less Gemini correlation), attaching
//!   tool-result images in `functionResponse.parts` on Gemini 3+ models and in a labeled
//!   follow-up `user` turn on older Gemini models.

mod options;
mod replay;

use std::collections::{HashMap, HashSet};

use oms_contracts::{
    CanonicalMessage, ContentBlock, ContentDigest, EffortPolicy, ExecutionOwner, LogicalCallId,
    MessageRole, ModelRequestOptions, ProviderCallId, ProviderRequestPlan, ReplayCompatibilityKey,
    ThinkingEffort, ToolDescriptor, ToolOutcome, ToolResultBlock,
};
pub use oms_provider_support::media::{
    EncodedImageBlock, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES, validate_image_media_type,
};
use oms_provider_support::{
    plain_text, projection_digest, resolve_request_contributions, scrub_error_label,
    turn_local_position, wire_call_ids::native_call_id,
};
pub use oms_sdk::{ContributionResolver, InMemoryContributionResolver};
use serde_json::{Map, Value, json};

pub use self::options::{
    MAX_GOOGLE_REQUEST_IMAGES, MAX_GOOGLE_STOP_SEQUENCES, MAX_TOTAL_INLINE_IMAGE_BYTES,
    effective_cache_retention, effective_service_tier, encode_service_tier,
};
use self::{
    options::{
        ImageSlotKey, RequestImagePlan, ResolvedImagePart, build_generation_config,
        encode_tool_outcome_parts, image_placeholder_text, resolve_cached_content,
    },
    replay::{encode_model_parts, resolve_replay_attachments},
};
use crate::{
    config::{GoogleGeminiConfig, validate_model_id},
    error::{GoogleError, MalformedCorrelationKind},
    model_rules::model_supports_function_response_parts,
    replay::{GoogleCallCorrelation, ReplayPayloadStore},
};

/// Options controlling Gemini request encoding (contribution lookup, verbatim replay store,
/// multimodal image payload resolution, additive [`ModelRequestOptions`], model-aware
/// [`EffortPolicy`], and per-request `cachedContent` overrides).
#[derive(Default)]
pub struct EncodeOptions<'a> {
    pub contribution_resolver: Option<&'a dyn ContributionResolver>,
    pub replay_store: Option<&'a dyn ReplayPayloadStore>,
    pub image_resolver: Option<&'a dyn ImagePayloadResolver>,
    pub model_options: Option<&'a ModelRequestOptions>,
    pub effort_policy: Option<EffortPolicy>,
    pub parent_effort: Option<ThinkingEffort>,
    pub hide_thinking_summary: Option<bool>,
    pub cached_content: Option<&'a str>,
}

impl<'a> EncodeOptions<'a> {
    pub const fn new() -> Self {
        Self {
            contribution_resolver: None,
            replay_store: None,
            image_resolver: None,
            model_options: None,
            effort_policy: None,
            parent_effort: None,
            hide_thinking_summary: None,
            cached_content: None,
        }
    }

    pub const fn with_contribution_resolver(
        mut self,
        resolver: &'a dyn ContributionResolver,
    ) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    pub const fn with_replay_store(mut self, store: &'a dyn ReplayPayloadStore) -> Self {
        self.replay_store = Some(store);
        self
    }

    /// Supply an [`ImagePayloadResolver`] to resolve canonical [`ContentBlock::ImageRef`] blocks
    /// into native Gemini `inlineData` parts.
    pub const fn with_image_resolver(mut self, resolver: &'a dyn ImagePayloadResolver) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Supply per-request [`ModelRequestOptions`] (`SamplingParams`, `ServiceTier`,
    /// `CacheRetention`).
    pub const fn with_model_options(mut self, model_options: &'a ModelRequestOptions) -> Self {
        self.model_options = Some(model_options);
        self
    }

    /// Supply a per-request model-aware [`EffortPolicy`] overriding config thinking settings.
    pub const fn with_effort_policy(mut self, effort_policy: EffortPolicy) -> Self {
        self.effort_policy = Some(effort_policy);
        self
    }

    /// Shorthand for `.with_effort_policy(EffortPolicy::Persistent(effort))`.
    pub const fn with_thinking_effort(self, effort: ThinkingEffort) -> Self {
        self.with_effort_policy(EffortPolicy::Persistent(effort))
    }

    /// Supply the parent session's [`ThinkingEffort`] for [`EffortPolicy::Inherit`].
    pub const fn with_parent_effort(mut self, parent_effort: ThinkingEffort) -> Self {
        self.parent_effort = Some(parent_effort);
        self
    }

    /// Override whether Google returns thought summaries (`includeThoughts`) on this request.
    pub const fn with_hide_thinking_summary(mut self, hide: bool) -> Self {
        self.hide_thinking_summary = Some(hide);
        self
    }

    /// Supply a per-request caller-owned Google `cachedContent` resource reference.
    pub const fn with_cached_content(mut self, cached_content: &'a str) -> Self {
        self.cached_content = Some(cached_content);
        self
    }
}

/// Output of [`encode_generate_content_request`] / [`encode_generate_content_request_with_options`].
#[derive(Debug, Clone, PartialEq)]
pub struct EncodedGenerateContentRequest {
    /// Target Gemini REST URL (`:streamGenerateContent?alt=sse` or `:generateContent`).
    ///
    /// Kept crate-private so a validated encoded request cannot be redirected before transport.
    pub(crate) endpoint_url: String,
    /// Serialized Gemini `GenerateContent` JSON request body.
    pub body: Value,
    /// Serialized UTF-8 JSON bytes ready for `HttpBrokerRequest.body`.
    pub body_bytes: Vec<u8>,
    /// Projection digest covering all messages in `plan.messages`.
    pub next_projection_digest: ContentDigest,
    /// Ordered canonical entry IDs covered by `plan.messages`.
    pub covered_entries: Vec<u64>,
    /// Compatibility key scoping this projection and replay attachments.
    pub compatibility_key: ReplayCompatibilityKey,
    /// Count of foreign or compatibility-mismatched `ReplayAttachment`s safely stripped.
    pub stripped_foreign_attachments: usize,
}

impl EncodedGenerateContentRequest {
    /// Return the validated Gemini REST endpoint selected for this request.
    pub fn endpoint_url(&self) -> &str {
        &self.endpoint_url
    }
}

/// Resolve the effective model identifier.
///
/// Only a literally empty `plan.model` falls back to `config.model`; untrimmed non-empty values
/// are preserved so validation rejects whitespace and control characters.
pub fn effective_model<'a>(
    config: &'a GoogleGeminiConfig,
    plan: &'a ProviderRequestPlan,
) -> &'a str {
    if plan.model.is_empty() {
        &config.model
    } else {
        &plan.model
    }
}

/// Deterministically compute the projection digest for `covered_entries` under `config`.
pub fn compute_projection_digest(
    config: &GoogleGeminiConfig,
    plan: &ProviderRequestPlan,
    covered_entries: &[u64],
) -> ContentDigest {
    projection_digest::compute_projection_digest(
        plan,
        covered_entries,
        &config.compatibility_key_for_model(effective_model(config, plan)),
        [
            ("model", json!(effective_model(config, plan))),
            (
                "system_instruction_override",
                json!(config.system_instruction_override),
            ),
        ],
    )
}

/// Map a canonical [`ToolDescriptor`] to a Gemini `functionDeclaration` JSON object.
pub fn encode_function_declaration(desc: &ToolDescriptor) -> Value {
    json!({
        "name": desc.tool_id,
        "description": desc.description,
        "parameters": desc.input_schema_json,
    })
}

/// Encode a canonical [`ToolOutcome`] into Gemini's `functionResponse.response` object
/// (`{"output": ...}` on success, `{"error": "<non-empty>"}` on error/denial/cancel/unknown),
/// formatting any [`ContentBlock::ImageRef`] blocks as `[image_ref: ...]` placeholder text.
pub fn encode_tool_outcome(outcome: &ToolOutcome) -> Value {
    match encode_tool_outcome_parts::<std::convert::Infallible>(
        outcome,
        |_, blob_ref, media_type| {
            Ok(ResolvedImagePart::Placeholder(image_placeholder_text(
                blob_ref, media_type,
            )))
        },
        None,
    ) {
        Ok(encoded) => encoded.response,
        Err(never) => match never {},
    }
}

/// Convenience wrapper around [`encode_generate_content_request_with_options`].
pub fn encode_generate_content_request(
    config: &GoogleGeminiConfig,
    plan: &ProviderRequestPlan,
) -> Result<EncodedGenerateContentRequest, GoogleError> {
    encode_generate_content_request_with_options(config, plan, &EncodeOptions::new())
}

/// Encode a frozen [`ProviderRequestPlan`] into a Google Gemini `GenerateContent` request.
pub fn encode_generate_content_request_with_options(
    config: &GoogleGeminiConfig,
    plan: &ProviderRequestPlan,
    options: &EncodeOptions<'_>,
) -> Result<EncodedGenerateContentRequest, GoogleError> {
    config.validate()?;
    if let Some(model_options) = options.model_options {
        model_options.validate()?;
    }

    if !plan.model.is_empty() {
        let _ = validate_model_id(&plan.model)?;
    }
    let model = effective_model(config, plan);
    let endpoint_url = config.try_endpoint_url_for_model(model)?;
    let compat_key = config.compatibility_key_for_model(model);
    let covered_entries: Vec<u64> = plan
        .messages
        .iter()
        .map(|message| message.entry_id)
        .collect();
    let next_projection_digest = compute_projection_digest(config, plan, &covered_entries);

    // 1. Resolve compatible ReplayAttachments (SignedBlock thoughtSignatures & CorrelationMetadata)
    //    and safely strip foreign / compatibility-mismatched attachments.
    let resolved_replay = resolve_replay_attachments(plan, &compat_key, options.replay_store)?;

    // 2. Build global call metadata table across the canonical transcript.
    let mut call_meta_by_logical: HashMap<LogicalCallId, (String, Option<ProviderCallId>)> =
        HashMap::new();
    for msg in &plan.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall(spec) = block {
                if spec.execution_owner == ExecutionOwner::Host {
                    call_meta_by_logical.insert(
                        spec.logical_call_id,
                        (
                            spec.tool_name.clone(),
                            native_call_id(spec.provider_call_id.as_ref()).cloned(),
                        ),
                    );
                }
            }
        }
    }

    // 3. Collect frozen InjectionReceipts not already embedded inside canonical messages.
    let mut embedded_injection_ids: HashSet<&str> = HashSet::new();
    for msg in &plan.messages {
        for receipt in &msg.injection_receipts {
            embedded_injection_ids.insert(receipt.injection_id.as_str());
        }
    }
    let contributions = resolve_request_contributions(
        plan,
        &embedded_injection_ids,
        options.contribution_resolver,
        None,
    )?;

    // 4. Assemble `systemInstruction` from config override, leading System messages,
    //    and SystemInstructions frozen contributions.
    let mut system_parts: Vec<Value> = Vec::new();
    if let Some(sys) = config
        .system_instruction_override
        .as_deref()
        .map(str::trim)
        .filter(|text| !text.is_empty())
    {
        system_parts.push(json!({ "text": sys }));
    }

    let mut msg_start_idx = 0usize;
    while let Some(system_msg) = plan
        .messages
        .get(msg_start_idx)
        .filter(|message| message.role == MessageRole::System)
    {
        let sys_text = plain_text(system_msg);
        if !sys_text.trim().is_empty() {
            system_parts.push(json!({ "text": sys_text }));
        }
        msg_start_idx += 1;
    }

    for contrib in contributions.system {
        if !contrib.trim().is_empty() {
            system_parts.push(json!({ "text": contrib }));
        }
    }

    let supports_fn_resp_parts = model_supports_function_response_parts(model);
    let mut image_plan =
        RequestImagePlan::resolve(&plan.messages, msg_start_idx, options.image_resolver)?;

    // 5. Encode `contents` (`user` and `model` turns).
    let mut contents: Vec<Value> = Vec::new();

    contents.extend(contributions.prefix.iter().map(|text| user_text(text)));

    let mut expected_call_order: Vec<(LogicalCallId, Option<ProviderCallId>, String)> = Vec::new();
    let mut idx = msg_start_idx;

    // Recall for the current run follows the older history, so that the history stays the same.
    let turn_local_idx = turn_local_position(&plan.messages);

    while let Some(msg) = plan.messages.get(idx) {
        if idx == turn_local_idx {
            contents.extend(contributions.turn_local.iter().map(|text| user_text(text)));
        }
        match msg.role {
            MessageRole::System | MessageRole::Developer | MessageRole::User => {
                let mut parts: Vec<Value> = Vec::new();
                let mut inline_results: Vec<(usize, usize, &ToolResultBlock)> = Vec::new();

                for (block_idx, block) in msg.content.iter().enumerate() {
                    match block {
                        ContentBlock::Text { text } => {
                            if !text.is_empty() {
                                parts.push(json!({ "text": text }));
                            }
                        }
                        ContentBlock::ImageRef {
                            blob_ref,
                            media_type,
                        } => {
                            parts.push(
                                image_plan
                                    .take(
                                        ImageSlotKey {
                                            message: idx,
                                            block: block_idx,
                                            tool_result_part: None,
                                        },
                                        blob_ref,
                                        media_type,
                                    )?
                                    .into_content_part(),
                            );
                        }
                        ContentBlock::ArtifactRef {
                            blob_ref,
                            media_type,
                            label,
                        } => {
                            let display = label.as_deref().unwrap_or(blob_ref.as_str());
                            parts.push(json!({
                                "text": format!("[artifact: {display} ({media_type})]"),
                            }));
                        }
                        ContentBlock::Redacted { reason, .. } => {
                            parts.push(json!({
                                "text": format!("[redacted: {reason}]"),
                            }));
                        }
                        ContentBlock::ToolResult(res) => {
                            inline_results.push((idx, block_idx, res));
                        }
                        ContentBlock::Reasoning { .. } | ContentBlock::ToolCall(_) => {}
                    }
                }

                if !inline_results.is_empty() {
                    let encoded_responses = encode_ordered_function_responses(
                        &inline_results,
                        &call_meta_by_logical,
                        &resolved_replay.correlations_by_logical,
                        &expected_call_order,
                        &mut image_plan,
                        supports_fn_resp_parts,
                    )?;
                    if !encoded_responses.function_response_parts.is_empty() {
                        contents.push(json!({
                            "role": "user",
                            "parts": encoded_responses.function_response_parts,
                        }));
                    }
                    let mut followup_parts = encoded_responses.followup_image_parts;
                    followup_parts.extend(parts);
                    if !followup_parts.is_empty() {
                        contents.push(json!({
                            "role": "user",
                            "parts": followup_parts,
                        }));
                    }
                    expected_call_order.clear();
                } else if !parts.is_empty() {
                    contents.push(json!({
                        "role": "user",
                        "parts": parts,
                    }));
                }

                idx += 1;
            }

            MessageRole::Assistant => {
                expected_call_order = extract_host_call_order(msg);
                let signed_records = resolved_replay
                    .signed_parts_by_msg_idx
                    .get(&idx)
                    .map_or(&[][..], Vec::as_slice);

                let parts = encode_model_parts(msg, idx, signed_records, &mut image_plan)?;
                if !parts.is_empty() {
                    contents.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }

                idx += 1;
            }

            MessageRole::Tool => {
                // Gemini requires all parallel functionResponse parts of one model turn to live
                // inside a SINGLE contiguous `user` turn ordered canonically matching `functionCall`s!
                let mut grouped_results: Vec<(usize, usize, &ToolResultBlock)> = Vec::new();
                while let Some(tool_msg) = plan
                    .messages
                    .get(idx)
                    .filter(|message| message.role == MessageRole::Tool)
                {
                    for (block_idx, block) in tool_msg.content.iter().enumerate() {
                        if let ContentBlock::ToolResult(res) = block {
                            grouped_results.push((idx, block_idx, res));
                        }
                    }
                    idx += 1;
                }

                let encoded_responses = encode_ordered_function_responses(
                    &grouped_results,
                    &call_meta_by_logical,
                    &resolved_replay.correlations_by_logical,
                    &expected_call_order,
                    &mut image_plan,
                    supports_fn_resp_parts,
                )?;
                if !encoded_responses.function_response_parts.is_empty() {
                    contents.push(json!({
                        "role": "user",
                        "parts": encoded_responses.function_response_parts,
                    }));
                }
                if !encoded_responses.followup_image_parts.is_empty() {
                    contents.push(json!({
                        "role": "user",
                        "parts": encoded_responses.followup_image_parts,
                    }));
                }
                expected_call_order.clear();
            }
        }
    }

    if turn_local_idx >= plan.messages.len() {
        contents.extend(contributions.turn_local.iter().map(|text| user_text(text)));
    }

    // 6. Assemble top-level Gemini GenerateContent request body.
    let mut body = Map::new();
    body.insert("contents".to_owned(), Value::Array(contents));

    if !system_parts.is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": system_parts }),
        );
    }

    if !plan.tools.is_empty() {
        let decls: Vec<Value> = plan.tools.iter().map(encode_function_declaration).collect();
        body.insert(
            "tools".to_owned(),
            json!([{ "functionDeclarations": decls }]),
        );
    }

    if let Some(gen_cfg) = build_generation_config(config, model, options)? {
        body.insert("generationConfig".to_owned(), gen_cfg);
    }

    let resolved_tier = effective_service_tier(config, options.model_options);
    if let Some(service_tier) = encode_service_tier(resolved_tier) {
        body.insert(
            "serviceTier".to_owned(),
            Value::String(service_tier.to_owned()),
        );
    }

    // Gemini handles implicit prompt caching automatically and binds explicit caching to
    // caller-managed `cachedContent` resources rather than per-request cache-retention TTL
    // wire fields; validate any configured or per-request `cachedContent` reference fail-closed
    // and reject conflicting request-level `systemInstruction` or `tools`.
    let _effective_retention = effective_cache_retention(config, options.model_options);
    if let Some(cached) = resolve_cached_content(
        config,
        options,
        !system_parts.is_empty(),
        !plan.tools.is_empty(),
    )? {
        body.insert("cachedContent".to_owned(), Value::String(cached));
    }

    let body_val = Value::Object(body);
    let body_bytes =
        serde_json::to_vec(&body_val).map_err(|error| GoogleError::Json(error.to_string()))?;

    Ok(EncodedGenerateContentRequest {
        endpoint_url,
        body: body_val,
        body_bytes,
        next_projection_digest,
        covered_entries,
        compatibility_key: compat_key,
        stripped_foreign_attachments: resolved_replay.stripped_foreign_attachments,
    })
}

fn user_text(text: &str) -> Value {
    json!({ "role": "user", "parts": [{ "text": text }] })
}

fn extract_host_call_order(
    msg: &CanonicalMessage,
) -> Vec<(LogicalCallId, Option<ProviderCallId>, String)> {
    msg.content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => Some((
                spec.logical_call_id,
                spec.provider_call_id.clone(),
                spec.tool_name.clone(),
            )),
            _ => None,
        })
        .collect()
}

struct EncodedFunctionResponses {
    function_response_parts: Vec<Value>,
    followup_image_parts: Vec<Value>,
}

struct ResolvedToolResponse<'a> {
    canonical_pos: usize,
    orig_idx: usize,
    msg_idx: usize,
    block_idx: usize,
    result: &'a ToolResultBlock,
    tool_name: String,
    native_id: Option<String>,
}

fn encode_ordered_function_responses(
    results: &[(usize, usize, &ToolResultBlock)],
    call_meta_by_logical: &HashMap<LogicalCallId, (String, Option<ProviderCallId>)>,
    correlations_by_logical: &HashMap<LogicalCallId, GoogleCallCorrelation>,
    expected_call_order: &[(LogicalCallId, Option<ProviderCallId>, String)],
    image_plan: &mut RequestImagePlan,
    supports_function_response_parts: bool,
) -> Result<EncodedFunctionResponses, GoogleError> {
    let mut resolved: Vec<ResolvedToolResponse<'_>> = Vec::with_capacity(results.len());

    for (orig_idx, (msg_idx, block_idx, result)) in results.iter().enumerate() {
        let corr_meta = correlations_by_logical.get(&result.logical_call_id);
        let call_meta = call_meta_by_logical.get(&result.logical_call_id);

        let tool_name = if !result.tool_name.trim().is_empty() {
            result.tool_name.clone()
        } else if let Some((name, _)) = call_meta {
            name.clone()
        } else if let Some(corr) = corr_meta {
            corr.tool_name.clone()
        } else {
            return Err(GoogleError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
                logical_call_ids: vec![result.logical_call_id],
                native_call_id: result
                    .provider_call_id
                    .as_ref()
                    .map(|id| scrub_error_label(id.as_str())),
                detail: format!(
                    "cannot encode Gemini functionResponse ({}) without tool_name",
                    result.logical_call_id
                ),
            });
        };

        // Explicit `id` is preserved ONLY when present (never fabricated for positional Gemini turns!).
        let native_id = native_call_id(result.provider_call_id.as_ref())
            .or_else(|| match call_meta {
                Some((_, id)) => id.as_ref(),
                None => corr_meta.and_then(|corr| corr.provider_call_id.as_ref()),
            })
            .map(|id| id.as_str().trim().to_owned())
            .filter(|trimmed| !trimmed.is_empty());

        // Determine canonical position: preceding model call order first, then recorded CorrelationMetadata ordinal.
        let canonical_pos = expected_call_order
            .iter()
            .position(|(exp_logical, exp_native, _)| {
                *exp_logical == result.logical_call_id
                    || (native_id.is_some()
                        && exp_native.as_ref().map(ProviderCallId::as_str) == native_id.as_deref())
            })
            .or_else(|| corr_meta.map(|corr| corr.call_ordinal))
            .unwrap_or(usize::MAX);

        resolved.push(ResolvedToolResponse {
            canonical_pos,
            orig_idx,
            msg_idx: *msg_idx,
            block_idx: *block_idx,
            result,
            tool_name,
            native_id,
        });
    }

    resolved.sort_by_key(|item| (item.canonical_pos, item.orig_idx));

    let mut emitted_logical: HashSet<LogicalCallId> = HashSet::new();
    let mut function_response_parts: Vec<Value> = Vec::with_capacity(resolved.len());
    let mut followup_image_parts: Vec<Value> = Vec::new();
    let mut legacy_image_counter: usize = 0;

    for item in resolved {
        if !emitted_logical.insert(item.result.logical_call_id) {
            continue;
        }
        let label_counter =
            (!supports_function_response_parts).then_some(&mut legacy_image_counter);
        let encoded = encode_tool_outcome_parts(
            &item.result.outcome,
            |sub_idx, blob_ref, media_type| {
                image_plan.take(
                    ImageSlotKey {
                        message: item.msg_idx,
                        block: item.block_idx,
                        tool_result_part: Some(sub_idx),
                    },
                    blob_ref,
                    media_type,
                )
            },
            label_counter,
        )?;
        let (response_obj, inline_images) = (encoded.response, encoded.inline_images);
        let mut fr = Map::new();
        fr.insert("name".to_owned(), Value::String(item.tool_name));
        fr.insert("response".to_owned(), response_obj);
        if let Some(id) = item.native_id {
            fr.insert("id".to_owned(), Value::String(id));
        }
        if supports_function_response_parts && !inline_images.is_empty() {
            let nested_parts: Vec<Value> =
                inline_images.into_iter().map(|(_, part)| part).collect();
            fr.insert("parts".to_owned(), Value::Array(nested_parts));
        } else {
            for (label, image_part) in inline_images {
                if let Some(label_text) = label {
                    followup_image_parts.push(json!({ "text": label_text }));
                }
                followup_image_parts.push(image_part);
            }
        }
        function_response_parts.push(json!({ "functionResponse": Value::Object(fr) }));
    }

    Ok(EncodedFunctionResponses {
        function_response_parts,
        followup_image_parts,
    })
}
