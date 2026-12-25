//! Turn finalization, RFC-0001 B4 function-call batch validation, safety/recitation isolation,
//! `ReplayAttachment` minting, and `usageMetadata` accounting for `oms-provider-google`.

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, ExecutionOwner, LogicalCallId, ModuleId, PROVIDER_ATTACHMENT_VERSION,
    ProviderCallId, ProviderEvent, ProviderFinishReason, ProviderTurnResult, ReplayAttachment,
    ReplayMode, TokenUsage, ToolCallSpec,
};
use oms_provider_support::scrub_error_label;
use serde_json::Value;

use super::{
    ExplicitIdField, ParseContext, PartState, PendingTurnFinalization, StreamAccumulator,
    join_pieces, pieces_to_segments,
};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{GoogleError, MalformedCorrelationKind},
    replay::{
        GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
        GoogleSignedPartKind, GoogleSignedPartRecord, ReplayPayloadStore, store_verified_payload,
    },
};

pub(super) fn prepare_turn_finalization(
    acc: StreamAccumulator,
    ctx: &ParseContext,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<PendingTurnFinalization, GoogleError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();
    let emitted_any_delta = acc.emitted_any_delta;
    let mut pending_events = Vec::new();
    if !acc.acknowledged {
        pending_events.push(ProviderEvent::RequestAcknowledged {
            response_id: acc.response_id.clone(),
            acknowledged_at_unix_ms: ctx.now_unix_ms,
        });
    }

    // ------------------------------------------------------------------------
    // Safety / Recitation / Prompt-Block / Malformed-Function-Call Isolation:
    // Emit `ProviderEvent::RefusalDiagnostic` and isolate blocked content from
    // canonical `assistant_content` and `tool_calls`!
    // ------------------------------------------------------------------------
    if let Some(ref block_reason) = acc.prompt_block_reason {
        let msg = acc
            .prompt_block_message
            .as_deref()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map_or_else(
                || format!("Prompt blocked by Gemini safety filter ({block_reason})"),
                |detail| format!("Prompt blocked ({block_reason}): {detail}"),
            );

        pending_events.push(ProviderEvent::RefusalDiagnostic {
            message: msg,
            provider_code: Some(block_reason.clone()),
        });
        if has_usage {
            pending_events.push(ProviderEvent::UsageUpdate(usage));
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content: Vec::new(),
            tool_calls: Vec::new(),
            finish_reason: ProviderFinishReason::ContentFilter,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        pending_events.push(ProviderEvent::Completed(result.clone()));
        return Ok(PendingTurnFinalization {
            result,
            emitted_any_delta,
            pending_events,
        });
    }

    if let Some(ref reason) = acc.finish_reason {
        if is_safety_or_refusal_finish_reason(reason) {
            let msg = format!("Gemini response isolated due to finishReason={reason}");
            pending_events.push(ProviderEvent::RefusalDiagnostic {
                message: msg,
                provider_code: Some(reason.clone()),
            });
            if has_usage {
                pending_events.push(ProviderEvent::UsageUpdate(usage));
            }

            let finish_reason = if is_malformed_finish_reason(reason) {
                ProviderFinishReason::Error
            } else {
                ProviderFinishReason::ContentFilter
            };

            let result = ProviderTurnResult {
                response_id: acc.response_id,
                assistant_content: Vec::new(),
                tool_calls: Vec::new(),
                finish_reason,
                usage,
                replay_attachments: Vec::new(),
                continuation: None,
            };
            pending_events.push(ProviderEvent::Completed(result.clone()));
            return Ok(PendingTurnFinalization {
                result,
                emitted_any_delta,
                pending_events,
            });
        }
    }

    // A reply that was broken off (e.g. `OTHER`, `LANGUAGE`, `TOO_MANY_TOOL_CALLS`)
    // keeps arrived text and unsigned reasoning, but never proposes or executes tool calls
    // or produces replay attachments.
    if let Some(finish_reason) = aborted_finish_reason(acc.finish_reason.as_deref()) {
        let mut assistant_content: Vec<ContentBlock> = Vec::new();
        for part in acc.parts {
            match part {
                PartState::Text { pieces } => {
                    let text = join_pieces(&pieces);
                    if !text.is_empty() {
                        assistant_content.push(ContentBlock::Text { text });
                    }
                }
                PartState::Thought { pieces, .. } => {
                    let text = join_pieces(&pieces);
                    if !text.is_empty() {
                        assistant_content.push(ContentBlock::Reasoning {
                            text,
                            signature: None,
                        });
                    }
                }
                PartState::FunctionCall { .. } => {}
            }
        }

        if has_usage {
            pending_events.push(ProviderEvent::UsageUpdate(usage));
        }

        let result = ProviderTurnResult {
            response_id: acc.response_id,
            assistant_content,
            tool_calls: Vec::new(),
            finish_reason,
            usage,
            replay_attachments: Vec::new(),
            continuation: None,
        };
        pending_events.push(ProviderEvent::Completed(result.clone()));
        return Ok(PendingTurnFinalization {
            result,
            emitted_any_delta,
            pending_events,
        });
    }

    // ------------------------------------------------------------------------
    // RFC-0001 B4: Validate all `functionCall` parts in the batch BEFORE
    // emitting ANY `ToolCallProposed` or `Completed` event!
    // ------------------------------------------------------------------------
    validate_function_call_batch(&acc.parts)?;

    let mut assistant_content: Vec<ContentBlock> = Vec::new();
    let mut tool_calls: Vec<ToolCallSpec> = Vec::new();
    let mut signed_parts: Vec<GoogleSignedPartRecord> = Vec::new();
    let mut correlations: Vec<GoogleCallCorrelation> = Vec::new();
    let mut has_host_tool_calls = false;

    let mut part_index = 0usize;
    for part in acc.parts {
        let is_sent_back = match part {
            PartState::Thought { pieces, .. } => {
                let text = join_pieces(&pieces);
                let first_sig = pieces
                    .iter()
                    .find_map(|piece| piece.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(ref sig) = first_sig {
                    signed_parts.push(GoogleSignedPartRecord {
                        part_index,
                        kind: GoogleSignedPartKind::Thought,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: pieces_to_segments(&pieces),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() || has_sig {
                    assistant_content.push(ContentBlock::Reasoning {
                        text,
                        signature: first_sig,
                    });
                }
                has_sig
            }

            PartState::Text { pieces } => {
                let text = join_pieces(&pieces);
                let first_sig = pieces
                    .iter()
                    .find_map(|piece| piece.thought_signature.clone());
                let has_sig = first_sig.is_some();
                if let Some(ref sig) = first_sig {
                    signed_parts.push(GoogleSignedPartRecord {
                        part_index,
                        kind: GoogleSignedPartKind::Text,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        segments: pieces_to_segments(&pieces),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                let non_empty = !text.is_empty();
                if non_empty {
                    assistant_content.push(ContentBlock::Text { text });
                }
                non_empty || has_sig
            }

            PartState::FunctionCall {
                logical_call_id,
                call_ordinal,
                raw_name,
                explicit_id,
                arguments_json,
                thought_signature,
            } => {
                let provider_call_id = match explicit_id {
                    ExplicitIdField::Omitted => None,
                    ExplicitIdField::Explicit(raw) => {
                        let trimmed = raw.trim();
                        Some(ProviderCallId::new(trimmed).map_err(|error| {
                            GoogleError::MalformedNativeCorrelation {
                                kind: MalformedCorrelationKind::EmptyExplicitCallId,
                                logical_call_ids: vec![logical_call_id],
                                native_call_id: Some(scrub_error_label(trimmed)),
                                detail: format!("invalid explicit functionCall.id: {error}"),
                            }
                        })?)
                    }
                };

                if let Some(sig) = thought_signature {
                    signed_parts.push(GoogleSignedPartRecord {
                        part_index,
                        kind: GoogleSignedPartKind::FunctionCall,
                        thought_signature: sig,
                        text: None,
                        segments: Vec::new(),
                        tool_name: Some(raw_name.clone()),
                        provider_call_id: provider_call_id
                            .as_ref()
                            .map(|id| id.as_str().to_owned()),
                        logical_call_id: Some(logical_call_id),
                    });
                }

                correlations.push(GoogleCallCorrelation {
                    logical_call_id,
                    provider_call_id: provider_call_id.clone(),
                    tool_name: raw_name.clone(),
                    call_ordinal,
                    execution_owner: ExecutionOwner::Host,
                });

                let spec = ToolCallSpec {
                    logical_call_id,
                    provider_call_id,
                    provider_item_id: None,
                    execution_owner: ExecutionOwner::Host,
                    tool_name: raw_name,
                    arguments_json,
                };
                has_host_tool_calls = true;
                assistant_content.push(ContentBlock::ToolCall(spec.clone()));
                tool_calls.push(spec);
                true
            }
        };
        part_index = part_index.saturating_add(usize::from(is_sent_back));
    }

    // Batch passed B4 validation cleanly: queue ToolCallProposed in canonical order.
    for spec in &tool_calls {
        pending_events.push(ProviderEvent::ToolCallProposed(spec.clone()));
    }

    if has_usage {
        pending_events.push(ProviderEvent::UsageUpdate(usage));
    }

    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        signed_parts,
        correlations,
        replay_store,
    )?;
    for att in &replay_attachments {
        pending_events.push(ProviderEvent::ReplayAttachmentProduced(att.clone()));
    }

    let finish_reason = determine_finish_reason(has_host_tool_calls, acc.finish_reason.as_deref());

    let result = ProviderTurnResult {
        response_id: acc.response_id,
        assistant_content,
        tool_calls,
        finish_reason,
        usage,
        replay_attachments,
        continuation: None,
    };

    pending_events.push(ProviderEvent::Completed(result.clone()));
    Ok(PendingTurnFinalization {
        result,
        emitted_any_delta,
        pending_events,
    })
}

/// Strictly enforce RFC-0001 B4 on all `functionCall` parts in the batch:
/// - Every `functionCall` MUST have a non-empty, non-whitespace `name`.
/// - Whenever Gemini emits an explicit `functionCall.id`, it MUST be non-empty, valid, and
///   unique across the entire batch (duplicate explicit IDs reject the whole batch before execution!).
/// - When Gemini API versions omit `functionCall.id`, positional correlation metadata is used
///   without fabricating synthetic native IDs.
fn validate_function_call_batch(parts: &[PartState]) -> Result<(), GoogleError> {
    let mut explicit_id_order: Vec<String> = Vec::new();
    let mut logical_ids_by_explicit: HashMap<String, Vec<LogicalCallId>> = HashMap::new();

    for part in parts {
        let PartState::FunctionCall {
            logical_call_id,
            raw_name,
            explicit_id,
            ..
        } = part
        else {
            continue;
        };

        if raw_name.trim().is_empty() {
            return Err(GoogleError::MalformedNativeCorrelation {
                kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
                logical_call_ids: vec![*logical_call_id],
                native_call_id: match explicit_id {
                    ExplicitIdField::Explicit(id) if !id.trim().is_empty() => {
                        Some(scrub_error_label(id.trim()))
                    }
                    _ => None,
                },
                detail: format!(
                    "functionCall ({logical_call_id}) missing or empty function name; batch rejected before execution"
                ),
            });
        }

        if let ExplicitIdField::Explicit(raw_id) = explicit_id {
            let trimmed = raw_id.trim();
            if trimmed.is_empty() {
                return Err(GoogleError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::EmptyExplicitCallId,
                    logical_call_ids: vec![*logical_call_id],
                    native_call_id: None,
                    detail: format!(
                        "functionCall `{}` ({logical_call_id}) supplied empty explicit id; batch rejected before execution",
                        scrub_error_label(raw_name)
                    ),
                });
            }
            if let Err(err) = ProviderCallId::new(trimmed) {
                return Err(GoogleError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::EmptyExplicitCallId,
                    logical_call_ids: vec![*logical_call_id],
                    native_call_id: Some(scrub_error_label(trimmed)),
                    detail: format!(
                        "functionCall `{}` ({logical_call_id}) supplied invalid explicit id: {err}",
                        scrub_error_label(raw_name)
                    ),
                });
            }

            let entry = logical_ids_by_explicit
                .entry(trimmed.to_owned())
                .or_insert_with(|| {
                    explicit_id_order.push(trimmed.to_owned());
                    Vec::new()
                });
            entry.push(*logical_call_id);
        }
    }

    for native_id in explicit_id_order {
        if let Some(logical_ids) = logical_ids_by_explicit.get(&native_id) {
            if logical_ids.len() > 1 {
                return Err(GoogleError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::DuplicateExplicitCallId,
                    logical_call_ids: logical_ids.clone(),
                    native_call_id: Some(scrub_error_label(&native_id)),
                    detail: format!(
                        "duplicate explicit Gemini functionCall.id `{}` across {} calls ({:?}); batch rejected before execution",
                        scrub_error_label(&native_id),
                        logical_ids.len(),
                        logical_ids
                    ),
                });
            }
        }
    }

    Ok(())
}

fn build_replay_attachments(
    ctx: &ParseContext,
    response_id: Option<&str>,
    signed_parts: Vec<GoogleSignedPartRecord>,
    correlations: Vec<GoogleCallCorrelation>,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<Vec<ReplayAttachment>, GoogleError> {
    let owner = ModuleId::new(PROVIDER_MODULE_ID)?;
    let format_version = semver::Version::parse(PROVIDER_ATTACHMENT_VERSION)
        .unwrap_or_else(|_| semver::Version::new(0, 1, 0));

    let mut attachments = Vec::new();

    if !signed_parts.is_empty() {
        let payload = GoogleSignedBlocksPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            parts: signed_parts,
        };
        let bytes =
            serde_json::to_vec(&payload).map_err(|error| GoogleError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner: owner.clone(),
            format_version: format_version.clone(),
            scope: format!("turn:{}:thought_signatures", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::SignedBlock,
        });
    }

    if !correlations.is_empty() {
        let payload = GoogleCorrelationPayload {
            response_id: response_id.map(ToOwned::to_owned),
            turn_id: ctx.turn_id,
            covered_entries: ctx.covered_entries.clone(),
            correlations,
        };
        let bytes =
            serde_json::to_vec(&payload).map_err(|error| GoogleError::Json(error.to_string()))?;
        let payload_ref = store_verified_payload(replay_store, bytes)?;

        attachments.push(ReplayAttachment {
            owner,
            format_version,
            scope: format!("turn:{}:correlation_metadata", ctx.turn_id.as_u64()),
            covered_entries: ctx.covered_entries.clone(),
            base_projection_digest: ctx.base_projection_digest.clone(),
            compatibility_key: ctx.compatibility_key.clone(),
            payload_ref,
            replay_mode: ReplayMode::CorrelationMetadata,
        });
    }

    Ok(attachments)
}

pub(super) fn is_safety_or_refusal_finish_reason(reason: &str) -> bool {
    matches!(
        reason,
        "SAFETY"
            | "RECITATION"
            | "PROHIBITED_CONTENT"
            | "BLOCKLIST"
            | "SPII"
            | "IMAGE_SAFETY"
            | "IMAGE_RECITATION"
            | "IMAGE_PROHIBITED_CONTENT"
            | "MALFORMED_FUNCTION_CALL"
            | "MALFORMED_RESPONSE"
            | "UNEXPECTED_TOOL_CALL"
    )
}

fn is_malformed_finish_reason(reason: &str) -> bool {
    matches!(
        reason,
        "MALFORMED_FUNCTION_CALL" | "MALFORMED_RESPONSE" | "UNEXPECTED_TOOL_CALL"
    )
}

/// Non-normal Gemini termination reasons (other than safety/refusal/malformed isolation)
/// that must never propose or execute tool calls or produce replay attachments.
fn aborted_finish_reason(finish_reason: Option<&str>) -> Option<ProviderFinishReason> {
    match finish_reason? {
        "STOP" | "MAX_TOKENS" | "CONTINUATION" => None,
        reason if is_safety_or_refusal_finish_reason(reason) => None,
        // Every other reason, such as `OTHER`, `LANGUAGE`, or `TOO_MANY_TOOL_CALLS`,
        // means that the reply was broken off.
        _ => Some(ProviderFinishReason::Error),
    }
}

fn determine_finish_reason(
    has_host_tool_calls: bool,
    finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if let Some(reason) = finish_reason {
        if is_malformed_finish_reason(reason) {
            return ProviderFinishReason::Error;
        }
        if is_safety_or_refusal_finish_reason(reason) {
            return ProviderFinishReason::ContentFilter;
        }
    }
    if let Some(aborted) = aborted_finish_reason(finish_reason) {
        return aborted;
    }
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match finish_reason {
        Some("STOP") | None => ProviderFinishReason::Stop,
        Some("MAX_TOKENS" | "CONTINUATION") => ProviderFinishReason::Length,
        // Every other reason, such as `OTHER`, `LANGUAGE`, or `TOO_MANY_TOOL_CALLS`,
        // means that the reply was broken off.
        Some(_) => ProviderFinishReason::Error,
    }
}

pub(super) fn parse_usage_metadata(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let candidates = val
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = val
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = val
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt = val
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| total.saturating_sub(candidates.saturating_add(thoughts)));
    let cached = val
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(prompt);

    Some(TokenUsage {
        input_tokens: prompt,
        output_tokens: candidates.saturating_add(thoughts),
        cached_input_tokens: cached,
        reasoning_tokens: thoughts,
    })
}

#[cfg(test)]
mod tests {
    use oms_contracts::ProviderFinishReason::{
        self, ContentFilter, Error, Length, Stop, ToolCalls,
    };

    use super::determine_finish_reason;

    #[test]
    fn determine_finish_reason_gates_tool_calls_on_finish_reason() {
        let cases: &[(Option<&str>, ProviderFinishReason, ProviderFinishReason)] = &[
            (None, ToolCalls, Stop),
            (Some("STOP"), ToolCalls, Stop),
            (Some("MAX_TOKENS"), ToolCalls, Length),
            (Some("CONTINUATION"), ToolCalls, Length),
            (Some("OTHER"), Error, Error),
            (Some("LANGUAGE"), Error, Error),
            (Some("TOO_MANY_TOOL_CALLS"), Error, Error),
            (Some("UNKNOWN_REASON"), Error, Error),
            (Some(""), Error, Error),
            (Some("SAFETY"), ContentFilter, ContentFilter),
            (Some("RECITATION"), ContentFilter, ContentFilter),
            (Some("MALFORMED_FUNCTION_CALL"), Error, Error),
            (Some("UNEXPECTED_TOOL_CALL"), Error, Error),
        ];
        for &(reason, expected_with_tools, expected_without_tools) in cases {
            assert_eq!(
                determine_finish_reason(true, reason),
                expected_with_tools,
                "has_host_tool_calls=true finish_reason={reason:?}"
            );
            assert_eq!(
                determine_finish_reason(false, reason),
                expected_without_tools,
                "has_host_tool_calls=false finish_reason={reason:?}"
            );
        }
    }
}
