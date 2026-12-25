//! Verbatim `thoughtSignature` replay encoding and `ReplayAttachment` resolution for Google
//! Gemini model turns (RFC-0001 §4.4 Slot 1, R9, B4).

use std::collections::HashMap;

use oms_contracts::{
    CanonicalMessage, ContentBlock, ExecutionOwner, LogicalCallId, MessageRole,
    ProviderRequestPlan, ReplayCompatibilityKey, ReplayMode, ToolCallSpec, TurnId,
};
use oms_provider_support::{scrub_error_label, wire_call_ids::native_call_id};
use serde_json::{Map, Value, json};

use super::options::{ImageSlotKey, RequestImagePlan};
use crate::{
    config::PROVIDER_MODULE_ID,
    error::{GoogleError, MalformedCorrelationKind},
    replay::{
        GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
        GoogleSignedPartKind, GoogleSignedPartRecord, GoogleSignedSegment, ReplayPayloadStore,
        load_verified_payload,
    },
};

pub(super) struct ResolvedReplay {
    pub(super) signed_parts_by_msg_idx: HashMap<usize, Vec<GoogleSignedPartRecord>>,
    pub(super) correlations_by_logical: HashMap<LogicalCallId, GoogleCallCorrelation>,
    pub(super) stripped_foreign_attachments: usize,
}

/// Parts of a model turn in the order in which the model wrote them.
///
/// The position in a signed record counts the logical items that are sent back: all signed items,
/// and text and calls without a signature. Segmented records expand back into their verbatim wire
/// pieces while advancing the logical index by one.
pub(super) fn encode_model_parts(
    msg: &CanonicalMessage,
    msg_idx: usize,
    signed_records: &[GoogleSignedPartRecord],
    image_plan: &mut RequestImagePlan,
) -> Result<Vec<Value>, GoogleError> {
    let mut signed: Vec<&GoogleSignedPartRecord> = signed_records.iter().collect();
    signed.sort_by_key(|record| record.part_index);
    let mut signed = signed.into_iter().peekable();

    let mut parts: Vec<Value> = Vec::new();
    let mut logical_index = 0usize;
    for (block_idx, block) in msg.content.iter().enumerate() {
        let mut part = match block {
            ContentBlock::Text { text } if !text.is_empty() => json!({ "text": text }),
            ContentBlock::ToolCall(spec) if spec.execution_owner == ExecutionOwner::Host => {
                encode_function_call_part(spec)?
            }
            ContentBlock::ImageRef {
                blob_ref,
                media_type,
            } => image_plan
                .take(
                    ImageSlotKey {
                        message: msg_idx,
                        block: block_idx,
                        tool_result_part: None,
                    },
                    blob_ref,
                    media_type,
                )?
                .into_content_part(),
            ContentBlock::ArtifactRef {
                blob_ref,
                media_type,
                label,
            } => {
                let display = label.as_deref().unwrap_or(blob_ref.as_str());
                json!({ "text": format!("[artifact: {display} ({media_type})]") })
            }
            ContentBlock::Redacted { reason, .. } => {
                json!({ "text": format!("[redacted: {reason}]") })
            }
            // Signed thoughts come from the verified attachment. Foreign or unsigned reasoning
            // is never sent as a thought or as plain text.
            ContentBlock::Reasoning { .. }
            | ContentBlock::Text { .. }
            | ContentBlock::ToolCall(_)
            | ContentBlock::ToolResult(_) => continue,
        };

        while let Some(record) =
            signed.next_if(|record| record.part_index <= logical_index && is_whole_part(record))
        {
            push_signed_parts(&mut parts, record);
            logical_index += 1;
        }
        let mut expanded = false;
        if let Some(record) = signed.next_if(|record| record.part_index == logical_index) {
            if signs_block(record, block) {
                if !record.segments.is_empty() {
                    push_signed_parts(&mut parts, record);
                    expanded = true;
                } else if let Some(fields) = part.as_object_mut() {
                    fields.insert(
                        "thoughtSignature".to_owned(),
                        Value::String(record.thought_signature.clone()),
                    );
                }
            }
        }
        if !expanded {
            parts.push(part);
        }
        logical_index += 1;
    }
    for record in signed.filter(|record| is_whole_part(record)) {
        push_signed_parts(&mut parts, record);
    }
    Ok(parts)
}

/// Whether the record holds all of its part, so that the history has no block for it.
fn is_whole_part(record: &GoogleSignedPartRecord) -> bool {
    match record.kind {
        GoogleSignedPartKind::Thought => true,
        GoogleSignedPartKind::Text => {
            if record.segments.is_empty() {
                record.text.as_deref().is_none_or(str::is_empty)
            } else {
                record
                    .segments
                    .iter()
                    .all(|segment| segment.text.is_empty())
            }
        }
        GoogleSignedPartKind::FunctionCall => false,
    }
}

fn push_signed_parts(parts: &mut Vec<Value>, record: &GoogleSignedPartRecord) {
    if record.segments.is_empty() {
        let text = record.text.as_deref().unwrap_or_default();
        parts.push(wire_part(
            record.kind,
            text,
            Some(&record.thought_signature),
        ));
    } else {
        for segment in &record.segments {
            parts.push(wire_part(
                record.kind,
                &segment.text,
                segment.thought_signature.as_deref(),
            ));
        }
    }
}

fn wire_part(kind: GoogleSignedPartKind, text: &str, signature: Option<&str>) -> Value {
    let mut part = Map::new();
    if kind == GoogleSignedPartKind::Thought {
        part.insert("thought".to_owned(), Value::Bool(true));
    }
    part.insert("text".to_owned(), Value::String(text.to_owned()));
    if let Some(sig) = signature {
        part.insert("thoughtSignature".to_owned(), Value::String(sig.to_owned()));
    }
    Value::Object(part)
}

fn segments_match_text(segments: &[GoogleSignedSegment], expected: &str) -> bool {
    let mut rest = expected;
    for segment in segments {
        let Some(next) = rest.strip_prefix(segment.text.as_str()) else {
            return false;
        };
        rest = next;
    }
    rest.is_empty()
}

/// Whether the signature record was made for `block`.
fn signs_block(record: &GoogleSignedPartRecord, block: &ContentBlock) -> bool {
    match block {
        ContentBlock::Text { text } => {
            record.kind == GoogleSignedPartKind::Text
                && if record.segments.is_empty() {
                    record.text.as_deref() == Some(text)
                } else {
                    record.text.as_deref().is_none_or(|full| full == text)
                        && segments_match_text(&record.segments, text)
                }
        }
        ContentBlock::ToolCall(_) => record.kind == GoogleSignedPartKind::FunctionCall,
        _ => false,
    }
}

fn encode_function_call_part(spec: &ToolCallSpec) -> Result<Value, GoogleError> {
    if spec.tool_name.trim().is_empty() {
        return Err(GoogleError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
            logical_call_ids: vec![spec.logical_call_id],
            native_call_id: spec
                .provider_call_id
                .as_ref()
                .map(|id| scrub_error_label(id.as_str())),
            detail: format!(
                "cannot replay host functionCall ({}) with empty tool_name",
                spec.logical_call_id
            ),
        });
    }

    let mut fc = Map::new();
    fc.insert("name".to_owned(), Value::String(spec.tool_name.clone()));
    fc.insert("args".to_owned(), spec.arguments_json.clone());
    if let Some(native_id) = native_call_id(spec.provider_call_id.as_ref()) {
        let trimmed = native_id.as_str().trim();
        if !trimmed.is_empty() {
            fc.insert("id".to_owned(), Value::String(trimmed.to_owned()));
        }
    }

    Ok(json!({ "functionCall": fc }))
}

pub(super) fn resolve_replay_attachments(
    plan: &ProviderRequestPlan,
    compat_key: &ReplayCompatibilityKey,
    replay_store: Option<&dyn ReplayPayloadStore>,
) -> Result<ResolvedReplay, GoogleError> {
    let mut signed_parts_by_msg_idx: HashMap<usize, Vec<GoogleSignedPartRecord>> = HashMap::new();
    let mut correlations_by_logical: HashMap<LogicalCallId, GoogleCallCorrelation> = HashMap::new();
    let mut stripped_foreign_attachments = 0usize;

    for att in &plan.replay_attachments {
        if att.owner.as_str() != PROVIDER_MODULE_ID || &att.compatibility_key != compat_key {
            stripped_foreign_attachments += 1;
            continue;
        }
        let Some(store) = replay_store else {
            continue;
        };

        match att.replay_mode {
            ReplayMode::SignedBlock => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: GoogleSignedBlocksPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        GoogleError::ReplayIntegrityError(format!(
                            "failed to decode SignedBlock payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;
                if payload.parts.is_empty() {
                    continue;
                }
                if let Some(target_idx) =
                    find_reply_index(&plan.messages, &att.covered_entries, payload.turn_id)
                {
                    signed_parts_by_msg_idx
                        .entry(target_idx)
                        .or_default()
                        .extend(payload.parts);
                }
            }

            ReplayMode::CorrelationMetadata => {
                let Some(raw_bytes) = load_verified_payload(store, &att.payload_ref)? else {
                    continue;
                };
                let payload: GoogleCorrelationPayload = serde_json::from_slice(&raw_bytes)
                    .map_err(|error| {
                        GoogleError::ReplayIntegrityError(format!(
                            "failed to decode CorrelationMetadata payload {}: {error}",
                            att.payload_ref
                        ))
                    })?;
                for corr in payload.correlations {
                    correlations_by_logical.insert(corr.logical_call_id, corr);
                }
            }

            ReplayMode::AppendDelta | ReplayMode::ReplacePrefix | ReplayMode::NativeCompaction => {}
        }
    }

    Ok(ResolvedReplay {
        signed_parts_by_msg_idx,
        correlations_by_logical,
        stripped_foreign_attachments,
    })
}

/// Index of the reply that a payload came with.
///
/// `covered_entries` are the entries of the request, so the reply is never one of them. It has
/// the turn ID of the request, or else directly follows the last covered entry.
fn find_reply_index(
    messages: &[CanonicalMessage],
    covered_entries: &[u64],
    turn_id: TurnId,
) -> Option<usize> {
    let same_turn = messages
        .iter()
        .rposition(|msg| msg.role == MessageRole::Assistant && msg.turn_id == turn_id);
    if same_turn.is_some() {
        return same_turn;
    }

    let last_covered = *covered_entries.last()?;
    let next_index = messages
        .iter()
        .position(|msg| msg.entry_id == last_covered)?
        .checked_add(1)?;
    // After a compaction the next message can be a later reply, which has another parent.
    let is_reply = messages.get(next_index).is_some_and(|msg| {
        msg.role == MessageRole::Assistant
            && msg
                .parent_entry_id
                .is_none_or(|parent| parent == last_covered)
    });
    is_reply.then_some(next_index)
}
