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
            push_signed_parts(&mut parts, record)?;
            logical_index += 1;
        }
        let signature = signed
            .next_if(|record| record.part_index == logical_index)
            .filter(|record| signs_block(record, block));
        match signature {
            Some(record) if !record.segments.is_empty() => {
                push_signed_parts(&mut parts, record)?;
            }
            Some(record) => {
                if let Some(fields) = part.as_object_mut() {
                    fields.insert(
                        "thoughtSignature".to_owned(),
                        Value::String(record.thought_signature.clone()),
                    );
                }
                parts.push(part);
            }
            None => parts.push(part),
        }
        logical_index += 1;
    }
    for record in signed.filter(|record| is_whole_part(record)) {
        push_signed_parts(&mut parts, record)?;
    }
    Ok(parts)
}

/// Whether the record holds all of its part, so that the history has no block for it.
fn is_whole_part(record: &GoogleSignedPartRecord) -> bool {
    match record.kind {
        GoogleSignedPartKind::Thought => true,
        GoogleSignedPartKind::Text => record.text.as_deref().is_none_or(str::is_empty),
        GoogleSignedPartKind::FunctionCall => false,
    }
}

fn push_signed_parts(
    parts: &mut Vec<Value>,
    record: &GoogleSignedPartRecord,
) -> Result<(), GoogleError> {
    let text = record.text.as_deref().unwrap_or_default();
    if record.segments.is_empty() {
        parts.push(wire_part(
            record.kind,
            text,
            Some(&record.thought_signature),
        ));
        return Ok(());
    }

    let mut offset = 0usize;
    for segment in &record.segments {
        let end = offset.checked_add(segment.byte_len).ok_or_else(|| {
            GoogleError::ReplayIntegrityError(
                "signed replay segment byte length overflowed".to_owned(),
            )
        })?;
        let piece = text.get(offset..end).ok_or_else(|| {
            GoogleError::ReplayIntegrityError(
                "signed replay segment lengths do not align with UTF-8 text".to_owned(),
            )
        })?;
        parts.push(wire_part(
            record.kind,
            piece,
            segment.thought_signature.as_deref(),
        ));
        offset = end;
    }
    if offset != text.len() {
        return Err(GoogleError::ReplayIntegrityError(
            "signed replay segment lengths do not cover the full text".to_owned(),
        ));
    }
    Ok(())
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

fn validate_signed_record(record: &GoogleSignedPartRecord) -> Result<(), GoogleError> {
    if record.thought_signature.is_empty() {
        return Err(GoogleError::ReplayIntegrityError(
            "signed replay record contains an empty thoughtSignature".to_owned(),
        ));
    }
    if record.kind == GoogleSignedPartKind::FunctionCall {
        if !record.segments.is_empty() || record.text.is_some() {
            return Err(GoogleError::ReplayIntegrityError(
                "functionCall signed replay record contains text segments".to_owned(),
            ));
        }
        return Ok(());
    }

    let text = record.text.as_deref().ok_or_else(|| {
        GoogleError::ReplayIntegrityError(
            "text/thought signed replay record is missing its text".to_owned(),
        )
    })?;
    let mut end = 0usize;
    for segment in &record.segments {
        if segment
            .thought_signature
            .as_deref()
            .is_some_and(str::is_empty)
        {
            return Err(GoogleError::ReplayIntegrityError(
                "signed replay segment contains an empty thoughtSignature".to_owned(),
            ));
        }
        end = end.checked_add(segment.byte_len).ok_or_else(|| {
            GoogleError::ReplayIntegrityError(
                "signed replay segment byte lengths overflow usize".to_owned(),
            )
        })?;
        if end > text.len() || !text.is_char_boundary(end) {
            return Err(GoogleError::ReplayIntegrityError(
                "signed replay segment does not end on a valid UTF-8 boundary".to_owned(),
            ));
        }
    }
    if !record.segments.is_empty() && end != text.len() {
        return Err(GoogleError::ReplayIntegrityError(
            "signed replay segment lengths do not cover the full text".to_owned(),
        ));
    }
    Ok(())
}

fn segments_cover_text(segments: &[GoogleSignedSegment], text: &str) -> bool {
    let mut offset = 0usize;
    for segment in segments {
        let Some(end) = offset.checked_add(segment.byte_len) else {
            return false;
        };
        if text.get(offset..end).is_none() {
            return false;
        }
        offset = end;
    }
    offset == text.len()
}

/// Whether the signature record was made for `block`.
fn signs_block(record: &GoogleSignedPartRecord, block: &ContentBlock) -> bool {
    match block {
        ContentBlock::Text { text } => {
            record.kind == GoogleSignedPartKind::Text
                && record.text.as_deref() == Some(text)
                && (record.segments.is_empty() || segments_cover_text(&record.segments, text))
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
                for record in &payload.parts {
                    validate_signed_record(record)?;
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

#[cfg(test)]
mod tests {
    use super::validate_signed_record;
    use crate::replay::{GoogleSignedPartKind, GoogleSignedPartRecord, GoogleSignedSegment};

    fn text_record() -> GoogleSignedPartRecord {
        GoogleSignedPartRecord {
            part_index: 0,
            kind: GoogleSignedPartKind::Text,
            thought_signature: "sig".to_owned(),
            text: Some("é".to_owned()),
            segments: Vec::new(),
            tool_name: None,
            provider_call_id: None,
            logical_call_id: None,
        }
    }

    #[test]
    fn signed_replay_records_validate_utf8_coverage_and_nonempty_signatures() {
        let valid = GoogleSignedPartRecord {
            segments: vec![GoogleSignedSegment {
                byte_len: 2,
                thought_signature: Some("sig".to_owned()),
            }],
            ..text_record()
        };
        assert!(validate_signed_record(&valid).is_ok());

        let invalid_boundary = GoogleSignedPartRecord {
            segments: vec![
                GoogleSignedSegment {
                    byte_len: 1,
                    thought_signature: Some("sig".to_owned()),
                },
                GoogleSignedSegment {
                    byte_len: 1,
                    thought_signature: None,
                },
            ],
            ..text_record()
        };
        assert!(validate_signed_record(&invalid_boundary).is_err());

        let empty_record_signature = GoogleSignedPartRecord {
            thought_signature: String::new(),
            ..text_record()
        };
        assert!(validate_signed_record(&empty_record_signature).is_err());

        let empty_segment_signature = GoogleSignedPartRecord {
            segments: vec![GoogleSignedSegment {
                byte_len: 2,
                thought_signature: Some(String::new()),
            }],
            ..text_record()
        };
        assert!(validate_signed_record(&empty_segment_signature).is_err());
    }
}
