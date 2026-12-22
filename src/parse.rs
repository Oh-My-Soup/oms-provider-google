//! Google Gemini `streamGenerateContent?alt=sse` SSE & JSON parser, verbatim
//! `thoughtSignature` capture, safety/recitation isolation, usage accounting, and
//! RFC-0001 B4 native function-call correlation validation.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
};

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{GoogleError, MalformedCorrelationKind},
    replay::{
        GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
        GoogleSignedPartKind, GoogleSignedPartRecord, ReplayPayloadStore, store_verified_payload,
    },
};

/// Hard upper bound on a single SSE/JSON response body (32 MiB) to prevent memory exhaustion.
pub const MAX_SSE_BODY_BYTES: usize = 32 * 1024 * 1024;

/// Hard upper bound on a single SSE line or accumulated SSE frame payload (4 MiB).
pub const MAX_SSE_LINE_BYTES: usize = 4 * 1024 * 1024;

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s during Gemini response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

/// Determine whether an HTTP response should be parsed as Server-Sent Events (SSE)
/// versus non-streaming JSON (single object or JSON chunk array).
pub fn is_sse_response(headers: &BTreeMap<String, String>, body: &[u8]) -> bool {
    for (name, value) in headers {
        if name.eq_ignore_ascii_case("content-type") {
            let lower = value.to_ascii_lowercase();
            if lower.contains("text/event-stream") {
                return true;
            }
            if lower.contains("application/json") {
                return false;
            }
        }
    }
    let rest = body
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .and_then(|pos| body.get(pos..))
        .unwrap_or_default();
    !rest.starts_with(b"{")
        && !rest.starts_with(b"[")
        && (rest.starts_with(b"data:") || rest.starts_with(b"event:") || rest.starts_with(b":"))
}

/// Tracks whether a Gemini `functionCall` omitted `"id"` (positional API version) or
/// explicitly supplied `"id"` (including empty/whitespace which B4 rejects!).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExplicitIdField {
    Omitted,
    Explicit(String),
}

#[derive(Debug, Clone)]
enum PartState {
    Thought {
        text: String,
        thought_signature: Option<String>,
    },
    Text {
        text: String,
        thought_signature: Option<String>,
    },
    FunctionCall {
        logical_call_id: LogicalCallId,
        call_ordinal: usize,
        raw_name: String,
        explicit_id: ExplicitIdField,
        arguments_json: Value,
        thought_signature: Option<String>,
    },
}

#[derive(Debug, Default)]
struct StreamAccumulator {
    acknowledged: bool,
    response_id: Option<String>,
    finish_reason: Option<String>,
    prompt_block_reason: Option<String>,
    prompt_block_message: Option<String>,
    usage: Option<TokenUsage>,
    parts: Vec<PartState>,
    next_call_ordinal: usize,
    seen_any_chunk: bool,
}

/// Parse a Gemini `streamGenerateContent?alt=sse` SSE stream, emitting canonical
/// [`ProviderEvent`]s onto `event_tx`, capturing verbatim `thoughtSignature` and
/// correlation metadata into `replay_store`, isolating safety/recitation blocks, and
/// enforcing RFC-0001 B4 validation before emitting any `ToolCallProposed` or `Completed`.
pub async fn parse_generate_content_stream(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(GoogleError::MalformedResponse(format!(
            "Google Gemini SSE body length {} exceeds maximum allowed {} bytes",
            sse_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }

    let text = std::str::from_utf8(sse_bytes).map_err(|error| {
        GoogleError::MalformedResponse(format!("SSE body is not valid UTF-8: {error}"))
    })?;

    let mut acc = StreamAccumulator::default();
    let mut current_data_lines: Vec<&str> = Vec::new();
    let mut current_frame_bytes: usize = 0;

    for line in text.lines().flat_map(|segment| segment.split('\r')) {
        if line.len() > MAX_SSE_LINE_BYTES {
            return Err(GoogleError::MalformedResponse(format!(
                "Google Gemini SSE line length {} exceeds maximum allowed {} bytes",
                line.len(),
                MAX_SSE_LINE_BYTES
            )));
        }
        if line.is_empty() {
            if !current_data_lines.is_empty() {
                current_frame_bytes = 0;
                let done = process_sse_data(&current_data_lines, &mut acc, ctx, id_alloc, event_tx)
                    .await?;
                current_data_lines.clear();
                if done {
                    break;
                }
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            let data = rest.strip_prefix(' ').unwrap_or(rest);
            let added = data
                .len()
                .saturating_add(usize::from(!current_data_lines.is_empty()));
            current_frame_bytes = current_frame_bytes.saturating_add(added);
            if current_frame_bytes > MAX_SSE_LINE_BYTES {
                return Err(GoogleError::MalformedResponse(format!(
                    "Google Gemini SSE frame data length {current_frame_bytes} exceeds maximum allowed {MAX_SSE_LINE_BYTES} bytes"
                )));
            }
            current_data_lines.push(data);
        }
    }

    if !current_data_lines.is_empty() {
        let _ = process_sse_data(&current_data_lines, &mut acc, ctx, id_alloc, event_tx).await?;
    }

    if !acc.seen_any_chunk {
        return Err(GoogleError::MalformedResponse(
            "Google Gemini SSE stream contained zero response chunks".to_owned(),
        ));
    }

    finalize_turn(acc, ctx, replay_store, event_tx).await
}

async fn process_sse_data(
    data_lines: &[&str],
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, GoogleError> {
    let raw: Cow<'_, str> = if let [line] = data_lines {
        Cow::Borrowed(*line)
    } else {
        Cow::Owned(data_lines.join("\n"))
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(false);
    }
    if trimmed == "[DONE]" {
        return Ok(true);
    }

    let chunk: Value = serde_json::from_str(trimmed).map_err(|error| {
        GoogleError::MalformedResponse(format!("invalid Gemini SSE JSON chunk: {error}"))
    })?;
    ingest_chunk(acc, &chunk, ctx, id_alloc, event_tx).await?;
    Ok(false)
}

/// Parse a non-streaming Gemini JSON response (either a single `GenerateContentResponse`
/// object or a JSON array of streamed response chunks).
pub async fn parse_generate_content_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    if json_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(GoogleError::MalformedResponse(format!(
            "Google Gemini JSON body length {} exceeds maximum allowed {} bytes",
            json_bytes.len(),
            MAX_SSE_BODY_BYTES
        )));
    }
    let payload: Value = serde_json::from_slice(json_bytes).map_err(|error| {
        GoogleError::MalformedResponse(format!("invalid Gemini JSON response body: {error}"))
    })?;

    let mut acc = StreamAccumulator::default();
    match &payload {
        Value::Object(_) => {
            ingest_chunk(&mut acc, &payload, ctx, id_alloc, event_tx).await?;
        }
        Value::Array(chunks) => {
            for chunk in chunks {
                ingest_chunk(&mut acc, chunk, ctx, id_alloc, event_tx).await?;
            }
        }
        _ => {
            return Err(GoogleError::MalformedResponse(
                "expected JSON object or array for Gemini response".to_owned(),
            ));
        }
    }

    if !acc.seen_any_chunk {
        return Err(GoogleError::MalformedResponse(
            "Gemini JSON response contained zero chunks".to_owned(),
        ));
    }

    finalize_turn(acc, ctx, replay_store, event_tx).await
}

async fn ingest_chunk(
    acc: &mut StreamAccumulator,
    chunk: &Value,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    if !chunk.is_object() {
        return Err(GoogleError::MalformedResponse(
            "expected Gemini response chunk to be a JSON object".to_owned(),
        ));
    }
    acc.seen_any_chunk = true;

    // Top-level or in-band error object.
    if let Some(err_obj) = chunk.get("error").filter(|error| !error.is_null()) {
        let (code, message) = extract_error_fields(Some(err_obj), "Google Gemini API error");
        return Err(GoogleError::ProviderResponseFailed { code, message });
    }

    if let Some(resp_id) = chunk
        .get("responseId")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
    {
        acc.response_id = Some(resp_id.to_owned());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;

    // Check `promptFeedback.blockReason` (prompt-level safety/policy block).
    if let Some(pf) = chunk.get("promptFeedback") {
        if let Some(block_reason) = pf
            .get("blockReason")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty() && *text != "BLOCK_REASON_UNSPECIFIED")
        {
            acc.prompt_block_reason = Some(block_reason.to_owned());
            acc.prompt_block_message = pf
                .get("blockReasonMessage")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned);
        }
    }

    if let Some(usage_val) = chunk.get("usageMetadata") {
        if let Some(usage) = parse_usage_metadata(usage_val) {
            acc.usage = Some(usage);
        }
    }

    // Ingest primary candidate (`candidates[0]`).
    if let Some(candidate) = chunk
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
    {
        if let Some(parts_arr) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for (part_idx, part) in parts_arr.iter().enumerate() {
                ingest_part(acc, part, part_idx == 0, id_alloc, event_tx).await?;
            }
        }
        if let Some(reason) = candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty() && *text != "FINISH_REASON_UNSPECIFIED")
        {
            acc.finish_reason = Some(reason.to_owned());
        }
    }

    Ok(())
}

async fn ingest_part(
    acc: &mut StreamAccumulator,
    part: &Value,
    allow_coalesce: bool,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    let thought_sig = part
        .get("thoughtSignature")
        .and_then(Value::as_str)
        .filter(|signature| !signature.is_empty())
        .map(ToOwned::to_owned);

    // 1. `functionCall` part
    if let Some(fc) = part.get("functionCall") {
        let logical_call_id = id_alloc.allocate()?;
        let call_ordinal = acc.next_call_ordinal;
        acc.next_call_ordinal += 1;

        let raw_name = fc
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();

        // Distinguish absent `"id"` (positional Gemini version) vs explicit `"id"` field
        // (which MUST be non-empty, valid, and unique across the batch per RFC-0001 B4!).
        let explicit_id = match fc.get("id") {
            None | Some(Value::Null) => ExplicitIdField::Omitted,
            Some(Value::String(id)) => ExplicitIdField::Explicit(id.clone()),
            Some(_) => ExplicitIdField::Explicit(String::new()),
        };

        let arguments_json = fc
            .get("args")
            .cloned()
            .filter(|value| !value.is_null())
            .unwrap_or_else(|| json!({}));

        if let Ok(args_str) = serde_json::to_string(&arguments_json) {
            if !args_str.is_empty() && args_str != "{}" {
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: args_str,
                    },
                )
                .await?;
            }
        }

        acc.parts.push(PartState::FunctionCall {
            logical_call_id,
            call_ordinal,
            raw_name,
            explicit_id,
            arguments_json,
            thought_signature: thought_sig,
        });
        return Ok(());
    }

    // 2. `thought: true` part (reasoning summary and/or signature-only thought part!)
    let is_thought = part.get("thought").and_then(Value::as_bool) == Some(true);
    if is_thought {
        let piece = part.get("text").and_then(Value::as_str).unwrap_or("");
        if !piece.is_empty() {
            send_event(
                event_tx,
                ProviderEvent::ReasoningDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
        }

        // Coalesce consecutive streaming thought deltas into the open Thought part while
        // retaining any non-empty verbatim `thoughtSignature` (never merging distinct parts
        // within the same chunk or moving signatures across distinct blocks).
        let can_coalesce = allow_coalesce
            && matches!(
                acc.parts.last(),
                Some(PartState::Thought {
                    thought_signature: existing_sig,
                    ..
                }) if existing_sig.is_none() || thought_sig.is_none() || existing_sig == &thought_sig
            );

        if can_coalesce {
            if let Some(PartState::Thought {
                text,
                thought_signature,
            }) = acc.parts.last_mut()
            {
                text.push_str(piece);
                if let Some(sig) = thought_sig {
                    *thought_signature = Some(sig);
                }
            }
        } else {
            acc.parts.push(PartState::Thought {
                text: piece.to_owned(),
                thought_signature: thought_sig,
            });
        }
        return Ok(());
    }

    // 3. Ordinary visible `text` part (may also carry a verbatim `thoughtSignature`).
    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        if !piece.is_empty() {
            send_event(
                event_tx,
                ProviderEvent::TextDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
        }

        let can_coalesce = allow_coalesce
            && matches!(
                acc.parts.last(),
                Some(PartState::Text {
                    thought_signature: existing_sig,
                    ..
                }) if existing_sig.is_none() || thought_sig.is_none() || existing_sig == &thought_sig
            );
        if can_coalesce {
            if let Some(PartState::Text {
                text,
                thought_signature,
            }) = acc.parts.last_mut()
            {
                text.push_str(piece);
                if let Some(sig) = thought_sig {
                    *thought_signature = Some(sig);
                }
            }
        } else if !piece.is_empty() || thought_sig.is_some() {
            acc.parts.push(PartState::Text {
                text: piece.to_owned(),
                thought_signature: thought_sig,
            });
        }
    }

    Ok(())
}

async fn finalize_turn(
    acc: StreamAccumulator,
    ctx: &ParseContext,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    let usage = acc.usage.unwrap_or_default();
    let has_usage = acc.usage.is_some();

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

        send_event(
            event_tx,
            ProviderEvent::RefusalDiagnostic {
                message: msg,
                provider_code: Some(block_reason.clone()),
            },
        )
        .await?;
        if has_usage {
            send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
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
        send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
        return Ok(result);
    }

    if let Some(ref reason) = acc.finish_reason {
        if is_safety_or_refusal_finish_reason(reason) {
            let msg = format!("Gemini response isolated due to finishReason={reason}");
            send_event(
                event_tx,
                ProviderEvent::RefusalDiagnostic {
                    message: msg,
                    provider_code: Some(reason.clone()),
                },
            )
            .await?;
            if has_usage {
                send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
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
            send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
            return Ok(result);
        }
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

    for (part_index, part) in acc.parts.into_iter().enumerate() {
        match part {
            PartState::Thought {
                text,
                thought_signature,
            } => {
                if let Some(ref sig) = thought_signature {
                    signed_parts.push(GoogleSignedPartRecord {
                        part_index,
                        kind: GoogleSignedPartKind::Thought,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() || thought_signature.is_some() {
                    assistant_content.push(ContentBlock::Reasoning {
                        text,
                        signature: thought_signature,
                    });
                }
            }

            PartState::Text {
                text,
                thought_signature,
            } => {
                if let Some(ref sig) = thought_signature {
                    signed_parts.push(GoogleSignedPartRecord {
                        part_index,
                        kind: GoogleSignedPartKind::Text,
                        thought_signature: sig.clone(),
                        text: Some(text.clone()),
                        tool_name: None,
                        provider_call_id: None,
                        logical_call_id: None,
                    });
                }
                if !text.is_empty() {
                    assistant_content.push(ContentBlock::Text { text });
                }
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
                                native_call_id: Some(trimmed.to_owned()),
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
            }
        }
    }

    // Batch passed B4 validation cleanly: emit ToolCallProposed in canonical order.
    for spec in &tool_calls {
        send_event(event_tx, ProviderEvent::ToolCallProposed(spec.clone())).await?;
    }

    if has_usage {
        send_event(event_tx, ProviderEvent::UsageUpdate(usage)).await?;
    }

    let replay_attachments = build_replay_attachments(
        ctx,
        acc.response_id.as_deref(),
        signed_parts,
        correlations,
        replay_store,
    )?;
    for att in &replay_attachments {
        send_event(
            event_tx,
            ProviderEvent::ReplayAttachmentProduced(att.clone()),
        )
        .await?;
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

    send_event(event_tx, ProviderEvent::Completed(result.clone())).await?;
    Ok(result)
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
                        Some(id.trim().to_owned())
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
                        "functionCall `{raw_name}` ({logical_call_id}) supplied empty explicit id; batch rejected before execution"
                    ),
                });
            }
            if let Err(err) = ProviderCallId::new(trimmed) {
                return Err(GoogleError::MalformedNativeCorrelation {
                    kind: MalformedCorrelationKind::EmptyExplicitCallId,
                    logical_call_ids: vec![*logical_call_id],
                    native_call_id: Some(trimmed.to_owned()),
                    detail: format!(
                        "functionCall `{raw_name}` ({logical_call_id}) supplied invalid explicit id: {err}"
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
                    native_call_id: Some(native_id.clone()),
                    detail: format!(
                        "duplicate explicit Gemini functionCall.id `{native_id}` across {} calls ({:?}); batch rejected before execution",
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

fn is_safety_or_refusal_finish_reason(reason: &str) -> bool {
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

fn determine_finish_reason(
    has_host_tool_calls: bool,
    finish_reason: Option<&str>,
) -> ProviderFinishReason {
    if has_host_tool_calls {
        return ProviderFinishReason::ToolCalls;
    }
    match finish_reason {
        Some("MAX_TOKENS" | "CONTINUATION") => ProviderFinishReason::Length,
        Some(reason) if is_malformed_finish_reason(reason) => ProviderFinishReason::Error,
        Some(reason) if is_safety_or_refusal_finish_reason(reason) => {
            ProviderFinishReason::ContentFilter
        }
        _ => ProviderFinishReason::Stop,
    }
}

fn parse_usage_metadata(val: &Value) -> Option<TokenUsage> {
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

fn extract_error_fields(err_val: Option<&Value>, default_msg: &str) -> (Option<String>, String) {
    let Some(val) = err_val else {
        return (None, default_msg.to_owned());
    };
    let code = val
        .get("status")
        .and_then(Value::as_str)
        .map(crate::scrub::scrub_error_label)
        .or_else(|| {
            val.get("code")
                .and_then(Value::as_i64)
                .map(|n| n.to_string())
        });
    let message = val
        .get("message")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map_or_else(|| default_msg.to_owned(), crate::scrub::scrub_error_message);
    (code, message)
}

async fn ensure_acknowledged(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    if !acc.acknowledged {
        acc.acknowledged = true;
        send_event(
            event_tx,
            ProviderEvent::RequestAcknowledged {
                response_id: acc.response_id.clone(),
                acknowledged_at_unix_ms: ctx.now_unix_ms,
            },
        )
        .await?;
    }
    Ok(())
}

async fn send_event(
    event_tx: &mpsc::Sender<ProviderEvent>,
    event: ProviderEvent,
) -> Result<(), GoogleError> {
    event_tx
        .send(event)
        .await
        .map_err(|_| GoogleError::StreamReceiverClosed)
}
