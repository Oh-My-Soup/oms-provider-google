//! Google Gemini `streamGenerateContent?alt=sse` SSE & JSON parser, verbatim
//! `thoughtSignature` capture, safety/recitation isolation, usage accounting, and
//! RFC-0001 B4 native function-call correlation validation.

use std::collections::HashMap;

use oms_contracts::{
    ContentBlock, ContentDigest, ExecutionOwner, LogicalCallId, ModuleId,
    PROVIDER_ATTACHMENT_VERSION, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderTurnResult, ReplayAttachment, ReplayCompatibilityKey, ReplayMode, TokenUsage,
    ToolCallSpec, TurnId,
};
use oms_provider_support::scrub_error_label;
pub use oms_provider_support::{MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, is_sse_response};
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::{
    config::{LogicalCallIdAllocator, PROVIDER_MODULE_ID},
    error::{ERROR_FORMAT, GoogleError, MalformedCorrelationKind},
    replay::{
        GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
        GoogleSignedPartKind, GoogleSignedPartRecord, GoogleSignedSegment, ReplayPayloadStore,
        store_verified_payload,
    },
};

mod finish;
mod stream;

pub(crate) use stream::GenerateContentStreamParser;
pub use stream::parse_generate_content_stream;

use self::finish::{
    aborted_finish_reason, determine_finish_reason, is_malformed_finish_reason,
    is_safety_or_refusal_finish_reason, parse_usage_metadata,
};

/// Contextual metadata needed to mint durable [`ReplayAttachment`]s during Gemini response parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseContext {
    pub turn_id: TurnId,
    pub covered_entries: Vec<u64>,
    pub base_projection_digest: ContentDigest,
    pub compatibility_key: ReplayCompatibilityKey,
    pub now_unix_ms: u64,
}

/// Tracks whether a Gemini `functionCall` omitted `"id"` (positional API version) or
/// explicitly supplied `"id"` (including empty/whitespace which B4 rejects!).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExplicitIdField {
    Omitted,
    Explicit(String),
}

#[derive(Debug, Clone)]
struct TextPiece {
    text: String,
    thought_signature: Option<String>,
}

#[derive(Debug, Clone)]
enum PartState {
    Thought {
        pieces: Vec<TextPiece>,
    },
    Text {
        pieces: Vec<TextPiece>,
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

fn push_text_piece(pieces: &mut Vec<TextPiece>, piece: &str, thought_sig: Option<String>) {
    if piece.is_empty() && thought_sig.is_none() {
        return;
    }
    if thought_sig.is_none() {
        if let Some(last) = pieces
            .last_mut()
            .filter(|last| last.thought_signature.is_none())
        {
            last.text.push_str(piece);
            return;
        }
    }
    pieces.push(TextPiece {
        text: piece.to_owned(),
        thought_signature: thought_sig,
    });
}

fn join_pieces(pieces: &[TextPiece]) -> String {
    let total_len: usize = pieces.iter().map(|piece| piece.text.len()).sum();
    let mut joined = String::with_capacity(total_len);
    for piece in pieces {
        joined.push_str(&piece.text);
    }
    joined
}

fn pieces_to_segments(pieces: &[TextPiece]) -> Vec<GoogleSignedSegment> {
    if pieces.len() <= 1 {
        Vec::new()
    } else {
        pieces
            .iter()
            .map(|piece| GoogleSignedSegment {
                text: piece.text.clone(),
                thought_signature: piece.thought_signature.clone(),
            })
            .collect()
    }
}

#[derive(Debug, Default)]
struct StreamAccumulator {
    acknowledged: bool,
    emitted_any_delta: bool,
    response_id: Option<String>,
    finish_reason: Option<String>,
    prompt_block_reason: Option<String>,
    prompt_block_message: Option<String>,
    usage: Option<TokenUsage>,
    parts: Vec<PartState>,
    next_call_ordinal: usize,
    seen_any_chunk: bool,
}

impl StreamAccumulator {
    /// Whether the last chunk of a reply has arrived.
    const fn has_end_marker(&self) -> bool {
        self.finish_reason.is_some() || self.prompt_block_reason.is_some()
    }
}

/// Validated turn result with deferred terminal [`ProviderEvent`]s held until the retry loop
/// decides whether to commit this attempt or discard a benign empty completion (`R9`, `R13`).
#[derive(Debug)]
pub(crate) struct PendingTurnFinalization {
    pub(crate) result: ProviderTurnResult,
    pub(crate) emitted_any_delta: bool,
    pending_events: Vec<ProviderEvent>,
}

impl PendingTurnFinalization {
    /// Emit all deferred terminal events (`RequestAcknowledged` if not already emitted,
    /// `RefusalDiagnostic` / `ToolCallProposed`, `UsageUpdate`, `ReplayAttachmentProduced`, and
    /// `Completed`) and return the finalized [`ProviderTurnResult`].
    pub(crate) async fn commit(
        self,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        for event in self.pending_events {
            send_event(event_tx, event).await?;
        }
        Ok(self.result)
    }
}

async fn process_sse_data(
    data: &str,
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<bool, GoogleError> {
    let trimmed = data.trim();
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
    parse_generate_content_body_pending(json_bytes, ctx, id_alloc, replay_store, event_tx)
        .await?
        .commit(event_tx)
        .await
}

pub(crate) async fn parse_generate_content_body_pending(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<PendingTurnFinalization, GoogleError> {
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

    prepare_turn_finalization(acc, ctx, replay_store)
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
        let (code, message) = ERROR_FORMAT.read_error(Some(err_obj), "Google Gemini API error");
        return Err(GoogleError::ProviderResponseFailed { code, message });
    }

    if let Some(resp_id) = chunk
        .get("responseId")
        .and_then(Value::as_str)
        .filter(|id| !id.trim().is_empty())
    {
        acc.response_id = Some(resp_id.to_owned());
    }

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
                ingest_part(acc, part, part_idx == 0, ctx, id_alloc, event_tx).await?;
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
    ctx: &ParseContext,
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
                ensure_acknowledged(acc, ctx, event_tx).await?;
                send_event(
                    event_tx,
                    ProviderEvent::ToolCallArgumentsDelta {
                        logical_call_id,
                        delta_json: args_str,
                    },
                )
                .await?;
                acc.emitted_any_delta = true;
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
            ensure_acknowledged(acc, ctx, event_tx).await?;
            send_event(
                event_tx,
                ProviderEvent::ReasoningDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
            acc.emitted_any_delta = true;
        }

        // Keep consecutive streamed thought chunks inside one logical Reasoning block while
        // preserving exact per-piece signature boundaries for replay (only coalescing adjacent
        // unsigned chunks so signed and unsigned pieces are never merged together).
        if allow_coalesce {
            if let Some(PartState::Thought { pieces }) = acc.parts.last_mut() {
                push_text_piece(pieces, piece, thought_sig);
                return Ok(());
            }
        }
        if !piece.is_empty() || thought_sig.is_some() {
            acc.parts.push(PartState::Thought {
                pieces: vec![TextPiece {
                    text: piece.to_owned(),
                    thought_signature: thought_sig,
                }],
            });
        }
        return Ok(());
    }

    // 3. Ordinary visible `text` part (may also carry a verbatim `thoughtSignature`).
    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        if !piece.is_empty() {
            ensure_acknowledged(acc, ctx, event_tx).await?;
            send_event(
                event_tx,
                ProviderEvent::TextDelta {
                    delta: piece.to_owned(),
                },
            )
            .await?;
            acc.emitted_any_delta = true;
        }

        if allow_coalesce {
            if let Some(PartState::Text { pieces }) = acc.parts.last_mut() {
                push_text_piece(pieces, piece, thought_sig);
                return Ok(());
            }
        }
        if !piece.is_empty() || thought_sig.is_some() {
            acc.parts.push(PartState::Text {
                pieces: vec![TextPiece {
                    text: piece.to_owned(),
                    thought_signature: thought_sig,
                }],
            });
        }
    }

    Ok(())
}

fn prepare_turn_finalization(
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
                PartState::Thought { pieces } => {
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
            PartState::Thought { pieces } => {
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
        part_index += usize::from(is_sent_back);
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
