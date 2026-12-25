//! Google Gemini `streamGenerateContent?alt=sse` SSE & JSON parser, verbatim
//! `thoughtSignature` capture, stream markup healing (`StreamMarkupHealer`), thinking-loop
//! detection (`ThinkingLoopDetector`), safety/recitation isolation, usage accounting, and
//! RFC-0001 B4 native function-call correlation validation.

mod finalize;
mod guards;
mod stream;

use oms_contracts::{
    ContentDigest, LogicalCallId, ProviderEvent, ProviderTurnResult, ReplayCompatibilityKey,
    TokenUsage, TurnId,
};
pub use oms_provider_support::{MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, is_sse_response};
use serde_json::{Value, json};
use tokio::sync::mpsc;

pub(crate) use self::stream::GenerateContentStreamParser;
use self::{
    finalize::{
        is_safety_or_refusal_finish_reason, parse_usage_metadata, prepare_turn_finalization,
    },
    guards::{HealedEmitOrder, StreamGuardState},
};
pub use self::{
    guards::{
        GoogleStreamGuardsConfig, GoogleStreamHooks, HarmonyLeakHook, StreamHealEvent,
        StreamHealHook, ThinkingLoopEvent, ThinkingLoopHook,
    },
    stream::{parse_generate_content_stream, parse_generate_content_stream_with_guards},
};
use crate::{
    config::LogicalCallIdAllocator,
    error::{ERROR_FORMAT, GoogleError},
    replay::ReplayPayloadStore,
};

/// Contextual metadata needed to mint durable [`oms_contracts::ReplayAttachment`]s during Gemini
/// response parsing.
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
pub(super) enum ExplicitIdField {
    Omitted,
    Explicit(String),
}

/// Distinguishes native Gemini `thought: true` parts from leaked reasoning routed out of visible
/// text by [`oms_provider_support::stream_heal::StreamMarkupHealer`] so healer-routed text can
/// never coalesce into or steal a verbatim `thoughtSignature` from native thought parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ThoughtOrigin {
    Native,
    Healed,
}

#[derive(Debug, Clone)]
pub(super) enum PartState {
    Thought {
        text: String,
        thought_signature: Option<String>,
        origin: ThoughtOrigin,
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

/// Tracks whether the next emitted text part may coalesce into the preceding `PartState::Text`
/// or must start a distinct part after a part boundary (`part_idx > 0`) or conflicting
/// `thoughtSignature`, even if leading bytes are held back by `StreamMarkupHealer`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum TextCoalesceState {
    #[default]
    AllowCoalesce,
    StartNewPart,
}

impl TextCoalesceState {
    const fn allows_coalesce(self) -> bool {
        matches!(self, Self::AllowCoalesce)
    }

    const fn starts_new_part(self) -> bool {
        matches!(self, Self::StartNewPart)
    }
}

#[derive(Debug, Default)]
pub(super) struct StreamAccumulator {
    pub(super) acknowledged: bool,
    pub(super) emitted_any_delta: bool,
    pub(super) response_id: Option<String>,
    pub(super) finish_reason: Option<String>,
    pub(super) prompt_block_reason: Option<String>,
    pub(super) prompt_block_message: Option<String>,
    pub(super) usage: Option<TokenUsage>,
    pub(super) parts: Vec<PartState>,
    next_call_ordinal: usize,
    pub(super) seen_any_chunk: bool,
    guards: StreamGuardState,
    pending_text_signature: Option<String>,
    active_text_signature: Option<String>,
    text_coalesce_state: TextCoalesceState,
}

impl StreamAccumulator {
    pub(super) fn with_guards(config: GoogleStreamGuardsConfig, hooks: GoogleStreamHooks) -> Self {
        Self {
            guards: StreamGuardState::new(config, hooks),
            ..Self::default()
        }
    }

    /// Whether the last chunk of a reply has arrived.
    pub(super) const fn has_end_marker(&self) -> bool {
        self.finish_reason.is_some() || self.prompt_block_reason.is_some()
    }

    /// Whether this response must be isolated as a prompt block or safety/refusal/malformed
    /// termination in [`prepare_turn_finalization`].
    pub(super) fn is_isolated_response(&self) -> bool {
        self.prompt_block_reason.is_some()
            || self
                .finish_reason
                .as_deref()
                .is_some_and(is_safety_or_refusal_finish_reason)
    }
}

/// Validated turn result with deferred terminal [`ProviderEvent`]s held until the retry loop
/// decides whether to commit this attempt or discard a benign empty completion (`R9`, `R13`).
#[derive(Debug)]
pub(crate) struct PendingTurnFinalization {
    pub(crate) result: ProviderTurnResult,
    pub(crate) emitted_any_delta: bool,
    pub(super) pending_events: Vec<ProviderEvent>,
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
/// object or a JSON array of streamed response chunks) using default stream guards.
pub async fn parse_generate_content_body(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    parse_generate_content_body_with_guards(
        json_bytes,
        ctx,
        id_alloc,
        replay_store,
        GoogleStreamGuardsConfig::default(),
        GoogleStreamHooks::default(),
        event_tx,
    )
    .await
}

/// Parse a non-streaming Gemini JSON response with explicit [`GoogleStreamGuardsConfig`] and
/// [`GoogleStreamHooks`].
pub async fn parse_generate_content_body_with_guards(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    guards: GoogleStreamGuardsConfig,
    hooks: GoogleStreamHooks,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    parse_generate_content_body_pending(
        json_bytes,
        ctx,
        id_alloc,
        replay_store,
        guards,
        hooks,
        event_tx,
    )
    .await?
    .commit(event_tx)
    .await
}

pub(crate) async fn parse_generate_content_body_pending(
    json_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    guards: GoogleStreamGuardsConfig,
    hooks: GoogleStreamHooks,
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

    let chunks: &[Value] = match &payload {
        Value::Object(_) => std::slice::from_ref(&payload),
        Value::Array(chunks) => chunks.as_slice(),
        _ => {
            return Err(GoogleError::MalformedResponse(
                "expected JSON object or array for Gemini response".to_owned(),
            ));
        }
    };

    if chunks.is_empty() {
        return Err(GoogleError::MalformedResponse(
            "Gemini JSON response contained zero chunks".to_owned(),
        ));
    }

    if is_isolated_json_chunks(chunks) {
        let mut acc = StreamAccumulator::with_guards(
            GoogleStreamGuardsConfig::disabled(),
            GoogleStreamHooks::default(),
        );
        for chunk in chunks {
            ingest_chunk_metadata(&mut acc, chunk)?;
        }
        if acc.is_isolated_response() {
            return prepare_turn_finalization(acc, ctx, replay_store);
        }
    }

    let mut acc = StreamAccumulator::with_guards(guards, hooks);
    for chunk in chunks {
        ingest_chunk(&mut acc, chunk, ctx, id_alloc, event_tx).await?;
    }

    finish_stream_guards(&mut acc, ctx, event_tx).await?;
    prepare_turn_finalization(acc, ctx, replay_store)
}

fn is_isolated_json_chunks(chunks: &[Value]) -> bool {
    let mut prompt_blocked = false;
    let mut last_finish_reason: Option<&str> = None;

    for chunk in chunks {
        if chunk
            .get("promptFeedback")
            .and_then(|pf| pf.get("blockReason"))
            .and_then(Value::as_str)
            .is_some_and(|text| !text.trim().is_empty() && text != "BLOCK_REASON_UNSPECIFIED")
        {
            prompt_blocked = true;
        }
        if let Some(reason) = chunk
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|candidate| candidate.get("finishReason"))
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty() && *text != "FINISH_REASON_UNSPECIFIED")
        {
            last_finish_reason = Some(reason);
        }
    }

    prompt_blocked || last_finish_reason.is_some_and(is_safety_or_refusal_finish_reason)
}

fn ingest_chunk_metadata(acc: &mut StreamAccumulator, chunk: &Value) -> Result<(), GoogleError> {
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

    if let Some(reason) = chunk
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|candidate| candidate.get("finishReason"))
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty() && *text != "FINISH_REASON_UNSPECIFIED")
    {
        acc.finish_reason = Some(reason.to_owned());
    }

    Ok(())
}

async fn ingest_chunk(
    acc: &mut StreamAccumulator,
    chunk: &Value,
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    ingest_chunk_metadata(acc, chunk)?;
    if acc.is_isolated_response() {
        return Ok(());
    }

    // Ingest primary candidate (`candidates[0]`).
    if let Some(parts_arr) = chunk
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|candidate| candidate.pointer("/content/parts"))
        .and_then(Value::as_array)
    {
        for (part_idx, part) in parts_arr.iter().enumerate() {
            ingest_part(acc, part, part_idx == 0, ctx, id_alloc, event_tx).await?;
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
        flush_text_healer(acc, ctx, event_tx).await?;

        let logical_call_id = id_alloc.allocate()?;
        let call_ordinal = acc.next_call_ordinal;
        acc.next_call_ordinal = acc.next_call_ordinal.saturating_add(1);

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

        let mut arguments_json = fc
            .get("args")
            .cloned()
            .filter(|value| !value.is_null())
            .unwrap_or_else(|| json!({}));
        acc.guards.sanitize_tool_arguments(&mut arguments_json);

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
        flush_text_healer(acc, ctx, event_tx).await?;

        if !can_coalesce_thought_part(
            acc.parts.last(),
            thought_sig.as_deref(),
            ThoughtOrigin::Native,
            allow_coalesce,
        ) {
            acc.guards.reset_thinking_harmony_scanner();
        }

        let piece = part.get("text").and_then(Value::as_str).unwrap_or("");
        acc.guards.observe_reasoning(piece)?;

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

        append_thought_part(
            acc,
            piece,
            thought_sig,
            ThoughtOrigin::Native,
            allow_coalesce,
        );
        return Ok(());
    }

    // 3. Ordinary visible `text` part (may carry leaked markup healed by `StreamMarkupHealer`
    //    and/or a verbatim `thoughtSignature`).
    if let Some(piece) = part.get("text").and_then(Value::as_str) {
        let last_text_sig = if acc.text_coalesce_state.starts_new_part() {
            None
        } else {
            match acc.parts.last() {
                Some(PartState::Text {
                    thought_signature: Some(existing),
                    ..
                }) => Some(existing.as_str()),
                _ => None,
            }
        };
        let sig_conflicts = thought_sig.as_deref().is_some_and(|incoming| {
            acc.pending_text_signature
                .as_deref()
                .is_some_and(|existing| existing != incoming)
                || last_text_sig.is_some_and(|existing| existing != incoming)
                || acc
                    .active_text_signature
                    .as_deref()
                    .is_some_and(|existing| existing != incoming)
        });
        let starts_after_signed_text =
            last_text_sig.is_some() && thought_sig.is_none() && !piece.is_empty();
        if !allow_coalesce || sig_conflicts {
            flush_text_healer(acc, ctx, event_tx).await?;
            acc.text_coalesce_state = TextCoalesceState::StartNewPart;
        } else if starts_after_signed_text {
            // Preserve signature isolation (prevent unsigned continuation text from coalescing
            // onto or inheriting the signature of the preceding signed `PartState::Text`)
            // without flushing or resetting active `StreamMarkupHealer` state mid-stream.
            acc.text_coalesce_state = TextCoalesceState::StartNewPart;
            if !acc.guards.has_pending_healer_state() {
                acc.active_text_signature = None;
            }
        }

        if let Some(ref incoming_sig) = thought_sig {
            acc.active_text_signature = Some(incoming_sig.clone());
        }

        let effective_allow_coalesce = allow_coalesce && acc.text_coalesce_state.allows_coalesce();

        if piece.is_empty() {
            if let Some(sig) = thought_sig {
                if acc.guards.has_pending_healer_state() {
                    acc.pending_text_signature = Some(sig);
                } else {
                    append_text_part(acc, "", Some(sig), effective_allow_coalesce);
                }
            }
            return Ok(());
        }

        let had_pending_healer_state = acc.guards.has_pending_healer_state();
        let guarded = acc.guards.push_text(piece)?;
        let mut effective_sig = acc.pending_text_signature.take();
        if let Some(incoming_sig) = thought_sig {
            effective_sig = Some(incoming_sig);
        }

        if effective_sig.is_none()
            && (guarded.exited_thinking
                || (had_pending_healer_state && !acc.guards.has_pending_healer_state()))
        {
            acc.active_text_signature = None;
        }

        let has_text = !guarded.chunk.text_delta.is_empty();
        let has_thinking = !guarded.chunk.thinking_delta.is_empty();

        match guarded.order {
            HealedEmitOrder::TextThenThinking => {
                if has_text {
                    emit_text_delta(
                        acc,
                        guarded.chunk.text_delta,
                        effective_sig.take(),
                        effective_allow_coalesce,
                        ctx,
                        event_tx,
                    )
                    .await?;
                }
                if has_thinking {
                    emit_healed_thinking_delta(acc, guarded.chunk.thinking_delta, ctx, event_tx)
                        .await?;
                }
            }
            HealedEmitOrder::ThinkingThenText => {
                if has_thinking {
                    emit_healed_thinking_delta(acc, guarded.chunk.thinking_delta, ctx, event_tx)
                        .await?;
                }
                if has_text {
                    let coalesce_text = effective_allow_coalesce && !has_thinking;
                    emit_text_delta(
                        acc,
                        guarded.chunk.text_delta,
                        effective_sig.take(),
                        coalesce_text,
                        ctx,
                        event_tx,
                    )
                    .await?;
                }
            }
        }

        if let Some(remaining_sig) = effective_sig {
            if acc.guards.has_pending_healer_state() {
                acc.pending_text_signature = Some(remaining_sig);
            } else {
                append_text_part(acc, "", Some(remaining_sig), effective_allow_coalesce);
            }
        }
    }

    Ok(())
}

pub(super) async fn finish_stream_guards(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    if acc.is_isolated_response() {
        return Ok(());
    }
    flush_text_healer(acc, ctx, event_tx).await?;
    acc.guards.finish_loop_detector()?;
    Ok(())
}

async fn flush_text_healer(
    acc: &mut StreamAccumulator,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    let tail = acc.guards.flush_text()?;
    let mut pending_sig = acc.pending_text_signature.take();
    let flush_allow_coalesce = std::mem::take(&mut acc.text_coalesce_state).allows_coalesce();
    let active_sig = acc.active_text_signature.take();

    let emitted_thinking = !tail.thinking_delta.is_empty();
    if emitted_thinking {
        emit_healed_thinking_delta(acc, tail.thinking_delta, ctx, event_tx).await?;
    }
    if !tail.text_delta.is_empty() {
        let coalesce_sig = if pending_sig.is_some() {
            pending_sig.take()
        } else if !emitted_thinking && flush_allow_coalesce {
            match acc.parts.last() {
                Some(PartState::Text {
                    thought_signature: Some(existing),
                    ..
                }) if active_sig.as_deref() == Some(existing.as_str()) => active_sig,
                _ => None,
            }
        } else {
            None
        };
        emit_text_delta(
            acc,
            tail.text_delta,
            coalesce_sig,
            flush_allow_coalesce && !emitted_thinking,
            ctx,
            event_tx,
        )
        .await?;
    }
    if let Some(remaining_sig) = pending_sig {
        append_text_part(
            acc,
            "",
            Some(remaining_sig),
            flush_allow_coalesce && !emitted_thinking,
        );
    }
    Ok(())
}

async fn emit_healed_thinking_delta(
    acc: &mut StreamAccumulator,
    delta: String,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    if delta.is_empty() {
        return Ok(());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;
    send_event(
        event_tx,
        ProviderEvent::ReasoningDelta {
            delta: delta.clone(),
        },
    )
    .await?;
    acc.emitted_any_delta = true;
    append_thought_part(acc, &delta, None, ThoughtOrigin::Healed, true);
    Ok(())
}

async fn emit_text_delta(
    acc: &mut StreamAccumulator,
    delta: String,
    thought_sig: Option<String>,
    allow_coalesce: bool,
    ctx: &ParseContext,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<(), GoogleError> {
    if delta.is_empty() {
        return Ok(());
    }
    ensure_acknowledged(acc, ctx, event_tx).await?;
    send_event(
        event_tx,
        ProviderEvent::TextDelta {
            delta: delta.clone(),
        },
    )
    .await?;
    acc.emitted_any_delta = true;
    append_text_part(acc, &delta, thought_sig, allow_coalesce);
    Ok(())
}

fn can_coalesce_thought_part(
    last_part: Option<&PartState>,
    thought_sig: Option<&str>,
    origin: ThoughtOrigin,
    allow_coalesce: bool,
) -> bool {
    allow_coalesce
        && matches!(
            last_part,
            Some(PartState::Thought {
                thought_signature: existing_sig,
                origin: existing_origin,
                ..
            }) if *existing_origin == origin
                && (existing_sig.is_none() || existing_sig.as_deref() == thought_sig)
        )
}

fn append_thought_part(
    acc: &mut StreamAccumulator,
    piece: &str,
    thought_sig: Option<String>,
    origin: ThoughtOrigin,
    allow_coalesce: bool,
) {
    // Coalesce consecutive streaming thought deltas of the same origin into the open Thought part
    // while retaining any non-empty verbatim `thoughtSignature` (never merging distinct parts
    // within the same chunk, mixing native and healer-routed reasoning, or appending unsigned
    // chunks into an already-signed block).
    let can_coalesce = can_coalesce_thought_part(
        acc.parts.last(),
        thought_sig.as_deref(),
        origin,
        allow_coalesce,
    );

    if can_coalesce {
        if let Some(PartState::Thought {
            text,
            thought_signature,
            ..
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
            origin,
        });
    }
}

fn append_text_part(
    acc: &mut StreamAccumulator,
    piece: &str,
    thought_sig: Option<String>,
    allow_coalesce: bool,
) {
    let can_coalesce = allow_coalesce
        && matches!(
            acc.parts.last(),
            Some(PartState::Text {
                thought_signature: existing_sig,
                ..
            }) if existing_sig.is_none() || existing_sig == &thought_sig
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
            } else if thought_signature.is_none() {
                acc.active_text_signature = None;
            }
        }
        acc.text_coalesce_state = TextCoalesceState::AllowCoalesce;
    } else if !piece.is_empty() || thought_sig.is_some() {
        let is_unsigned = thought_sig.is_none();
        acc.parts.push(PartState::Text {
            text: piece.to_owned(),
            thought_signature: thought_sig,
        });
        if is_unsigned {
            acc.active_text_signature = None;
        }
        acc.text_coalesce_state = TextCoalesceState::AllowCoalesce;
    }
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
