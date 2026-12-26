//! Parsing of a Gemini SSE stream while it arrives.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{
    EventGate, MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseBodyError, SseDecoder, SseFrame,
    SseUtf8Error,
};
use tokio::sync::mpsc;

use super::{
    GoogleStreamGuardsConfig, GoogleStreamHooks, ParseContext, StreamAccumulator, finalize_turn,
    finish_stream_guards, process_sse_data,
};
use crate::{config::LogicalCallIdAllocator, error::GoogleError, replay::ReplayPayloadStore};

/// Typed stream-finalization error separating pre-`finishReason` premature EOF (retryable
/// before any observable output delta is emitted) from terminal parse/validation failures.
pub(crate) enum StreamFinishError {
    PrematureEof(GoogleError),
    Fatal(GoogleError),
}

impl StreamFinishError {
    pub(crate) fn into_error(self) -> GoogleError {
        match self {
            Self::PrematureEof(error) | Self::Fatal(error) => error,
        }
    }
}

/// Parser for a stream that arrives in chunks of any size.
#[derive(Debug, Default)]
pub(crate) struct GenerateContentStreamParser {
    decoder: SseDecoder,
    acc: StreamAccumulator,
    done: bool,
}

impl GenerateContentStreamParser {
    /// Construct a streaming parser with explicit [`GoogleStreamGuardsConfig`] and
    /// [`GoogleStreamHooks`].
    pub(crate) fn with_guards(config: GoogleStreamGuardsConfig, hooks: GoogleStreamHooks) -> Self {
        Self {
            decoder: SseDecoder::default(),
            acc: StreamAccumulator::with_guards(config, hooks),
            done: false,
        }
    }

    /// Parse the next bytes and emit events through `gate`. Returns `true` after `[DONE]`, and
    /// ignores everything after that.
    pub(crate) async fn push_chunk_with_gate(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        gate: &mut EventGate<'_>,
    ) -> Result<bool, GoogleError> {
        self.decoder.push(chunk);
        while !self.done {
            let Some(frame) = self.decoder.next_frame().map_err(utf8_error)? else {
                break;
            };
            self.process_frame(&frame, ctx, id_alloc, gate).await?;
        }
        Ok(self.done)
    }

    /// Flush any trailing frame, finalize active stream guards, and finalize the turn through
    /// `gate`.
    pub(crate) async fn finish_with_gate(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        gate: &mut EventGate<'_>,
    ) -> Result<ProviderTurnResult, StreamFinishError> {
        if !self.done {
            if let Some(frame) = self
                .decoder
                .finish()
                .map_err(|err| StreamFinishError::Fatal(utf8_error(err)))?
            {
                self.process_frame(&frame, ctx, id_alloc, gate)
                    .await
                    .map_err(StreamFinishError::Fatal)?;
            }
        }
        if !self.acc.seen_any_chunk {
            return Err(StreamFinishError::PrematureEof(
                GoogleError::MalformedResponse(
                    "Google Gemini SSE stream contained zero response chunks".to_owned(),
                ),
            ));
        }
        if !self.done && !self.acc.has_end_marker() {
            return Err(StreamFinishError::PrematureEof(
                GoogleError::MalformedResponse(
                    "Google Gemini SSE stream ended before `finishReason`, so the reply is incomplete"
                        .to_owned(),
                ),
            ));
        }
        finish_stream_guards(&mut self.acc, ctx, gate)
            .await
            .map_err(StreamFinishError::Fatal)?;
        finalize_turn(self.acc, ctx, replay_store, gate)
            .await
            .map_err(StreamFinishError::Fatal)
    }

    async fn process_frame(
        &mut self,
        frame: &SseFrame<'_>,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        gate: &mut EventGate<'_>,
    ) -> Result<(), GoogleError> {
        let length = frame.data.len();
        if length > MAX_SSE_LINE_BYTES {
            return Err(limit_error(SseBodyError::FrameTooLong { length }));
        }
        self.done = process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, gate).await?;
        Ok(())
    }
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
    parse_generate_content_stream_with_guards(
        sse_bytes,
        ctx,
        id_alloc,
        replay_store,
        GoogleStreamGuardsConfig::default(),
        GoogleStreamHooks::default(),
        event_tx,
    )
    .await
}

/// Parse a Gemini `streamGenerateContent?alt=sse` SSE stream with explicit
/// [`GoogleStreamGuardsConfig`] and [`GoogleStreamHooks`].
pub async fn parse_generate_content_stream_with_guards(
    sse_bytes: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    guards: GoogleStreamGuardsConfig,
    hooks: GoogleStreamHooks,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    if sse_bytes.len() > MAX_SSE_BODY_BYTES {
        return Err(limit_error(SseBodyError::BodyTooLong {
            length: sse_bytes.len(),
        }));
    }
    let mut gate = EventGate::passthrough(event_tx);
    let mut parser = GenerateContentStreamParser::with_guards(guards, hooks);
    parser
        .push_chunk_with_gate(sse_bytes, ctx, id_alloc, &mut gate)
        .await?;
    parser
        .finish_with_gate(ctx, id_alloc, replay_store, &mut gate)
        .await
        .map_err(StreamFinishError::into_error)
}

fn limit_error(error: SseBodyError) -> GoogleError {
    GoogleError::MalformedResponse(error.describe("Google Gemini"))
}

fn utf8_error(error: SseUtf8Error) -> GoogleError {
    GoogleError::MalformedResponse(format!("Google Gemini {error}"))
}
