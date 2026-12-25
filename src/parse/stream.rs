//! Parsing of a Gemini SSE stream while it arrives.

use oms_contracts::{ProviderEvent, ProviderTurnResult};
use oms_provider_support::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, SseBodyError, SseDecoder, SseFrame, SseUtf8Error,
};
use tokio::sync::mpsc;

use super::{
    GoogleStreamGuardsConfig, GoogleStreamHooks, ParseContext, PendingTurnFinalization,
    StreamAccumulator, finish_stream_guards, prepare_turn_finalization, process_sse_data,
};
use crate::{config::LogicalCallIdAllocator, error::GoogleError, replay::ReplayPayloadStore};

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

    /// Parse the next bytes and send the events of each complete frame. Returns `true` after
    /// `[DONE]`, and ignores everything after that.
    pub(crate) async fn push_chunk(
        &mut self,
        chunk: &[u8],
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<bool, GoogleError> {
        self.decoder.push(chunk);
        while !self.done {
            let Some(frame) = self.decoder.next_frame().map_err(utf8_error)? else {
                break;
            };
            self.process_frame(&frame, ctx, id_alloc, event_tx).await?;
        }
        Ok(self.done)
    }

    /// Whether any observable assistant output delta has already been emitted downstream.
    pub(crate) const fn emitted_any_delta(&self) -> bool {
        self.acc.emitted_any_delta
    }

    /// Parse a last frame without an end, flush active stream guards, and return deferred terminal
    /// events before commit.
    pub(crate) async fn finish_pending(
        mut self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<PendingTurnFinalization, GoogleError> {
        if !self.done {
            if let Some(frame) = self.decoder.finish().map_err(utf8_error)? {
                self.process_frame(&frame, ctx, id_alloc, event_tx).await?;
            }
        }
        if !self.acc.seen_any_chunk {
            return Err(GoogleError::MalformedResponse(
                "Google Gemini SSE stream contained zero response chunks".to_owned(),
            ));
        }
        if !self.done && !self.acc.has_end_marker() {
            return Err(GoogleError::MalformedResponse(
                "Google Gemini SSE stream ended before `finishReason`, so the reply is incomplete"
                    .to_owned(),
            ));
        }
        finish_stream_guards(&mut self.acc, ctx, event_tx).await?;
        prepare_turn_finalization(self.acc, ctx, replay_store)
    }

    /// Parse a last frame without an end, and finish the turn.
    pub(crate) async fn finish(
        self,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        replay_store: Option<&dyn ReplayPayloadStore>,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        self.finish_pending(ctx, id_alloc, replay_store, event_tx)
            .await?
            .commit(event_tx)
            .await
    }

    async fn process_frame(
        &mut self,
        frame: &SseFrame<'_>,
        ctx: &ParseContext,
        id_alloc: &LogicalCallIdAllocator,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> Result<(), GoogleError> {
        let length = frame.data.len();
        if length > MAX_SSE_LINE_BYTES {
            return Err(limit_error(SseBodyError::FrameTooLong { length }));
        }
        self.done = process_sse_data(&frame.data, &mut self.acc, ctx, id_alloc, event_tx).await?;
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
/// [`GoogleStreamGuardsConfig`] and [`GoogleStreamHooks`] (`P1-04`).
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
    let mut parser = GenerateContentStreamParser::with_guards(guards, hooks);
    parser
        .push_chunk(sse_bytes, ctx, id_alloc, event_tx)
        .await?;
    parser.finish(ctx, id_alloc, replay_store, event_tx).await
}

fn limit_error(error: SseBodyError) -> GoogleError {
    GoogleError::MalformedResponse(error.describe("Google Gemini"))
}

fn utf8_error(error: SseUtf8Error) -> GoogleError {
    GoogleError::MalformedResponse(format!("Google Gemini {error}"))
}
