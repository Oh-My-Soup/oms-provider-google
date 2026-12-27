//! Streamed part accumulation state and compact signed-segment helpers for Google Gemini
//! response parsing.

use oms_contracts::LogicalCallId;
use serde_json::Value;

use crate::replay::GoogleSignedSegment;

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
        segments: Vec<GoogleSignedSegment>,
        origin: ThoughtOrigin,
    },
    Text {
        text: String,
        segments: Vec<GoogleSignedSegment>,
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

pub(super) fn push_text_segment(
    text: &mut String,
    segments: &mut Vec<GoogleSignedSegment>,
    piece: &str,
    thought_signature: Option<String>,
) {
    if piece.is_empty() && thought_signature.is_none() {
        return;
    }
    text.push_str(piece);
    if thought_signature.is_none() {
        if let Some(last) = segments
            .last_mut()
            .filter(|last| last.thought_signature.is_none())
        {
            last.byte_len = last.byte_len.saturating_add(piece.len());
            return;
        }
    }
    segments.push(GoogleSignedSegment {
        byte_len: piece.len(),
        thought_signature,
    });
}
