//! Streamed part accumulation state and verbatim signed-segment helpers for Google Gemini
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
pub(super) struct TextPiece {
    pub(super) text: String,
    pub(super) thought_signature: Option<String>,
}

#[derive(Debug, Clone)]
pub(super) enum PartState {
    Thought {
        pieces: Vec<TextPiece>,
        origin: ThoughtOrigin,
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

pub(super) fn push_text_piece(
    pieces: &mut Vec<TextPiece>,
    piece: &str,
    thought_sig: Option<String>,
) {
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

pub(super) fn join_pieces(pieces: &[TextPiece]) -> String {
    let total_len: usize = pieces.iter().map(|piece| piece.text.len()).sum();
    let mut joined = String::with_capacity(total_len);
    for piece in pieces {
        joined.push_str(&piece.text);
    }
    joined
}

pub(super) fn pieces_to_segments(pieces: &[TextPiece]) -> Vec<GoogleSignedSegment> {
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
