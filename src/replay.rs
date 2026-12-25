//! Immutable verbatim replay payload storage and typed envelopes for Gemini
//! `thoughtSignature` blocks and positional/explicit function call correlation
//! metadata (RFC-0001 §4.4 Slot 1, R9, B4).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Serialize};

/// Kind of Gemini model output part carrying a verbatim `thoughtSignature`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoogleSignedPartKind {
    /// Thought summary part (`{"thought": true, "text": "...", "thoughtSignature": "..."}`).
    Thought,
    /// Visible model text part carrying a `thoughtSignature`.
    Text,
    /// Model `functionCall` part carrying a `thoughtSignature`.
    FunctionCall,
}

/// One verbatim wire piece of a streamed `Thought` or `Text` block, with the signature it
/// arrived with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleSignedSegment {
    /// Exact text of this wire part (may be empty `""`, e.g. a trailing signed carrier chunk).
    pub text: String,
    /// Exact immutable `thoughtSignature` bytes that arrived on this piece, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

/// Single verbatim `thoughtSignature` record captured from a Gemini model turn.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleSignedPartRecord {
    /// Position among the logical items of the model turn that are sent back: signed items, and
    /// text and calls without a signature.
    pub part_index: usize,
    /// Part kind (`thought`, `text`, or `function_call`).
    pub kind: GoogleSignedPartKind,
    /// Exact immutable `thoughtSignature` bytes (never reformatted, trimmed, or moved).
    /// When `segments` is non-empty, each segment carries its own optional signature and this
    /// field holds the first signature in the block.
    pub thought_signature: String,
    /// Exact text associated with a `Thought` or `Text` part (may be empty `""`).
    /// When `segments` is non-empty, this equals the concatenation of all segment texts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Per-piece split of a streamed `Thought` or `Text` block when signed and unsigned pieces
    /// (or multiple signed pieces) arrived across chunks. Empty when the whole part carries
    /// `thought_signature` as a single wire part.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub segments: Vec<GoogleSignedSegment>,
    /// Tool name when `kind == FunctionCall`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Native explicit `functionCall.id`, if Gemini provided one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<String>,
    /// [`LogicalCallId`] that the provider gave the call when `kind == FunctionCall`. The runtime
    /// numbers the calls of a session anew, so it does not identify the call in the history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logical_call_id: Option<LogicalCallId>,
}

/// Durable payload for `ReplayMode::SignedBlock` attachments produced by `oms/provider-google`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleSignedBlocksPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub parts: Vec<GoogleSignedPartRecord>,
}

/// Correlation record persisted inside a durable `ReplayMode::CorrelationMetadata` attachment.
///
/// Captures BOTH explicit `functionCall.id` (when emitted by Gemini) AND sequential
/// `(call_ordinal, tool_name)` position for Gemini API versions that correlate
/// `functionResponse` parts to `functionCall` parts by order and name without fabricating IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleCallCorrelation {
    pub logical_call_id: LogicalCallId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider_call_id: Option<ProviderCallId>,
    pub tool_name: String,
    pub call_ordinal: usize,
    pub execution_owner: ExecutionOwner,
}

/// Durable payload for `ReplayMode::CorrelationMetadata` attachments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleCorrelationPayload {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    pub turn_id: TurnId,
    #[serde(default)]
    pub covered_entries: Vec<u64>,
    pub correlations: Vec<GoogleCallCorrelation>,
}
