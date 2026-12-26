//! Immutable verbatim replay payload storage and typed envelopes for Gemini
//! `thoughtSignature` blocks and positional/explicit function call correlation
//! metadata (RFC-0001 §4.4 Slot 1, R9, B4).

use oms_contracts::{ExecutionOwner, LogicalCallId, ProviderCallId, TurnId};
pub use oms_provider_support::{
    InMemoryReplayPayloadStore, ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};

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

/// One verbatim wire segment of a streamed `Thought` or `Text` block.
///
/// New payloads store only the segment byte length and signature; the full text lives once in
/// [`GoogleSignedPartRecord::text`]. Deserialization also accepts the original `{ text, ... }`
/// representation so durable payloads produced by earlier provider versions remain replayable.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GoogleSignedSegment {
    /// UTF-8 byte length of this wire segment (zero for a signed empty carrier).
    pub byte_len: usize,
    /// Exact immutable `thoughtSignature` bytes that arrived on this segment, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought_signature: Option<String>,
}

impl<'de> Deserialize<'de> for GoogleSignedSegment {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct WireSegment {
            #[serde(default)]
            byte_len: Option<usize>,
            #[serde(default)]
            text: Option<String>,
            #[serde(default)]
            thought_signature: Option<String>,
        }

        let wire = WireSegment::deserialize(deserializer)?;
        let legacy_len = wire.text.as_ref().map(String::len);
        let byte_len = match (wire.byte_len, legacy_len) {
            (Some(byte_len), Some(legacy_len)) if byte_len != legacy_len => {
                return Err(D::Error::custom(
                    "signed segment byte_len does not match legacy text length",
                ));
            }
            (Some(byte_len), _) | (None, Some(byte_len)) => byte_len,
            (None, None) => {
                return Err(D::Error::missing_field("byte_len"));
            }
        };
        Ok(Self {
            byte_len,
            thought_signature: wire.thought_signature,
        })
    }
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
    /// For segmented text, this is the first signature in the block.
    pub thought_signature: String,
    /// Exact text associated with a `Thought` or `Text` part (may be empty `""`), stored once.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// Per-wire-segment UTF-8 byte lengths and signatures. Empty when the whole part carries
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{GoogleSignedPartKind, GoogleSignedPartRecord, GoogleSignedSegment};

    #[test]
    fn signed_segments_store_lengths_and_decode_legacy_text() {
        let segment = GoogleSignedSegment {
            byte_len: "é".len(),
            thought_signature: Some("sig".to_owned()),
        };
        assert_eq!(
            serde_json::to_value(&segment).unwrap(),
            json!({ "byte_len": 2, "thought_signature": "sig" })
        );
        let legacy: GoogleSignedSegment = serde_json::from_value(json!({
            "text": "é",
            "thought_signature": "sig"
        }))
        .unwrap();
        assert_eq!(legacy, segment);

        let legacy_record: GoogleSignedPartRecord = serde_json::from_value(json!({
            "part_index": 0,
            "kind": "text",
            "thought_signature": "sig",
            "text": "éx",
            "segments": [
                { "text": "é", "thought_signature": "sig" },
                { "text": "x" }
            ]
        }))
        .unwrap();
        assert_eq!(legacy_record.kind, GoogleSignedPartKind::Text);
        assert_eq!(legacy_record.text.as_deref(), Some("éx"));
        assert_eq!(
            legacy_record
                .segments
                .iter()
                .map(|segment| segment.byte_len)
                .collect::<Vec<_>>(),
            vec![2, 1]
        );
        let encoded = serde_json::to_value(legacy_record).unwrap();
        assert_eq!(encoded["text"], json!("éx"));
        assert!(encoded["segments"][0].get("text").is_none());
        assert_eq!(encoded["segments"][0]["byte_len"], json!(2));
    }
}
