//! Error definitions for `oms-provider-google` (RFC-0001 §4.4 Slot 1, B4, R19).

use std::fmt;

use oms_contracts::{ContractError, LogicalCallId};
use oms_sdk::SdkError;
use thiserror::Error;

/// Classification of an RFC-0001 B4 malformed native correlation failure for Gemini `functionCall` parts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MalformedCorrelationKind {
    /// A `functionCall` omitted or sent an empty/whitespace `name`.
    MissingOrEmptyFunctionName,
    /// A `functionCall` included an explicit `id` field that was empty, whitespace, or invalid.
    EmptyExplicitCallId,
    /// Two or more `functionCall` parts in the same batch shared the same explicit `id`.
    DuplicateExplicitCallId,
}

impl fmt::Display for MalformedCorrelationKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingOrEmptyFunctionName => f.write_str("missing_or_empty_function_name"),
            Self::EmptyExplicitCallId => f.write_str("empty_explicit_call_id"),
            Self::DuplicateExplicitCallId => f.write_str("duplicate_explicit_call_id"),
        }
    }
}

/// Typed errors produced by [`crate::GoogleGeminiProvider`], request encoding,
/// verbatim `thoughtSignature` replay verification, and SSE/JSON response parsing.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum GoogleError {
    /// RFC-0001 B4: Provider batch contained malformed/empty function names or empty/colliding
    /// explicit `functionCall.id`s.
    ///
    /// Distinct internal [`LogicalCallId`]s are assigned for diagnostics, and the malformed
    /// batch is rejected BEFORE execution without fabricating synthetic native IDs.
    #[error("MalformedNativeCorrelation ({kind}): {detail}")]
    MalformedNativeCorrelation {
        kind: MalformedCorrelationKind,
        logical_call_ids: Vec<LogicalCallId>,
        native_call_id: Option<String>,
        detail: String,
    },

    /// Checked non-wrapping identifier counter overflowed `u64::MAX`.
    #[error("checked identifier overflow: {0}")]
    IdOverflow(String),

    /// Invalid provider configuration or forbidden redirect policy.
    #[error("invalid Google Gemini provider config: {0}")]
    InvalidConfig(String),

    /// HTTP credential broker returned a non-2xx status code.
    #[error("Google Gemini HTTP error {status} (code={provider_code:?}): {body_excerpt}")]
    HttpStatus {
        status: u16,
        provider_code: Option<String>,
        body_excerpt: String,
    },

    /// Provider emitted an explicit in-band JSON `error` payload.
    #[error("Google Gemini provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed Google Gemini payload: {0}")]
    MalformedResponse(String),

    /// Verbatim `thoughtSignature` or correlation replay payload failed digest verification.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrityError(String),

    /// JSON encoding or decoding failure.
    #[error("JSON codec error: {0}")]
    Json(String),

    /// Downstream `mpsc::Sender<ProviderEvent>` receiver was dropped mid-stream.
    #[error("provider event stream receiver dropped")]
    StreamReceiverClosed,

    /// Underlying `oms-contracts` validation failure.
    #[error("contract error: {0}")]
    Contract(#[from] ContractError),

    /// Underlying `oms-sdk` / `HttpCredentialBroker` transport or capability failure.
    #[error("broker error: {0}")]
    Broker(#[from] SdkError),
}

impl GoogleError {
    /// Returns `true` if this error is an RFC-0001 B4 malformed native correlation rejection.
    pub const fn is_malformed_native_correlation(&self) -> bool {
        matches!(self, Self::MalformedNativeCorrelation { .. })
    }
}

impl From<GoogleError> for SdkError {
    fn from(err: GoogleError) -> Self {
        match err {
            GoogleError::Broker(sdk_err) => sdk_err,
            GoogleError::Contract(contract_err) => Self::Contract(contract_err),
            GoogleError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            GoogleError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

const REDACTED_CREDENTIAL: &str = "[REDACTED]";
const MAX_ERROR_SCAN_BYTES: usize = 8 * 1024;

fn is_secret_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'-' | b'_' | b'.' | b'+' | b'/' | b'=' | b'~' | b'*' | b':'
        )
}

fn scan_secret_token_end(bytes: &[u8], start: usize) -> usize {
    let mut end = start;
    while bytes
        .get(end)
        .is_some_and(|&byte| is_secret_token_byte(byte))
    {
        end += 1;
    }
    while end > start && matches!(bytes.get(end - 1), Some(b'.' | b',' | b';' | b':')) {
        end -= 1;
    }
    end
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack
        .get(..needle.len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(needle))
}

fn match_named_secret_param(bytes: &[u8], start: usize) -> Option<(usize, usize)> {
    const COLON_OR_EQ_KEYS: &[&[u8]] = &[
        b"x-goog-api-key",
        b"x-api-key",
        b"api_key",
        b"api-key",
        b"apikey",
    ];
    let rest = bytes.get(start..)?;

    let (key_len, allow_colon) = if let Some(key) = COLON_OR_EQ_KEYS
        .iter()
        .find(|key| starts_with_ignore_ascii_case(rest, key))
    {
        (key.len(), true)
    } else if starts_with_ignore_ascii_case(rest, b"key") {
        (3, false)
    } else {
        return None;
    };

    let mut pos = start + key_len;
    if matches!(bytes.get(pos), Some(b'"' | b'\'')) {
        pos += 1;
    }
    while matches!(bytes.get(pos), Some(b' ' | b'\t')) {
        pos += 1;
    }
    let sep = *bytes.get(pos)?;
    if sep == b'=' || (allow_colon && sep == b':') {
        pos += 1;
    } else {
        return None;
    }
    while matches!(bytes.get(pos), Some(b' ' | b'\t')) {
        pos += 1;
    }
    if matches!(bytes.get(pos), Some(b'"' | b'\'')) {
        pos += 1;
    }
    if bytes
        .get(pos..)
        .is_some_and(|tail| starts_with_ignore_ascii_case(tail, b"bearer"))
    {
        let mut ws = pos + 6;
        while matches!(bytes.get(ws), Some(b' ' | b'\t')) {
            ws += 1;
        }
        if ws > pos + 6 {
            let val_end = scan_secret_token_end(bytes, ws);
            if val_end > ws {
                return Some((ws, val_end));
            }
        }
    }
    let val_end = scan_secret_token_end(bytes, pos);
    if val_end > pos {
        Some((pos, val_end))
    } else {
        None
    }
}

/// Scrub sensitive credential patterns (`AIza...`, `Bearer ...`, `key=...`,
/// `x-goog-api-key: ...`, `x-api-key: ...`, `api_key=...`, `sk-...`) from
/// upstream HTTP or in-band error messages before returning typed errors.
#[expect(
    clippy::string_slice,
    clippy::expect_used,
    reason = "`i` only advances by whole chars or past ASCII matches, and slice ends follow ASCII bytes, so all offsets are char boundaries and `input[i..]` is non-empty inside the loop"
)]
pub(crate) fn scrub_credentials(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while let Some(tail) = bytes.get(i..).filter(|tail| !tail.is_empty()) {
        let prev = i.checked_sub(1).and_then(|index| bytes.get(index)).copied();
        let at_word_boundary =
            prev.is_none_or(|byte| !byte.is_ascii_alphanumeric() && byte != b'_' && byte != b'-');
        let at_prefix_boundary = prev.is_none_or(|byte| !byte.is_ascii_alphanumeric());

        if at_word_boundary {
            if let Some((prefix_end, val_end)) = match_named_secret_param(bytes, i) {
                out.push_str(&input[i..prefix_end]);
                out.push_str(REDACTED_CREDENTIAL);
                i = val_end;
                continue;
            }

            if starts_with_ignore_ascii_case(tail, b"bearer") {
                let mut ws = i + 6;
                while matches!(bytes.get(ws), Some(b' ' | b'\t')) {
                    ws += 1;
                }
                if ws > i + 6 {
                    let val_end = scan_secret_token_end(bytes, ws);
                    if val_end > ws {
                        out.push_str(&input[i..ws]);
                        out.push_str(REDACTED_CREDENTIAL);
                        i = val_end;
                        continue;
                    }
                }
            }
        }

        if at_prefix_boundary {
            if tail.starts_with(b"sk-") {
                let val_end = scan_secret_token_end(bytes, i + 3);
                if val_end > i + 3 {
                    out.push_str(REDACTED_CREDENTIAL);
                    i = val_end;
                    continue;
                }
            } else if tail.starts_with(b"AIza") {
                let val_end = scan_secret_token_end(bytes, i + 4);
                if val_end > i + 4 {
                    out.push_str(REDACTED_CREDENTIAL);
                    i = val_end;
                    continue;
                }
            }
        }

        let ch = input[i..].chars().next().expect("i < bytes.len()");
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

/// Scrub credential patterns from a bounded prefix of `raw` and truncate to `max_bytes`
/// on a valid UTF-8 character boundary.
pub(crate) fn scrub_and_truncate_excerpt(raw: &str, max_bytes: usize) -> String {
    let bounded = if raw.len() <= MAX_ERROR_SCAN_BYTES {
        raw
    } else {
        let mut end = MAX_ERROR_SCAN_BYTES;
        while end > 0 && !raw.is_char_boundary(end) {
            end -= 1;
        }
        #[expect(
            clippy::string_slice,
            reason = "`end` was moved back to a char boundary above"
        )]
        let prefix = &raw[..end];
        prefix
    };
    let scrubbed = scrub_credentials(bounded);
    truncate_utf8(&scrubbed, max_bytes)
}

pub(crate) fn truncate_utf8(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    #[expect(
        clippy::string_slice,
        reason = "`end` was moved back to a char boundary above"
    )]
    let mut out = text[..end].to_owned();
    out.push_str("...");
    out
}
