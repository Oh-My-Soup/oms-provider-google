//! Error definitions for `oms-provider-google` (RFC-0001 §4.4 Slot 1, B4, R19).

use std::{fmt, time::Duration};

use oms_contracts::{ContractError, LogicalCallId};
use oms_provider_support::{
    ErrorCodeField, ImageEncodeError, JsonErrorFormat, LogicalCallIdsExhausted,
    ReplayDigestMismatch, UnresolvedContribution,
    thinking_loop::{ThinkingLoopDetection, ThinkingLoopKind},
};
use oms_sdk::SdkError;
use thiserror::Error;

/// How the Gemini API reports errors.
pub(crate) const ERROR_FORMAT: JsonErrorFormat =
    JsonErrorFormat::new(ErrorCodeField::StatusOrNumber);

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
        retryable: bool,
        retry_after: Option<Duration>,
    },

    /// Provider emitted an explicit in-band JSON `error` payload.
    #[error("Google Gemini provider failed (code={code:?}): {message}")]
    ProviderResponseFailed {
        code: Option<String>,
        message: String,
        retry_after: Option<Duration>,
    },

    /// Response body or SSE stream was syntactically or semantically malformed.
    #[error("malformed Google Gemini payload: {0}")]
    MalformedResponse(String),

    /// A streaming response ended before Gemini supplied a terminal `finishReason`.
    #[error("incomplete Google Gemini stream: {0}")]
    IncompleteStream(String),

    /// Streaming thinking-loop detector interrupted a degenerate reasoning loop.
    #[error("Google Gemini thinking loop detected ({kind:?}): {detection}")]
    ThinkingLoopDetected {
        detection: ThinkingLoopDetection,
        kind: Option<ThinkingLoopKind>,
        loop_start_byte: usize,
    },

    /// Verbatim `thoughtSignature` or correlation replay payload failed digest verification.
    #[error("replay payload integrity error: {0}")]
    ReplayIntegrityError(String),

    /// A prompt contribution that the request must contain has no stored text.
    #[error(transparent)]
    UnresolvedContribution(#[from] UnresolvedContribution),

    /// Inline image validation, payload resolution, digest verification, or wire encoding failed.
    #[error(transparent)]
    ImageEncode(#[from] ImageEncodeError),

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

    /// Returns `true` if this error was caused by [`oms_provider_support::thinking_loop::ThinkingLoopDetector`]
    /// interrupting a degenerate reasoning loop.
    pub const fn is_thinking_loop_detected(&self) -> bool {
        matches!(self, Self::ThinkingLoopDetected { .. })
    }
}

impl From<LogicalCallIdsExhausted> for GoogleError {
    fn from(error: LogicalCallIdsExhausted) -> Self {
        Self::IdOverflow(error.to_string())
    }
}

impl From<ReplayDigestMismatch> for GoogleError {
    fn from(error: ReplayDigestMismatch) -> Self {
        Self::ReplayIntegrityError(error.to_string())
    }
}

impl From<GoogleError> for SdkError {
    fn from(err: GoogleError) -> Self {
        match err {
            GoogleError::Broker(sdk_err) => sdk_err,
            GoogleError::Contract(contract_err) => Self::Contract(contract_err),
            GoogleError::InvalidConfig(msg) => Self::InvalidArgument(msg),
            GoogleError::HttpStatus {
                status,
                retryable,
                retry_after,
                ref body_excerpt,
                ..
            } => {
                let context_overflow = is_google_context_overflow(status, body_excerpt);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            GoogleError::ProviderResponseFailed {
                ref code,
                ref message,
                retry_after,
            } => {
                let status = google_error_code_status(code.as_deref());
                let retryable = crate::provider::is_retryable_google_error_code(code.as_deref());
                let context_overflow = is_google_context_overflow(status, message);
                Self::ProviderRejected {
                    status,
                    retryable,
                    retry_after,
                    context_overflow,
                    message: err.to_string(),
                }
            }
            GoogleError::ImageEncode(img_err) => match img_err {
                ImageEncodeError::UnsupportedMediaType { .. }
                | ImageEncodeError::EmptyPayload { .. }
                | ImageEncodeError::PayloadTooLarge { .. }
                | ImageEncodeError::NotContentAddressed { .. } => {
                    Self::InvalidArgument(img_err.to_string())
                }
                ImageEncodeError::MissingPayload { .. } => Self::NotFound(img_err.to_string()),
                ImageEncodeError::DigestMismatch(_) => Self::Internal(img_err.to_string()),
            },
            GoogleError::IncompleteStream(message) => Self::connection_lost(message),
            GoogleError::StreamReceiverClosed => {
                Self::Cancelled("provider event receiver dropped".to_owned())
            }
            other => Self::Internal(other.to_string()),
        }
    }
}

fn google_error_code_status(code: Option<&str>) -> u16 {
    let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) else {
        return 500;
    };
    if let Ok(status) = raw.parse::<u16>() {
        return status;
    }
    match raw.to_ascii_uppercase().as_str() {
        "INVALID_ARGUMENT" | "FAILED_PRECONDITION" | "OUT_OF_RANGE" => 400,
        "UNAUTHENTICATED" => 401,
        "PERMISSION_DENIED" => 403,
        "NOT_FOUND" => 404,
        "ABORTED" | "ALREADY_EXISTS" => 409,
        "RESOURCE_EXHAUSTED" => 429,
        "CANCELLED" => 499,
        "UNIMPLEMENTED" => 501,
        "UNAVAILABLE" | "OVERLOADED" => 503,
        "DEADLINE_EXCEEDED" => 504,
        _ => 500,
    }
}

pub(crate) fn is_google_context_overflow(status: u16, text: &str) -> bool {
    if status != 400 {
        return false;
    }

    let lower = text.to_ascii_lowercase();
    lower.contains("exceeds the maximum number of tokens")
        || lower.contains("input token count")
        || lower.contains("token count exceeds")
        || lower.contains("context length")
        || lower.contains("context window")
}
