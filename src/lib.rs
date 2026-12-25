//! `oms-provider-google` — Google Gemini `GenerateContent` API Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §§4.4 Slot 1, 5.2, 7 Phase 2, R9–R11, R19, B4).
//!
//! # Key Guarantees
//! - `#![forbid(unsafe_code)]`
//! - **Brokered HTTP & Credential Isolation (`R19`)**: Uses exclusively
//!   [`oms_sdk::HttpCredentialBroker`] + opaque [`oms_contracts::SecretHandleId`]
//!   with `x-goog-api-key` (or `authorization: Bearer ` for OAuth) and
//!   [`oms_contracts::RedirectPolicy::DenyAll`] (or `SameOriginOnly`). Never embeds
//!   raw keys in headers or `?key=...` query strings.
//! - **Verbatim `thoughtSignature` Replay (`replay.rs`, `encode.rs`, `parse.rs`)**:
//!   Captures and replays exact `thoughtSignature` bytes on `thought`, `text`, and
//!   `functionCall` parts via durable `ReplayMode::SignedBlock` attachments, stripping
//!   foreign or compatibility-mismatched attachments safely.
//! - **Canonical Function Calling & RFC-0001 B4 Enforcement**: Supports both explicit
//!   `functionCall.id` (rejecting empty or duplicate explicit IDs BEFORE execution) and
//!   positional id-less Gemini correlation via `ReplayMode::CorrelationMetadata` (never
//!   fabricating synthetic native IDs), while rejecting missing/empty function names and
//!   ordering parallel `functionResponse` parts canonically.
//! - **Bounded Pre-Delta Retry (`R9`, `R13`)**: Retries transient HTTP statuses
//!   (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529` honoring `Retry-After`) and benign empty
//!   completions strictly before any observable assistant delta is emitted downstream.
//! - **Native Multimodal `ImageRef` Encoding**: Resolves and validates raster `ImageRef` blocks
//!   into native Gemini `{"inlineData": {"mimeType": ..., "data": ...}}` parts within a 16 MiB
//!   per-request base64 byte budget and at most 3,600 images (newest first, leaving headroom below
//!   Google's 20 MB inline request limit), degrading unavailable, oversized, empty, unsupported
//!   MIME (`image/gif`, etc.), non-content-addressed, or unconfigured-resolver references to
//!   `[image_ref: ...]` placeholder text while keeping digest mismatches fail-closed.
//! - **Per-Request `ModelRequestOptions`**: Implements [`oms_sdk::Provider::stream_turn_with_options`]
//!   mapping `SamplingParams` (`temperature`, `topP`, `topK`, `maxOutputTokens`, `stopSequences`)
//!   into `generationConfig` (enforcing Gemini's 5-stop-sequence limit) and `ServiceTier` onto
//!   `serviceTier`.
//! - **Safety / Recitation / Prompt-Block Isolation**: Isolates `SAFETY`, `RECITATION`,
//!   `MALFORMED_FUNCTION_CALL`, and `promptFeedback.blockReason` into
//!   `ProviderEvent::RefusalDiagnostic` rather than canonical user-visible replay.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod model_rules;
pub mod parse;
pub mod provider;
pub mod replay;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV,
    DEFAULT_GOOGLE_API_BASE_URL, DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock,
    GOOGLE_GEMINI_API_FAMILY, GoogleAuthMode, GoogleGeminiConfig, GoogleThinkingConfig,
    GoogleThinkingLevel, LogicalCallIdAllocator, MAX_API_BASE_URL_LEN, MAX_MODEL_ID_LEN,
    PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider, SystemClock,
    default_google_retry_policy, model_family, resolve_google_endpoint, validate_model_id,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedGenerateContentRequest, EncodedImageBlock,
    ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver, InMemoryContributionResolver,
    InMemoryImagePayloadResolver, MAX_GOOGLE_REQUEST_IMAGES, MAX_GOOGLE_STOP_SEQUENCES,
    MAX_INLINE_IMAGE_BYTES, MAX_TOTAL_INLINE_IMAGE_BYTES, compute_projection_digest,
    effective_model, encode_function_declaration, encode_generate_content_request,
    encode_generate_content_request_with_options, encode_tool_outcome, validate_image_media_type,
};
pub use error::{GoogleError, MalformedCorrelationKind};
pub use model_rules::{
    GoogleModelCapabilities, MODEL_RULES, model_capabilities,
    model_supports_function_response_parts,
};
pub use parse::{
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, ParseContext, is_sse_response,
    parse_generate_content_body, parse_generate_content_stream,
};
pub use provider::GoogleGeminiProvider;
pub use replay::{
    GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
    GoogleSignedPartKind, GoogleSignedPartRecord, GoogleSignedSegment, InMemoryReplayPayloadStore,
    ReplayPayloadStore, load_verified_payload, store_verified_payload,
};
