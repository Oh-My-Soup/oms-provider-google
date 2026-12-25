//! `oms-provider-google` — Google Gemini `GenerateContent` API Provider for OMS v2
//! (Slot 1, RFC-0001 v5 §§4.4 Slot 1, 5.2, 7 Phase 2, R9–R11, R19, B4, Wave 2A `P1-04`).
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
//! - **Model-Aware Gemini 2.5 `thinkingBudget` & Gemini 3+/4+ `thinkingLevel` (`thinking.rs`)**:
//!   Resolves [`oms_contracts::EffortPolicy`] and [`oms_contracts::ThinkingEffort`] against
//!   per-family bounds (`Off -> 0` with `includeThoughts: false` on Gemini 2.5 Flash (`128..=24_576`)
//!   and Flash-Lite (`512..=24_576`, `Off` by default), mandatory `128..=32_768` clamping on
//!   Gemini 2.5 Pro, `thinkingLevel` on Gemini 3.x/4.x).
//! - **Canonical Function Calling & RFC-0001 B4 Enforcement**: Supports both explicit
//!   `functionCall.id` (rejecting empty or duplicate explicit IDs BEFORE execution) and
//!   positional id-less Gemini correlation via `ReplayMode::CorrelationMetadata` (never
//!   fabricating synthetic native IDs), while rejecting missing/empty function names and
//!   ordering parallel `functionResponse` parts canonically.
//! - **Bounded Pre-Delta Retry (`R9`, `R13`)**: Retries transient HTTP statuses
//!   (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529` honoring `Retry-After`) and benign empty
//!   completions strictly before any observable assistant delta is emitted downstream.
//! - **Streaming Markup Healing & Thinking-Loop Detection (`parse/guards.rs`)**: Wires
//!   [`oms_provider_support::stream_heal::StreamMarkupHealer`] and
//!   [`oms_provider_support::thinking_loop::ThinkingLoopDetector`] directly into SSE/JSON parsing
//!   to heal leaked `<think>`/Harmony/`DSML` tokens across arbitrary chunk boundaries and abort
//!   runaway reasoning loops fail-closed.
//! - **Brokered Quota & Rate-Limit Snapshots (`quota.rs`)**: Exposes [`GoogleQuotaFetcher`] and
//!   passive HTTP header / `429 QuotaFailure` capture for `oms usage` and `/usage`.
//! - **Native Multimodal `ImageRef` Encoding**: Resolves and validates raster `ImageRef` blocks
//!   fail-closed via [`oms_provider_support::media::resolve_and_encode_image_ref`] into native
//!   Gemini `{"inlineData": {"mimeType": ..., "data": ...}}` parts.
//! - **Wave 0/2 `ModelRequestOptions`**: Implements [`oms_sdk::Provider::stream_turn_with_options`]
//!   mapping `SamplingParams`, `ServiceTier`, and `CacheRetention` / validated `cachedContent`.
//! - **Safety / Recitation / Prompt-Block Isolation**: Isolates `SAFETY`, `RECITATION`,
//!   `MALFORMED_FUNCTION_CALL`, and `promptFeedback.blockReason` into
//!   `ProviderEvent::RefusalDiagnostic` rather than canonical user-visible replay.

#![forbid(unsafe_code)]

pub mod config;
pub mod encode;
pub mod error;
pub mod parse;
pub mod provider;
pub mod quota;
pub mod replay;
pub mod thinking;

pub use config::{
    AtomicEpochProvider, Clock, DEFAULT_COMPAT_CLASS, DEFAULT_ENCODING_REV,
    DEFAULT_GOOGLE_API_BASE_URL, DEFAULT_TIMEOUT_MS, EpochProvider, EpochSnapshot, FixedClock,
    GOOGLE_GEMINI_API_FAMILY, GoogleAuthMode, GoogleGeminiConfig, GoogleThinkingConfig,
    GoogleThinkingLevel, LogicalCallIdAllocator, MAX_API_BASE_URL_LEN, MAX_CACHED_CONTENT_NAME_LEN,
    MAX_MODEL_ID_LEN, PROVIDER_MODULE_ID, PROVIDER_VERSION, RetryPolicy, StaticEpochProvider,
    SystemClock, model_family, resolve_google_endpoint, validate_cached_content_name,
    validate_model_id,
};
pub use encode::{
    ContributionResolver, EncodeOptions, EncodedGenerateContentRequest, EncodedImageBlock,
    ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver, InMemoryContributionResolver,
    InMemoryImagePayloadResolver, MAX_INLINE_IMAGE_BYTES, compute_projection_digest,
    effective_cache_retention, effective_model, effective_service_tier,
    encode_function_declaration, encode_generate_content_request,
    encode_generate_content_request_with_options, encode_service_tier, encode_tool_outcome,
    validate_image_media_type,
};
pub use error::{GoogleError, MalformedCorrelationKind};
pub use parse::{
    GoogleStreamGuardsConfig, GoogleStreamHooks, HarmonyLeakHook, MAX_SSE_BODY_BYTES,
    MAX_SSE_LINE_BYTES, ParseContext, StreamHealEvent, StreamHealHook, ThinkingLoopEvent,
    ThinkingLoopHook, is_sse_response, parse_generate_content_body,
    parse_generate_content_body_with_guards, parse_generate_content_stream,
    parse_generate_content_stream_with_guards,
};
pub use provider::{GoogleGeminiProvider, GoogleTurnOptions};
pub use quota::{
    GOOGLE_PER_USER_QUOTA_PATH, GOOGLE_QUOTA_SUMMARY_PATH, GoogleQuotaEndpoint, GoogleQuotaFetcher,
    GoogleQuotaModelUsage, GoogleQuotaSnapshot, GoogleQuotaSource, GoogleQuotaStatus,
    GoogleQuotaUnit, GoogleQuotaViolation, GoogleQuotaWindow, MAX_QUOTA_BODY_BYTES,
    MAX_QUOTA_MODEL_SHARES, MAX_QUOTA_VIOLATIONS, MAX_QUOTA_WINDOWS, QUOTA_WARNING_USED_PCT,
    QuotaObserver, parse_google_duration_ms, parse_google_per_user_quota_json,
    parse_google_quota_error_body, parse_google_quota_summary_json,
    parse_google_rate_limit_headers, parse_iso8601_utc_unix_ms,
};
pub use replay::{
    GoogleCallCorrelation, GoogleCorrelationPayload, GoogleSignedBlocksPayload,
    GoogleSignedPartKind, GoogleSignedPartRecord, InMemoryReplayPayloadStore, ReplayPayloadStore,
    load_verified_payload, store_verified_payload,
};
pub use thinking::{
    GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET, GEMINI_25_FLASH_MAX_THINKING_BUDGET,
    GEMINI_25_LOW_THINKING_BUDGET, GEMINI_25_MEDIUM_THINKING_BUDGET, GEMINI_25_MIN_THINKING_BUDGET,
    GEMINI_25_PRO_MAX_THINKING_BUDGET, GoogleThinkingMode, GoogleThinkingSpec,
    ResolvedGoogleThinking, clamp_gemini_thinking_budget, google_thinking_spec,
    map_effort_to_google_thinking_level, resolve_google_thinking, resolve_google_thinking_effort,
};
