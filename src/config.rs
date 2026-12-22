//! Configuration, auth mode, epoch fencing, clock abstraction, and checked `LogicalCallId`
//! allocation for `oms-provider-google` (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use oms_contracts::{
    CapabilityEpoch, LeaseEpoch, LogicalCallId, PolicyEpoch, ProviderAccountAffinity,
    RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
use serde::{Deserialize, Serialize};

use crate::error::GoogleError;

/// Canonical OMS module identifier advertised in `oms-module.toml`.
pub const PROVIDER_MODULE_ID: &str = "oms/provider-google";

/// Package version of `oms-provider-google`.
pub const PROVIDER_VERSION: &str = "0.1.0";

/// API family tag embedded in [`ReplayCompatibilityKey`].
pub const GOOGLE_GEMINI_API_FAMILY: &str = "google_gemini";

/// Default Google Gemini Generative Language API base URL.
pub const DEFAULT_GOOGLE_API_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Default model compatibility class for [`ReplayCompatibilityKey`].
pub const DEFAULT_COMPAT_CLASS: &str = "google-gemini-v1";

/// Default request/response encoding revision for [`ReplayCompatibilityKey`].
pub const DEFAULT_ENCODING_REV: &str = "gemini-v1";

/// Default per-request HTTP timeout in milliseconds.
pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;

/// Brokered authentication header convention for Google Gemini endpoints.
///
/// The provider NEVER holds raw API keys or bearer tokens and NEVER embeds credentials
/// in URL query parameters (`?key=...`); credentials are injected strictly by
/// [`oms_sdk::HttpCredentialBroker`] from an opaque [`SecretHandleId`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoogleAuthMode {
    /// Google Generative Language API key injected by the broker into `x-goog-api-key`.
    #[default]
    ApiKeyHeader,
    /// OAuth bearer token injected by the broker into `authorization` with `"Bearer "` prefix.
    OAuthBearer,
}

impl GoogleAuthMode {
    /// Header name passed to [`oms_contracts::HttpBrokerRequest::credential_header`].
    pub const fn credential_header(self) -> &'static str {
        match self {
            Self::ApiKeyHeader => "x-goog-api-key",
            Self::OAuthBearer => "authorization",
        }
    }

    /// Optional prefix passed to [`oms_contracts::HttpBrokerRequest::credential_prefix`].
    pub const fn credential_prefix(self) -> Option<&'static str> {
        match self {
            Self::ApiKeyHeader => None,
            Self::OAuthBearer => Some("Bearer "),
        }
    }
}

/// Thinking effort level for Gemini 2.5+/3+ `generationConfig.thinkingConfig.thinkingLevel`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GoogleThinkingLevel {
    #[serde(rename = "MINIMAL")]
    Minimal,
    #[serde(rename = "LOW")]
    Low,
    #[serde(rename = "MEDIUM")]
    Medium,
    #[serde(rename = "HIGH")]
    High,
}

impl GoogleThinkingLevel {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
        }
    }
}

/// Gemini thinking configuration serialized inside `generationConfig.thinkingConfig`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleThinkingConfig {
    /// Whether to ask Gemini to include thought summary parts (`thought: true`).
    #[serde(default = "default_true")]
    pub include_thoughts: bool,
    /// Optional explicit token budget (`thinkingBudget`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Optional discrete thinking level (`thinkingLevel`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_level: Option<GoogleThinkingLevel>,
}

impl GoogleThinkingConfig {
    /// Construct a thinking config requesting thought summaries with an explicit token budget.
    pub const fn with_budget(budget: u32) -> Self {
        Self {
            include_thoughts: true,
            thinking_budget: Some(budget),
            thinking_level: None,
        }
    }

    /// Construct a thinking config requesting thought summaries with a discrete level.
    pub const fn with_level(level: GoogleThinkingLevel) -> Self {
        Self {
            include_thoughts: true,
            thinking_budget: None,
            thinking_level: Some(level),
        }
    }
}

/// Configuration for [`crate::GoogleGeminiProvider`].
///
/// Strictly holds an opaque [`SecretHandleId`] rather than raw API keys or OAuth
/// tokens (RFC-0001 §4.3, R19, B5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoogleGeminiConfig {
    /// Base URL for the Gemini REST API (e.g. `https://generativelanguage.googleapis.com/v1beta`),
    /// or a complete `:streamGenerateContent` / `:generateContent` endpoint URL.
    pub api_base_url: String,
    /// Default model identifier (e.g. `"gemini-2.5-pro"` or `"gemini-3-flash-preview"`).
    pub model: String,
    /// Account affinity tag scoped into [`ReplayCompatibilityKey`].
    pub account_affinity: ProviderAccountAffinity,
    /// Opaque host-brokered secret handle (NEVER raw API key bytes!).
    pub secret_handle: SecretHandleId,
    /// Brokered credential header mode (`x-goog-api-key` vs `authorization: Bearer `).
    #[serde(default)]
    pub auth_mode: GoogleAuthMode,
    /// Model compatibility class scoped into [`ReplayCompatibilityKey`].
    pub compat_class: String,
    /// Encoding revision scoped into [`ReplayCompatibilityKey`].
    pub encoding_rev: String,
    /// Optional system instruction override serialized into `systemInstruction`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_instruction_override: Option<String>,
    /// Optional `generationConfig.maxOutputTokens`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    /// Optional `generationConfig.thinkingConfig`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<GoogleThinkingConfig>,
    /// Optional caller-owned Google context-cache resource name (`cachedContent`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_content: Option<String>,
    /// Redirect reauthorization policy passed to [`oms_sdk::HttpCredentialBroker`].
    /// Defaults to [`RedirectPolicy::DenyAll`] (fail closed).
    #[serde(default)]
    pub redirect_policy: RedirectPolicy,
    /// Request timeout in milliseconds passed to the HTTP broker.
    #[serde(default = "default_timeout_ms")]
    pub timeout_ms: u64,
    /// Whether to target `:streamGenerateContent?alt=sse` (`true`) or `:generateContent` (`false`).
    #[serde(default = "default_true")]
    pub stream: bool,
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

impl GoogleGeminiConfig {
    /// Create a new configuration with secure defaults (`RedirectPolicy::DenyAll`,
    /// `x-goog-api-key` brokered auth, SSE streaming enabled).
    pub fn new(
        api_base_url: impl Into<String>,
        model: impl Into<String>,
        account_affinity: ProviderAccountAffinity,
        secret_handle: SecretHandleId,
    ) -> Self {
        Self {
            api_base_url: api_base_url.into(),
            model: model.into(),
            account_affinity,
            secret_handle,
            auth_mode: GoogleAuthMode::ApiKeyHeader,
            compat_class: DEFAULT_COMPAT_CLASS.to_owned(),
            encoding_rev: DEFAULT_ENCODING_REV.to_owned(),
            system_instruction_override: None,
            max_output_tokens: None,
            thinking: None,
            cached_content: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
        }
    }

    pub fn with_auth_mode(mut self, auth_mode: GoogleAuthMode) -> Self {
        self.auth_mode = auth_mode;
        self
    }

    pub fn with_compat_class(mut self, compat_class: impl Into<String>) -> Self {
        self.compat_class = compat_class.into();
        self
    }

    pub fn with_encoding_rev(mut self, encoding_rev: impl Into<String>) -> Self {
        self.encoding_rev = encoding_rev.into();
        self
    }

    pub fn with_system_instruction_override(mut self, instruction: impl Into<String>) -> Self {
        self.system_instruction_override = Some(instruction.into());
        self
    }

    pub fn with_max_output_tokens(mut self, max_output_tokens: u32) -> Self {
        self.max_output_tokens = Some(max_output_tokens);
        self
    }

    pub fn with_thinking(mut self, thinking: GoogleThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_cached_content(mut self, cached_content: impl Into<String>) -> Self {
        self.cached_content = Some(cached_content.into());
        self
    }

    pub fn with_redirect_policy(mut self, redirect_policy: RedirectPolicy) -> Self {
        self.redirect_policy = redirect_policy;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = timeout_ms;
        self
    }

    pub fn with_stream(mut self, stream: bool) -> Self {
        self.stream = stream;
        self
    }

    /// Resolve the exact Gemini `GenerateContent` HTTP endpoint URL for `model`.
    ///
    /// Never embeds API keys in query parameters; credentials flow exclusively via
    /// [`oms_contracts::HttpBrokerRequest::credential_header`].
    pub fn endpoint_url_for_model(&self, model: &str) -> String {
        let base = self.api_base_url.trim().trim_end_matches('/');
        if base.contains(":streamGenerateContent") || base.contains(":generateContent") {
            return base.to_owned();
        }
        let normalized_model = model.trim().strip_prefix("models/").unwrap_or(model.trim());
        if self.stream {
            format!("{base}/models/{normalized_model}:streamGenerateContent?alt=sse")
        } else {
            format!("{base}/models/{normalized_model}:generateContent")
        }
    }

    /// Validate structural and security invariants of this configuration.
    pub fn validate(&self) -> Result<(), GoogleError> {
        let url = self.api_base_url.trim();
        if url.is_empty() {
            return Err(GoogleError::InvalidConfig(
                "api_base_url must not be empty".to_owned(),
            ));
        }
        if !(url.starts_with("https://") || url.starts_with("http://")) {
            return Err(GoogleError::InvalidConfig(format!(
                "api_base_url `{url}` must start with https:// or http://"
            )));
        }
        if url.contains("key=") {
            return Err(GoogleError::InvalidConfig(
                "api_base_url must NOT embed raw API keys in query parameters; use SecretHandleId"
                    .to_owned(),
            ));
        }
        if self.model.trim().is_empty() {
            return Err(GoogleError::InvalidConfig(
                "model must not be empty".to_owned(),
            ));
        }
        if self.compat_class.trim().is_empty() {
            return Err(GoogleError::InvalidConfig(
                "compat_class must not be empty".to_owned(),
            ));
        }
        if self.encoding_rev.trim().is_empty() {
            return Err(GoogleError::InvalidConfig(
                "encoding_rev must not be empty".to_owned(),
            ));
        }
        if self.timeout_ms == 0 {
            return Err(GoogleError::InvalidConfig(
                "timeout_ms must be greater than zero".to_owned(),
            ));
        }
        // RFC-0001 R19 / B5: Provider enforces strict redirect policies (DenyAll or SameOriginOnly).
        match &self.redirect_policy {
            RedirectPolicy::DenyAll | RedirectPolicy::SameOriginOnly => {}
            RedirectPolicy::AllowListedOrigins { .. } => {
                return Err(GoogleError::InvalidConfig(
                    "Google Gemini provider only permits RedirectPolicy::DenyAll or SameOriginOnly"
                        .to_owned(),
                ));
            }
        }
        Ok(())
    }

    /// Derive the full [`ReplayCompatibilityKey`] scoping durable `ReplayAttachment`s
    /// (`thoughtSignature` blocks and function-call correlation metadata).
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: GOOGLE_GEMINI_API_FAMILY.to_owned(),
            endpoint: self.api_base_url.trim().trim_end_matches('/').to_owned(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: self.compat_class.clone(),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Snapshot of runtime fencing epochs stamped onto every [`oms_contracts::HttpBrokerRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EpochSnapshot {
    pub lease_epoch: LeaseEpoch,
    pub policy_epoch: PolicyEpoch,
    pub capability_epoch: CapabilityEpoch,
}

impl Default for EpochSnapshot {
    fn default() -> Self {
        Self {
            lease_epoch: LeaseEpoch::initial(),
            policy_epoch: PolicyEpoch::initial(),
            capability_epoch: CapabilityEpoch::initial(),
        }
    }
}

/// Live source of runtime fencing epochs (`lease_epoch`, `policy_epoch`, `capability_epoch`)
/// forwarded to [`oms_sdk::HttpCredentialBroker`] for dispatch-time revalidation.
pub trait EpochProvider: Send + Sync {
    fn current_epochs(&self) -> EpochSnapshot;
}

/// Fixed epoch provider returning a constant [`EpochSnapshot`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StaticEpochProvider {
    snapshot: EpochSnapshot,
}

impl StaticEpochProvider {
    pub const fn new(snapshot: EpochSnapshot) -> Self {
        Self { snapshot }
    }
}

impl EpochProvider for StaticEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        self.snapshot
    }
}

/// Thread-safe mutable epoch provider suitable for live `oms-runtime` integration.
#[derive(Debug)]
#[expect(
    clippy::struct_field_names,
    reason = "field names mirror the `EpochSnapshot` fields they store"
)]
pub struct AtomicEpochProvider {
    lease_epoch: AtomicU64,
    policy_epoch: AtomicU64,
    capability_epoch: AtomicU64,
}

impl AtomicEpochProvider {
    pub const fn new(initial: EpochSnapshot) -> Self {
        Self {
            lease_epoch: AtomicU64::new(initial.lease_epoch.as_u64()),
            policy_epoch: AtomicU64::new(initial.policy_epoch.as_u64()),
            capability_epoch: AtomicU64::new(initial.capability_epoch.as_u64()),
        }
    }

    pub fn set(&self, snapshot: EpochSnapshot) {
        self.lease_epoch
            .store(snapshot.lease_epoch.as_u64(), Ordering::Release);
        self.policy_epoch
            .store(snapshot.policy_epoch.as_u64(), Ordering::Release);
        self.capability_epoch
            .store(snapshot.capability_epoch.as_u64(), Ordering::Release);
    }
}

impl Default for AtomicEpochProvider {
    fn default() -> Self {
        Self::new(EpochSnapshot::default())
    }
}

impl EpochProvider for AtomicEpochProvider {
    fn current_epochs(&self) -> EpochSnapshot {
        EpochSnapshot {
            lease_epoch: LeaseEpoch::new(self.lease_epoch.load(Ordering::Acquire)),
            policy_epoch: PolicyEpoch::new(self.policy_epoch.load(Ordering::Acquire)),
            capability_epoch: CapabilityEpoch::new(self.capability_epoch.load(Ordering::Acquire)),
        }
    }
}

/// Time source abstraction used for acknowledgment timestamps.
pub trait Clock: Send + Sync {
    fn now_unix_ms(&self) -> u64;
}

/// Wall-clock [`Clock`] backed by [`SystemTime::now`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now_unix_ms(&self) -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| {
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX)
            })
    }
}

/// Deterministic controllable [`Clock`] for tests.
#[derive(Debug)]
pub struct FixedClock {
    now_ms: AtomicU64,
}

impl FixedClock {
    pub const fn new(initial_unix_ms: u64) -> Self {
        Self {
            now_ms: AtomicU64::new(initial_unix_ms),
        }
    }

    pub fn set_unix_ms(&self, unix_ms: u64) {
        self.now_ms.store(unix_ms, Ordering::Release);
    }

    pub fn advance_ms(&self, delta_ms: u64) {
        let mut current = self.now_ms.load(Ordering::Acquire);
        loop {
            let next = current.saturating_add(delta_ms);
            match self.now_ms.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }
}

impl Clock for FixedClock {
    fn now_unix_ms(&self) -> u64 {
        self.now_ms.load(Ordering::Acquire)
    }
}

/// Checked, monotonic, non-wrapping allocator for internal [`LogicalCallId`]s (RFC-0001 §2.2, B4).
#[derive(Debug)]
pub struct LogicalCallIdAllocator {
    next_id: AtomicU64,
}

impl LogicalCallIdAllocator {
    /// Create an allocator starting from `first_id` (must be non-zero).
    pub const fn new(first_id: LogicalCallId) -> Self {
        Self {
            next_id: AtomicU64::new(first_id.as_u64()),
        }
    }

    /// Allocate the next unique [`LogicalCallId`] using checked non-wrapping arithmetic.
    ///
    /// Never wraps or reuses an identifier.
    pub fn allocate(&self) -> Result<LogicalCallId, GoogleError> {
        let mut current = self.next_id.load(Ordering::Acquire);
        loop {
            if current == 0 {
                return Err(GoogleError::IdOverflow(
                    "logical_call_id counter exhausted (u64::MAX reached)".to_owned(),
                ));
            }
            let next = current.checked_add(1).unwrap_or(0);
            match self.next_id.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(LogicalCallId::new(current)),
                Err(observed) => current = observed,
            }
        }
    }
}

impl Default for LogicalCallIdAllocator {
    fn default() -> Self {
        Self::new(LogicalCallId::initial())
    }
}
