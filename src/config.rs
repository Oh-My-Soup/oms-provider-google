//! Configuration and auth mode for `oms-provider-google`, and the shared epoch, clock and
//! `LogicalCallId` sources it uses (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use oms_contracts::{
    ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey, SecretHandleId,
};
pub use oms_provider_support::LogicalCallIdAllocator;
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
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

/// Default for [`GoogleGeminiConfig::timeout_ms`].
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
    /// Compatibility class scoped into [`ReplayCompatibilityKey`] together with the model family.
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
    /// Longest wait for the response headers and for each next part of the body, in milliseconds.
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
            // The URL is not shown, because it can contain a password or a key.
            return Err(GoogleError::InvalidConfig(
                "api_base_url must start with https:// or http://".to_owned(),
            ));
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
    ///
    /// The key is for the configured model.
    pub fn compatibility_key(&self) -> ReplayCompatibilityKey {
        self.compatibility_key_for_model(&self.model)
    }

    /// Derive the [`ReplayCompatibilityKey`] for `model`, which a request plan can choose.
    pub fn compatibility_key_for_model(&self, model: &str) -> ReplayCompatibilityKey {
        ReplayCompatibilityKey {
            provider_impl: PROVIDER_MODULE_ID.to_owned(),
            api_family: GOOGLE_GEMINI_API_FAMILY.to_owned(),
            endpoint: self.api_base_url.trim().trim_end_matches('/').to_owned(),
            account_scope: self.account_affinity.clone(),
            model_compat_class: format!("{}:{}", self.compat_class, model_family(model)),
            encoding_rev: self.encoding_rev.clone(),
        }
    }
}

/// Model family of `model`: its name without `models/`, `-latest` or a version such as `-001`.
///
/// Thought signatures are only replayed to the family that produced them.
pub fn model_family(model: &str) -> String {
    let name = model.trim().to_ascii_lowercase();
    let name = name.strip_prefix("models/").unwrap_or(&name);
    let is_version =
        |suffix: &str| suffix.len() == 3 && suffix.bytes().all(|byte| byte.is_ascii_digit());
    name.rsplit_once('-')
        .filter(|(_, suffix)| *suffix == "latest" || is_version(suffix))
        .map_or(name, |(family, _)| family)
        .to_owned()
}
