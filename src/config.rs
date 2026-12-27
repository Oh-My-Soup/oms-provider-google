//! Configuration and auth mode for `oms-provider-google`, and the shared epoch, clock and
//! `LogicalCallId` sources it uses (RFC-0001 §2.2, §4.3, §4.4 Slot 1, R19).

use std::time::Duration;

use oms_contracts::{
    CacheRetention, EffortPolicy, ProviderAccountAffinity, RedirectPolicy, ReplayCompatibilityKey,
    SecretHandleId, ServiceTier, ThinkingEffort,
};
use oms_provider_support::retry::{
    DEFAULT_BASE_DELAY, DEFAULT_EMPTY_COMPLETION_RETRIES, DEFAULT_MAX_ATTEMPTS,
};
pub use oms_provider_support::{LogicalCallIdAllocator, retry::RetryPolicy};
pub use oms_sdk::{
    AtomicEpochProvider, Clock, EpochProvider, EpochSnapshot, FixedClock, StaticEpochProvider,
    SystemClock,
};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::{error::GoogleError, thinking::resolve_google_thinking};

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

/// Maximum length in bytes of a bare Gemini model identifier (excluding an optional leading
/// `"models/"` prefix).
pub const MAX_MODEL_ID_LEN: usize = 128;

/// Maximum length in bytes of [`GoogleGeminiConfig::api_base_url`].
pub const MAX_API_BASE_URL_LEN: usize = 4_096;

/// Maximum length in bytes of a Google `cachedContent` resource reference (`CS-37`).
pub const MAX_CACHED_CONTENT_NAME_LEN: usize = 512;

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

/// Thinking effort level for Gemini 3+/4+ `generationConfig.thinkingConfig.thinkingLevel`.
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
    /// Documented deepest level for Gemini 4 Hydrogen / Neon (`"xhigh"`).
    #[serde(rename = "xhigh")]
    Xhigh,
}

impl GoogleThinkingLevel {
    pub const fn as_wire_str(self) -> &'static str {
        match self {
            Self::Minimal => "MINIMAL",
            Self::Low => "LOW",
            Self::Medium => "MEDIUM",
            Self::High => "HIGH",
            Self::Xhigh => "xhigh",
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

    /// Construct a thinking config that explicitly disables thinking (`thinkingBudget: 0`,
    /// `includeThoughts: false`) for Gemini 2.5 Flash / Flash-Lite models.
    pub const fn disabled() -> Self {
        Self {
            include_thoughts: false,
            thinking_budget: Some(0),
            thinking_level: None,
        }
    }

    /// Override whether Google returns human-readable thought summaries (`includeThoughts`).
    pub const fn with_include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = include_thoughts;
        self
    }

    /// Resolve a model-aware [`GoogleThinkingConfig`] from a [`ThinkingEffort`].
    pub fn from_effort(model: &str, effort: ThinkingEffort) -> Option<Self> {
        resolve_google_thinking(model, EffortPolicy::Persistent(effort), None, false)
            .thinking_config
    }

    /// Resolve a model-aware [`GoogleThinkingConfig`] from an [`EffortPolicy`] and optional parent
    /// effort.
    pub fn from_effort_policy(
        model: &str,
        policy: EffortPolicy,
        parent_effort: Option<ThinkingEffort>,
    ) -> Option<Self> {
        resolve_google_thinking(model, policy, parent_effort, false).thinking_config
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
    /// Optional model-aware [`EffortPolicy`] resolved into Gemini 2.5 `thinkingBudget` or Gemini
    /// 3+/4+ `thinkingLevel` when [`Self::thinking`] is not pinned explicitly.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort_policy: Option<EffortPolicy>,
    /// When `true`, requests `includeThoughts: false` while preserving internal reasoning.
    #[serde(default, skip_serializing_if = "is_false")]
    pub hide_thinking_summary: bool,
    /// Default [`ServiceTier`] hint (overridden by non-default `ModelRequestOptions::service_tier`).
    #[serde(default, skip_serializing_if = "is_default_service_tier")]
    pub service_tier: ServiceTier,
    /// Default [`CacheRetention`] hint (overridden by non-default `ModelRequestOptions::cache_retention`).
    #[serde(default, skip_serializing_if = "is_default_cache_retention")]
    pub cache_retention: CacheRetention,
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
    /// Bounded pre-delta retry policy for transient HTTP errors and benign empty completions.
    #[serde(default = "default_google_retry_policy")]
    pub retry_policy: RetryPolicy,
}

/// Default [`RetryPolicy`] for Google Gemini with a 60-second single-retry ceiling and
/// 120-second cumulative wait ceiling so `google.rpc.RetryInfo` backoff delays (commonly
/// 30–60 s on 429 responses) are honored rather than rejected immediately.
pub const fn default_google_retry_policy() -> RetryPolicy {
    RetryPolicy::new(
        DEFAULT_MAX_ATTEMPTS,
        DEFAULT_BASE_DELAY,
        Duration::from_secs(60),
        Duration::from_secs(120),
        DEFAULT_EMPTY_COMPLETION_RETRIES,
    )
}

const fn default_timeout_ms() -> u64 {
    DEFAULT_TIMEOUT_MS
}

const fn default_true() -> bool {
    true
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool"
)]
const fn is_false(value: &bool) -> bool {
    !*value
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool"
)]
const fn is_default_service_tier(tier: &ServiceTier) -> bool {
    matches!(tier, ServiceTier::Default)
}

#[expect(
    clippy::trivially_copy_pass_by_ref,
    reason = "serde skip_serializing_if requires fn(&T) -> bool"
)]
const fn is_default_cache_retention(retention: &CacheRetention) -> bool {
    matches!(retention, CacheRetention::Default)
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
            effort_policy: None,
            hide_thinking_summary: false,
            service_tier: ServiceTier::Default,
            cache_retention: CacheRetention::Default,
            cached_content: None,
            redirect_policy: RedirectPolicy::DenyAll,
            timeout_ms: DEFAULT_TIMEOUT_MS,
            stream: true,
            retry_policy: default_google_retry_policy(),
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
        self.effort_policy = None;
        self
    }

    /// Configure a model-aware [`EffortPolicy`] resolved into Gemini 2.5 `thinkingBudget` or
    /// Gemini 3+/4+ `thinkingLevel`. Clears any pinned static [`Self::thinking`].
    pub fn with_effort_policy(mut self, effort_policy: EffortPolicy) -> Self {
        self.effort_policy = Some(effort_policy);
        self.thinking = None;
        self
    }

    /// Shorthand for `.with_effort_policy(EffortPolicy::Persistent(effort))`.
    pub fn with_thinking_effort(self, effort: ThinkingEffort) -> Self {
        self.with_effort_policy(EffortPolicy::Persistent(effort))
    }

    /// Request Google to omit human-readable thought summaries (`includeThoughts: false`).
    pub const fn with_hide_thinking_summary(mut self, hide: bool) -> Self {
        self.hide_thinking_summary = hide;
        self
    }

    /// Configure a default [`ServiceTier`] hint (`Fast`/`UltraFast` -> `"priority"`, `Slow` -> `"flex"`).
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.service_tier = service_tier;
        self
    }

    /// Configure a default [`CacheRetention`] hint alongside caller-owned `cachedContent` references.
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.cache_retention = cache_retention;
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

    /// Configure the bounded pre-delta [`RetryPolicy`] for transient HTTP errors and empty
    /// completions.
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Build the exact Gemini `GenerateContent` HTTP endpoint URL for `model`.
    ///
    /// Returns an empty string if `self.api_base_url` or `model` fails validation; prefer
    /// [`Self::try_endpoint_url_for_model`] when handling untrusted configuration or per-request
    /// model overrides.
    ///
    /// Never embeds API keys or OAuth tokens in query parameters; credentials flow exclusively via
    /// [`oms_contracts::HttpBrokerRequest::credential_header`].
    pub fn endpoint_url_for_model(&self, model: &str) -> String {
        self.try_endpoint_url_for_model(model).unwrap_or_default()
    }

    /// Build and strictly validate the exact Gemini `GenerateContent` HTTP endpoint URL for
    /// `model`.
    pub fn try_endpoint_url_for_model(&self, model: &str) -> Result<String, GoogleError> {
        resolve_google_endpoint_for_model(self, model)
    }

    /// Validate structural and security invariants of this configuration fail-closed.
    pub fn validate(&self) -> Result<(), GoogleError> {
        let _ = self.try_endpoint_url_for_model(&self.model)?;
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
        if let Some(ref cached) = self.cached_content {
            let _ = validate_cached_content_name(cached)?;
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

/// Strictly validate a Google Gemini model identifier fail-closed (RFC-0001 R19).
///
/// Accepts either a bare model identifier (e.g. `"gemini-2.5-pro"`) or a single `"models/"`
/// resource prefix (e.g. `"models/gemini-2.5-pro-001"`), returning the validated bare model
/// identifier without the `"models/"` prefix.
///
/// Rejects empty or overlong values, whitespace, NUL and ASCII control bytes, path traversal
/// (`..`, leading/trailing `.`), `/`, `\`, `:`, `?`, `#`, `&`, `%`, and case-insensitive `key=`.
pub fn validate_model_id(raw: &str) -> Result<&str, GoogleError> {
    let normalized = raw.strip_prefix("models/").unwrap_or(raw);
    if normalized.is_empty() || normalized.len() > MAX_MODEL_ID_LEN {
        return Err(GoogleError::InvalidConfig(format!(
            "model_id must be 1..={MAX_MODEL_ID_LEN} characters"
        )));
    }
    if raw.chars().any(char::is_whitespace) || raw.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(GoogleError::InvalidConfig(
            "model_id must not contain whitespace or control characters".to_owned(),
        ));
    }
    reject_forbidden_model_patterns(normalized)?;
    if normalized.starts_with('.') || normalized.ends_with('.') {
        return Err(GoogleError::InvalidConfig(
            "model_id must not start or end with '.'".to_owned(),
        ));
    }
    if !normalized
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
    {
        return Err(GoogleError::InvalidConfig(
            "model_id contains invalid characters".to_owned(),
        ));
    }
    Ok(normalized)
}

/// Resolve and strictly validate the exact Google Gemini `GenerateContent` HTTP endpoint URL
/// (RFC-0001 R19).
///
/// Uses `model_override` unless it is `None` or the literal empty string, in which case it falls
/// back to `config.model`. Model values are validated before any normalization, so whitespace and
/// control characters fail closed. Parses both `config.api_base_url` and the assembled endpoint
/// URL with `url::Url` and fails closed on RPC action/path/query/fragment injection, embedded
/// userinfo, path traversal, or credential query parameters.
pub fn resolve_google_endpoint(
    config: &GoogleGeminiConfig,
    model_override: Option<&str>,
) -> Result<String, GoogleError> {
    let chosen_model = match model_override {
        None | Some("") => config.model.as_str(),
        Some(model) => model,
    };
    resolve_google_endpoint_for_model(config, chosen_model)
}

fn validate_complete_endpoint_query(parsed: &Url) -> Result<(), GoogleError> {
    match parsed.query() {
        None | Some("alt=sse") => Ok(()),
        Some(_) => Err(GoogleError::InvalidConfig(
            "complete Google Gemini endpoint URL query must be exactly `alt=sse`".to_owned(),
        )),
    }
}

fn resolve_google_endpoint_for_model(
    config: &GoogleGeminiConfig,
    model: &str,
) -> Result<String, GoogleError> {
    let (base_url, is_complete_endpoint) = parse_and_validate_api_base_url(&config.api_base_url)?;
    let normalized_model = validate_model_id(model)?;

    if is_complete_endpoint {
        return Ok(base_url.to_string());
    }

    let base_trimmed = config.api_base_url.trim().trim_end_matches('/');
    let action_suffix = if config.stream {
        ":streamGenerateContent?alt=sse"
    } else {
        ":generateContent"
    };
    let expected_action_path_suffix = if config.stream {
        ":streamGenerateContent"
    } else {
        ":generateContent"
    };

    let full = format!("{base_trimmed}/models/{normalized_model}{action_suffix}");
    let assembled = Url::parse(&full).map_err(|error| {
        GoogleError::InvalidConfig(format!(
            "failed to build Google Gemini endpoint URL: {error}"
        ))
    })?;

    validate_parsed_url_common(&assembled, "resolved Google Gemini endpoint URL")?;
    if assembled.origin() != base_url.origin() {
        return Err(GoogleError::InvalidConfig(
            "resolved Google Gemini endpoint URL changed origin".to_owned(),
        ));
    }
    let expected_path = format!(
        "{}/models/{normalized_model}{expected_action_path_suffix}",
        base_url.path().trim_end_matches('/')
    );
    if assembled.path() != expected_path {
        return Err(GoogleError::InvalidConfig(
            "resolved Google Gemini endpoint URL path did not match expected model endpoint"
                .to_owned(),
        ));
    }
    if config.stream {
        if assembled.query() != Some("alt=sse") {
            return Err(GoogleError::InvalidConfig(
                "resolved streaming Google Gemini endpoint URL contained unexpected query parameters"
                    .to_owned(),
            ));
        }
    } else if assembled.query().is_some() {
        return Err(GoogleError::InvalidConfig(
            "resolved non-streaming Google Gemini endpoint URL contained unexpected query parameters"
                .to_owned(),
        ));
    }

    Ok(assembled.to_string())
}

fn parse_and_validate_api_base_url(raw_base: &str) -> Result<(Url, bool), GoogleError> {
    let mut parsed = parse_and_validate_raw_url(raw_base, MAX_API_BASE_URL_LEN, "api_base_url")?;

    let is_complete_endpoint = is_complete_endpoint_path(parsed.path());
    if is_complete_endpoint {
        validate_complete_endpoint_path(parsed.path())?;
        validate_complete_endpoint_query(&parsed)?;
        let trimmed_path = parsed.path().trim_end_matches('/').to_owned();
        parsed.set_path(&trimmed_path);
    } else {
        reject_rpc_method_in_path(parsed.path(), "api_base_url")?;
        if parsed.query().is_some() {
            return Err(GoogleError::InvalidConfig(
                "api_base_url must NOT contain query parameters unless targeting a complete GenerateContent endpoint; use SecretHandleId"
                    .to_owned(),
            ));
        }
    }

    Ok((parsed, is_complete_endpoint))
}

/// Strictly validate a caller-owned Google `cachedContent` resource reference fail-closed
/// (`CS-34`, `CS-37`, `R19`).
///
/// Accepts opaque non-blank Google resource names such as `"cachedContents/abc123"` or
/// `"projects/demo/locations/us-central1/cachedContents/abc123"` up to
/// [`MAX_CACHED_CONTENT_NAME_LEN`] bytes, while rejecting blank strings, whitespace, control
/// characters, path traversal (`..`), backslashes, and query/fragment delimiters (`?`, `#`).
pub fn validate_cached_content_name(raw: &str) -> Result<&str, GoogleError> {
    if raw.len() > MAX_CACHED_CONTENT_NAME_LEN {
        return Err(GoogleError::InvalidConfig(format!(
            "cachedContent must be at most {MAX_CACHED_CONTENT_NAME_LEN} bytes"
        )));
    }
    if raw.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(GoogleError::InvalidConfig(
            "cachedContent must not contain control characters".to_owned(),
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(GoogleError::InvalidConfig(
            "cachedContent must not be blank".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_whitespace) {
        return Err(GoogleError::InvalidConfig(
            "cachedContent must not contain whitespace".to_owned(),
        ));
    }
    if trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
    {
        return Err(GoogleError::InvalidConfig(
            "cachedContent contains forbidden path traversal, query, or fragment characters"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

pub(crate) fn parse_and_validate_raw_url(
    raw_url: &str,
    max_len: usize,
    context: &str,
) -> Result<Url, GoogleError> {
    if raw_url.len() > max_len {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must be at most {max_len} bytes"
        )));
    }
    // The URL is not shown in errors, because it can contain a password or a key.
    if raw_url.bytes().any(|byte| byte.is_ascii_control()) {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must not contain control characters"
        )));
    }
    let raw = raw_url.trim();
    if raw.is_empty() {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must not be empty"
        )));
    }
    if raw.chars().any(char::is_whitespace) {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must not contain whitespace"
        )));
    }
    if !(raw.starts_with("https://") || raw.starts_with("http://")) {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must start with https:// or http://"
        )));
    }
    // Catches every parameter name that ends in `key`, such as `x-goog-api-key`, and keys in the
    // path. Percent-encoded names are checked after parsing.
    if raw.to_ascii_lowercase().contains("key=") {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must NOT embed raw API keys; use SecretHandleId"
        )));
    }

    reject_raw_url_structure_hazards(raw, context)?;

    let parsed = Url::parse(raw)
        .map_err(|error| GoogleError::InvalidConfig(format!("invalid {context}: {error}")))?;
    validate_parsed_url_common(&parsed, context)?;
    Ok(parsed)
}

fn reject_forbidden_model_patterns(normalized: &str) -> Result<(), GoogleError> {
    let lower = normalized.to_ascii_lowercase();
    if normalized.contains("..")
        || normalized.contains('/')
        || normalized.contains('\\')
        || normalized.contains(':')
        || normalized.contains('?')
        || normalized.contains('#')
        || normalized.contains('&')
        || normalized.contains('%')
        || normalized.bytes().any(|byte| byte == 0)
        || lower.contains("key=")
    {
        return Err(GoogleError::InvalidConfig(
            "model_id contains forbidden path, query, fragment, or RPC action characters"
                .to_owned(),
        ));
    }
    Ok(())
}

fn reject_raw_url_structure_hazards(raw: &str, context: &str) -> Result<(), GoogleError> {
    if let Some((_, after_scheme)) = raw.split_once("://") {
        let before_query_or_frag = after_scheme.split(['?', '#']).next().unwrap_or("");
        if before_query_or_frag.contains('\\') {
            return Err(GoogleError::InvalidConfig(format!(
                "{context} must not contain backslashes"
            )));
        }
        let (raw_authority, raw_path) = before_query_or_frag
            .split_once('/')
            .map_or((before_query_or_frag, ""), |(authority, path)| {
                (authority, path)
            });
        if raw_authority.contains('@') {
            return Err(GoogleError::InvalidConfig(format!(
                "{context} must not contain embedded userinfo (user:pass@host)"
            )));
        }
        if has_path_traversal(raw_path) {
            return Err(GoogleError::InvalidConfig(format!(
                "{context} path must not contain traversal segments"
            )));
        }
    }
    Ok(())
}

fn validate_parsed_url_common(url: &Url, context: &str) -> Result<(), GoogleError> {
    if !matches!(url.scheme(), "https" | "http") {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must start with https:// or http://"
        )));
    }
    if url.host_str().is_none() {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must include a valid host"
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must not contain embedded userinfo (user:pass@host)"
        )));
    }
    if url.fragment().is_some() {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} must not contain a fragment"
        )));
    }
    if has_path_traversal(url.path()) {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} path must not contain traversal segments"
        )));
    }
    reject_credential_query_params(url, context)?;
    Ok(())
}

fn has_path_traversal(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    path.split('/')
        .any(|segment| segment == ".." || segment == ".")
        || path.contains('\\')
        || lower.contains("%2e")
        || lower.contains("%2f")
        || lower.contains("%5c")
        || lower.contains("%00")
}

fn contains_rpc_method(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.contains(":streamgeneratecontent") || lower.contains(":generatecontent")
}

fn reject_rpc_method_in_path(path: &str, context: &str) -> Result<(), GoogleError> {
    if contains_rpc_method(path) {
        return Err(GoogleError::InvalidConfig(format!(
            "{context} path must not contain :streamGenerateContent or :generateContent outside the final endpoint segment"
        )));
    }
    Ok(())
}

fn is_complete_endpoint_path(path: &str) -> bool {
    let trimmed = path.trim_end_matches('/');
    trimmed.ends_with(":streamGenerateContent") || trimmed.ends_with(":generateContent")
}

fn validate_complete_endpoint_path(path: &str) -> Result<(), GoogleError> {
    let trimmed = path.trim_end_matches('/');
    let (prefix, last_segment) = trimmed
        .rsplit_once('/')
        .map_or(("", trimmed), |(prefix, last)| (prefix, last));
    let model_segment = last_segment
        .strip_suffix(":streamGenerateContent")
        .or_else(|| last_segment.strip_suffix(":generateContent"))
        .ok_or_else(|| {
            GoogleError::InvalidConfig(
                "complete Google Gemini endpoint URL must end with :streamGenerateContent or :generateContent"
                    .to_owned(),
            )
        })?;
    let _ = validate_model_id(model_segment)?;
    reject_rpc_method_in_path(prefix, "complete Google Gemini endpoint URL")?;
    Ok(())
}

fn reject_credential_query_params(url: &Url, context: &str) -> Result<(), GoogleError> {
    let Some(raw_query) = url.query() else {
        return Ok(());
    };
    for part in raw_query.split(';') {
        for (name, _) in url::form_urlencoded::parse(part.as_bytes()) {
            let lower = name.trim().to_ascii_lowercase();
            if is_credential_query_param(&lower) {
                return Err(GoogleError::InvalidConfig(format!(
                    "{context} must NOT embed credential query parameters; use SecretHandleId"
                )));
            }
        }
    }
    Ok(())
}

/// Matches every name that ends in `key` or `token`, such as `x-goog-api-key` and `oauth_token`,
/// because gateways choose their own prefix.
fn is_credential_query_param(lower_name: &str) -> bool {
    lower_name.ends_with("key") || lower_name.ends_with("token")
}
