//! [`GoogleGeminiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R13, R19, B4, B5).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    CacheRetention, CredentialScope, EffortPolicy, HttpBrokerRequest, LogicalCallId,
    ModelRequestOptions, ProjectionConstraints, ProviderEvent, ProviderRequestEnvelope,
    ProviderRequestPlan, ProviderTurnResult, ReplayMode, ServiceTier, ThinkingEffort,
};
use oms_provider_support::{
    ProjectionOutline, ResponseBody, estimate_plan_tokens, parse_error_json,
    retry::{
        EventGate, PendingTurnCommit, PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy,
        RetryableHttpOutcome, TokioRetrySleeper, TurnAckTracker, classify_http_response,
        classify_turn_completion, is_retryable_http_status, is_retryable_sdk_error,
        run_pre_delta_turn,
    },
    stream_heal::StreamHealConfig,
    thinking_loop::ThinkingLoopConfig,
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, EpochSnapshot, GoogleGeminiConfig, LogicalCallIdAllocator,
        PROVIDER_MODULE_ID, StaticEpochProvider, SystemClock, validate_resolved_endpoint_url,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedGenerateContentRequest, ImagePayloadResolver,
        effective_model, encode_generate_content_request_with_options,
    },
    error::{ERROR_FORMAT, GoogleError, is_google_context_overflow},
    parse::{
        GenerateContentStreamParser, GoogleStreamGuardsConfig, GoogleStreamHooks, ParseContext,
        StreamFinishError, parse_generate_content_body_with_gate,
    },
    quota::{
        GoogleQuotaFetcher, GoogleQuotaSnapshot, QuotaObserver, parse_google_quota_error_body,
        parse_google_rate_limit_headers,
    },
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
};

/// Additive per-turn options combining canonical [`ModelRequestOptions`] with Google-specific
/// overrides (`EffortPolicy`, `parent_effort`, `hide_thinking_summary`, `cachedContent`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GoogleTurnOptions {
    pub model_options: ModelRequestOptions,
    pub effort_policy: Option<EffortPolicy>,
    pub parent_effort: Option<ThinkingEffort>,
    pub hide_thinking_summary: Option<bool>,
    pub cached_content: Option<String>,
}

impl GoogleTurnOptions {
    /// Construct default [`GoogleTurnOptions`].
    pub const fn new() -> Self {
        Self {
            model_options: ModelRequestOptions::new(),
            effort_policy: None,
            parent_effort: None,
            hide_thinking_summary: None,
            cached_content: None,
        }
    }

    /// Wrap canonical [`ModelRequestOptions`].
    pub const fn from_model_options(model_options: ModelRequestOptions) -> Self {
        Self {
            model_options,
            effort_policy: None,
            parent_effort: None,
            hide_thinking_summary: None,
            cached_content: None,
        }
    }

    /// Set canonical [`ModelRequestOptions`].
    pub fn with_model_options(mut self, model_options: ModelRequestOptions) -> Self {
        self.model_options = model_options;
        self
    }

    /// Set a per-turn model-aware [`EffortPolicy`].
    pub const fn with_effort_policy(mut self, effort_policy: EffortPolicy) -> Self {
        self.effort_policy = Some(effort_policy);
        self
    }

    /// Shorthand for `.with_effort_policy(EffortPolicy::Persistent(effort))`.
    pub const fn with_thinking_effort(self, effort: ThinkingEffort) -> Self {
        self.with_effort_policy(EffortPolicy::Persistent(effort))
    }

    /// Set parent session [`ThinkingEffort`] used when `effort_policy` is [`EffortPolicy::Inherit`].
    pub const fn with_parent_effort(mut self, parent_effort: ThinkingEffort) -> Self {
        self.parent_effort = Some(parent_effort);
        self
    }

    /// Override `includeThoughts` summary visibility for this turn.
    pub const fn with_hide_thinking_summary(mut self, hide: bool) -> Self {
        self.hide_thinking_summary = Some(hide);
        self
    }

    /// Attach a per-turn caller-owned Google `cachedContent` resource reference.
    pub fn with_cached_content(mut self, cached_content: impl Into<String>) -> Self {
        self.cached_content = Some(cached_content.into());
        self
    }
}

/// Google Gemini `GenerateContent` API provider (OMS v2 Slot 1).
///
/// # Security Boundaries (RFC-0001 R19, B5)
/// - Holds ONLY an [`Arc<dyn HttpCredentialBroker>`] and an opaque [`oms_contracts::SecretHandleId`].
/// - NEVER holds, stores, inspects, or logs raw API keys or OAuth bearer tokens, and NEVER
///   places credentials in `?key=...` query strings.
/// - Delegates credential injection (`x-goog-api-key` or `authorization: Bearer `) to the
///   host broker with explicit [`oms_contracts::RedirectPolicy`] enforcement (default `DenyAll`).
/// - Performs bounded pre-delta transient HTTP and empty-completion retries ONLY before any
///   observable assistant output delta has been emitted (`R9`, `R13`).
/// - Wires [`oms_provider_support::thinking_loop::ThinkingLoopDetector`] and
///   [`oms_provider_support::stream_heal::StreamMarkupHealer`] on streamed/JSON responses and
///   passively captures rate-limit / quota snapshots for `oms usage` / `/usage`.
pub struct GoogleGeminiProvider {
    config: GoogleGeminiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
    stream_guards: GoogleStreamGuardsConfig,
    stream_hooks: GoogleStreamHooks,
    last_quota: Arc<Mutex<Option<GoogleQuotaSnapshot>>>,
    quota_observer: Option<QuotaObserver>,
}

impl GoogleGeminiProvider {
    /// Construct a validated [`GoogleGeminiProvider`] bound to the host
    /// [`HttpCredentialBroker`].
    pub fn new(
        config: GoogleGeminiConfig,
        http_broker: Arc<dyn HttpCredentialBroker>,
    ) -> Result<Self, GoogleError> {
        config.validate()?;
        Ok(Self {
            config,
            http_broker,
            epoch_provider: Arc::new(StaticEpochProvider::default()),
            clock: Arc::new(SystemClock),
            contribution_resolver: None,
            image_resolver: None,
            replay_store: Arc::new(InMemoryReplayPayloadStore::new()),
            logical_call_ids: LogicalCallIdAllocator::default(),
            stream_guards: GoogleStreamGuardsConfig::default(),
            stream_hooks: GoogleStreamHooks::default(),
            last_quota: Arc::new(Mutex::new(None)),
            quota_observer: None,
        })
    }

    /// Supply a live runtime [`EpochProvider`] stamped on every [`HttpBrokerRequest`].
    pub fn with_epoch_provider(mut self, epoch_provider: Arc<dyn EpochProvider>) -> Self {
        self.epoch_provider = epoch_provider;
        self
    }

    /// Supply a deterministic [`Clock`] (e.g., [`crate::FixedClock`] for tests).
    pub fn with_clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// Supply an optional [`ContributionResolver`] for frozen [`oms_contracts::InjectionReceipt`]s.
    pub fn with_contribution_resolver(mut self, resolver: Arc<dyn ContributionResolver>) -> Self {
        self.contribution_resolver = Some(resolver);
        self
    }

    /// Supply an [`ImagePayloadResolver`] for native Gemini `inlineData` multimodal image encoding.
    pub fn with_image_resolver(mut self, resolver: Arc<dyn ImagePayloadResolver>) -> Self {
        self.image_resolver = Some(resolver);
        self
    }

    /// Supply an explicit [`ReplayPayloadStore`] for verbatim `thoughtSignature` and correlation blobs.
    pub fn with_replay_store(mut self, store: Arc<dyn ReplayPayloadStore>) -> Self {
        self.replay_store = store;
        self
    }

    /// Override the bounded pre-delta [`RetryPolicy`] used for transient HTTP errors and benign
    /// empty completions.
    pub const fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.config.retry_policy = retry_policy;
        self
    }

    /// Configure a model-aware [`EffortPolicy`] on the provider.
    pub fn with_effort_policy(mut self, effort_policy: EffortPolicy) -> Self {
        self.config = self.config.with_effort_policy(effort_policy);
        self
    }

    /// Configure a pinned [`ThinkingEffort`] resolved model-aware on the provider.
    pub fn with_thinking_effort(mut self, effort: ThinkingEffort) -> Self {
        self.config = self.config.with_thinking_effort(effort);
        self
    }

    /// Configure default [`ServiceTier`] hint on the provider.
    pub const fn with_service_tier(mut self, service_tier: ServiceTier) -> Self {
        self.config.service_tier = service_tier;
        self
    }

    /// Configure default [`CacheRetention`] hint on the provider.
    pub const fn with_cache_retention(mut self, cache_retention: CacheRetention) -> Self {
        self.config.cache_retention = cache_retention;
        self
    }

    /// Configure [`GoogleStreamGuardsConfig`] controlling [`oms_provider_support::stream_heal::StreamMarkupHealer`]
    /// and [`oms_provider_support::thinking_loop::ThinkingLoopDetector`].
    pub const fn with_stream_guards(mut self, guards: GoogleStreamGuardsConfig) -> Self {
        self.stream_guards = guards;
        self
    }

    /// Override or disable [`StreamHealConfig`] on streamed responses.
    pub const fn with_stream_heal_config(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_guards.stream_heal = config;
        self
    }

    /// Override or disable [`ThinkingLoopConfig`] on streamed responses.
    pub const fn with_thinking_loop_config(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.stream_guards.thinking_loop = config;
        self
    }

    /// Attach diagnostic [`GoogleStreamHooks`] invoked on thinking loops, healed markup, and
    /// Harmony leakage.
    pub fn with_stream_hooks(mut self, hooks: GoogleStreamHooks) -> Self {
        self.stream_hooks = hooks;
        self
    }

    /// Subscribe a live [`QuotaObserver`] invoked whenever a response yields a rate-limit or
    /// quota snapshot.
    pub fn with_quota_observer(mut self, observer: QuotaObserver) -> Self {
        self.quota_observer = Some(observer);
        self
    }

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub const fn config(&self) -> &GoogleGeminiConfig {
        &self.config
    }

    /// Return the active [`GoogleStreamGuardsConfig`].
    pub const fn stream_guards(&self) -> GoogleStreamGuardsConfig {
        self.stream_guards
    }

    /// Access the provider's [`ReplayPayloadStore`] backing immutable `ReplayAttachment`s.
    pub const fn replay_store(&self) -> &Arc<dyn ReplayPayloadStore> {
        &self.replay_store
    }

    /// Return the most recent [`GoogleQuotaSnapshot`] passively captured from upstream HTTP
    /// response headers or `429 QuotaFailure` payloads, if any.
    pub fn last_quota_snapshot(&self) -> Option<GoogleQuotaSnapshot> {
        self.last_quota
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Construct a brokered [`GoogleQuotaFetcher`] bound to this provider's configuration,
    /// [`HttpCredentialBroker`], [`EpochProvider`], and [`Clock`] for active `oms usage` / `/usage`
    /// queries.
    pub fn quota_fetcher(&self) -> GoogleQuotaFetcher {
        GoogleQuotaFetcher::from_validated(
            self.config.clone(),
            Arc::clone(&self.http_broker),
            Arc::clone(&self.epoch_provider),
            Arc::clone(&self.clock),
        )
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Gemini `GenerateContent` request.
    ///
    /// Strictly passes [`GoogleGeminiConfig::secret_handle`] to the host broker using
    /// `x-goog-api-key` (or `authorization: Bearer `) with zero raw keys in headers or URL.
    pub fn build_http_request(
        &self,
        encoded: &EncodedGenerateContentRequest,
    ) -> Result<HttpBrokerRequest, GoogleError> {
        self.build_http_request_with_epochs(encoded, self.epoch_provider.current_epochs())
    }

    fn build_http_request_with_epochs(
        &self,
        encoded: &EncodedGenerateContentRequest,
        epochs: EpochSnapshot,
    ) -> Result<HttpBrokerRequest, GoogleError> {
        validate_resolved_endpoint_url(&encoded.endpoint_url)?;
        let mut headers = BTreeMap::new();
        headers.insert("content-type".to_owned(), "application/json".to_owned());
        headers.insert(
            "accept".to_owned(),
            if self.config.stream {
                "text/event-stream, application/json".to_owned()
            } else {
                "application/json".to_owned()
            },
        );

        Ok(HttpBrokerRequest {
            method: "POST".to_owned(),
            url: encoded.endpoint_url.clone(),
            headers,
            body: encoded.body_bytes.clone(),
            secret_handle: Some(self.config.secret_handle.clone()),
            credential_header: Some(self.config.auth_mode.credential_header().to_owned()),
            credential_prefix: self
                .config
                .auth_mode
                .credential_prefix()
                .map(ToOwned::to_owned),
            credential_scope: Some(CredentialScope {
                provider_instance: PROVIDER_MODULE_ID.to_owned(),
                account: self.config.account_affinity.clone(),
            }),
            redirect_policy: self.config.redirect_policy.clone(),
            timeout_ms: self.config.timeout_ms,
            lease_epoch: epochs.lease_epoch,
            policy_epoch: epochs.policy_epoch,
            capability_epoch: epochs.capability_epoch,
        })
    }

    /// Compute provider-specific [`ProjectionConstraints`] preserving atomic
    /// `(functionCall, functionResponse)` exchange groups, protected `thoughtSignature` spans,
    /// and warm prefix boundaries.
    pub fn compute_projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> ProjectionConstraints {
        let compat_key = self
            .config
            .compatibility_key_for_model(effective_model(&self.config, plan));
        let mut outline = ProjectionOutline::with_positional_results(&plan.messages);
        outline.protect_attachments(plan.replay_attachments.iter().filter(|att| {
            att.compatibility_key == compat_key && att.replay_mode == ReplayMode::SignedBlock
        }));
        outline.protect_signed_reasoning();
        outline.mark_exchange_ends();
        outline.into_constraints(
            &[
                "preserve_atomic_function_call_response_pairs",
                "preserve_canonical_function_response_order",
                "preserve_verbatim_thought_signatures",
                "reject_empty_function_names_and_colliding_explicit_ids",
                "isolate_safety_and_recitation_blocks_from_replay",
            ],
            estimate_plan_tokens(
                plan,
                self.config.system_instruction_override.as_deref(),
                true,
            ),
        )
    }

    /// Execute a streaming provider turn returning the strongly typed [`GoogleError`].
    pub async fn stream_turn_typed(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        self.stream_turn_with_google_options_typed(plan, GoogleTurnOptions::new(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with per-request [`ModelRequestOptions`] returning the
    /// strongly typed [`GoogleError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        self.stream_turn_with_google_options_typed(
            plan,
            GoogleTurnOptions::from_model_options(options),
            event_tx,
        )
        .await
    }

    /// Execute a streaming provider turn with [`GoogleTurnOptions`] (`ModelRequestOptions`,
    /// per-turn `EffortPolicy`, `parent_effort`, `hide_thinking_summary`, and `cachedContent`)
    /// returning the strongly typed [`GoogleError`].
    pub async fn stream_turn_with_google_options_typed(
        &self,
        plan: ProviderRequestPlan,
        turn_options: GoogleTurnOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        turn_options.model_options.validate()?;

        let mut encode_opts = EncodeOptions::new()
            .with_replay_store(self.replay_store.as_ref())
            .with_model_options(&turn_options.model_options);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }
        if let Some(policy) = turn_options.effort_policy {
            encode_opts = encode_opts.with_effort_policy(policy);
        }
        if let Some(parent) = turn_options.parent_effort {
            encode_opts = encode_opts.with_parent_effort(parent);
        }
        if let Some(hide) = turn_options.hide_thinking_summary {
            encode_opts = encode_opts.with_hide_thinking_summary(hide);
        }
        if let Some(ref cached) = turn_options.cached_content {
            encode_opts = encode_opts.with_cached_content(cached.as_str());
        }

        let encoded =
            encode_generate_content_request_with_options(&self.config, &plan, &encode_opts)?;
        // A retry must not run under an authorization that is newer than the turn.
        let epochs = self.epoch_provider.current_epochs();
        let turn_id = plan.turn_id;
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();
        let sleeper = TokioRetrySleeper;

        run_pre_delta_turn(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            &sleeper,
            &event_tx,
            |retry_err| match retry_err {
                PreDeltaRetryError::Attempt(error) => error,
                PreDeltaRetryError::Cancelled => {
                    if event_tx.is_closed() {
                        GoogleError::StreamReceiverClosed
                    } else {
                        GoogleError::Broker(SdkError::Cancelled(
                            "provider turn cancelled during pre-delta retry".to_owned(),
                        ))
                    }
                }
            },
            |_| GoogleError::StreamReceiverClosed,
            |_attempt_num, ack_tracker| {
                self.execute_single_attempt(&encoded, epochs, turn_id, &event_tx, ack_tracker)
            },
        )
        .await
    }

    async fn execute_single_attempt(
        &self,
        encoded: &EncodedGenerateContentRequest,
        epochs: EpochSnapshot,
        turn_id: oms_contracts::TurnId,
        event_tx: &mpsc::Sender<ProviderEvent>,
        ack_tracker: TurnAckTracker,
    ) -> PreDeltaAttemptOutcome<PendingTurnCommit, GoogleError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(GoogleError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request_with_epochs(encoded, epochs) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(response) => response,
            Err(error) => return classify_broker_error(error, false),
        };

        let now_unix_ms = self.clock.now_unix_ms();
        let status = response.status;
        if !(200..300).contains(&status) {
            let headers = response.headers.clone();
            let classification = classify_http_response(status, &headers, now_unix_ms);
            let body = ResponseBody::new(response);
            let error_body = body.read_error_body().await;
            if let Some(snapshot) = parse_google_quota_error_body(
                &error_body,
                &headers,
                self.config.account_affinity.clone(),
                now_unix_ms,
                status,
            ) {
                self.record_quota_snapshot(snapshot);
            }
            let (provider_code, body_excerpt) = ERROR_FORMAT.read_http_error(&error_body);
            // `x-should-retry` can mark any status as retryable, but the same prompt is too long
            // again.
            let context_overflow = is_google_context_overflow(status, &body_excerpt);
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } if !context_overflow => {
                    let effective_retry_after =
                        retry_after.or_else(|| parse_google_retry_delay(&error_body));
                    let error = GoogleError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
                        retryable: true,
                        retry_after: effective_retry_after,
                    };
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after: effective_retry_after,
                    }
                }
                RetryableHttpOutcome::Retryable { .. }
                | RetryableHttpOutcome::NonRetryable { .. }
                | RetryableHttpOutcome::Success => {
                    let error = GoogleError::HttpStatus {
                        status,
                        provider_code,
                        body_excerpt,
                        retryable: false,
                        retry_after: None,
                    };
                    PreDeltaAttemptOutcome::FatalError(error)
                }
            };
        }

        if let Some(snapshot) = parse_google_rate_limit_headers(
            &response.headers,
            self.config.account_affinity.clone(),
            now_unix_ms,
            Some(status),
        ) {
            self.record_quota_snapshot(snapshot);
        }

        let mut body = ResponseBody::new(response);
        let parse_ctx = ParseContext {
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            now_unix_ms,
        };

        let replay_store = Some(self.replay_store.as_ref());
        let is_sse = match body.is_sse().await {
            Ok(is_sse) => is_sse,
            Err(error) => return classify_broker_error(error, false),
        };

        let mut gate = EventGate::pre_delta_with_ack(event_tx, ack_tracker);
        let result = if is_sse {
            let mut parser = GenerateContentStreamParser::with_guards(
                self.stream_guards,
                self.stream_hooks.clone(),
            );
            loop {
                match body.next_chunk().await {
                    Ok(Some(chunk)) => {
                        match parser
                            .push_chunk_with_gate(
                                &chunk,
                                &parse_ctx,
                                &self.logical_call_ids,
                                &mut gate,
                            )
                            .await
                        {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(error) => {
                                return classify_parse_error(error, gate.emitted_any_delta());
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(error) => {
                        return classify_broker_error(error, gate.emitted_any_delta());
                    }
                }
            }
            match parser
                .finish_with_gate(&parse_ctx, &self.logical_call_ids, replay_store, &mut gate)
                .await
            {
                Ok(result) => result,
                Err(StreamFinishError::PrematureEof(error)) => {
                    return PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: gate.emitted_any_delta(),
                        retry_after: None,
                    };
                }
                Err(StreamFinishError::Fatal(error)) => {
                    return classify_parse_error(error, gate.emitted_any_delta());
                }
            }
        } else {
            let json = match body.read_to_end().await {
                Ok(json) => json,
                Err(error) => return classify_broker_error(error, false),
            };
            match parse_generate_content_body_with_gate(
                &json,
                &parse_ctx,
                &self.logical_call_ids,
                replay_store,
                self.stream_guards,
                self.stream_hooks.clone(),
                &mut gate,
            )
            .await
            {
                Ok(result) => result,
                Err(error) => return classify_parse_error(error, gate.emitted_any_delta()),
            }
        };

        classify_turn_completion(result, gate)
    }

    fn record_quota_snapshot(&self, snapshot: GoogleQuotaSnapshot) {
        if let Some(ref observer) = self.quota_observer {
            observer(&snapshot);
        }
        *self
            .last_quota
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(snapshot);
    }
}

fn classify_broker_error(
    error: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, GoogleError> {
    if is_retryable_sdk_error(&error) {
        let retry_after = match &error {
            SdkError::ProviderRejected { retry_after, .. } => *retry_after,
            _ => None,
        };
        PreDeltaAttemptOutcome::RetryableError {
            error: GoogleError::Broker(error),
            emitted_any_delta,
            retry_after,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(GoogleError::Broker(error))
    }
}

fn classify_parse_error(
    error: GoogleError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnCommit, GoogleError> {
    if !emitted_any_delta {
        if let GoogleError::ProviderResponseFailed {
            ref code,
            retry_after,
            ..
        } = error
        {
            if is_retryable_google_error_code(code.as_deref()) {
                return PreDeltaAttemptOutcome::RetryableError {
                    error,
                    emitted_any_delta: false,
                    retry_after,
                };
            }
        }
    }
    PreDeltaAttemptOutcome::FatalError(error)
}

pub(crate) fn is_retryable_google_error_code(code: Option<&str>) -> bool {
    let Some(raw) = code.map(str::trim).filter(|text| !text.is_empty()) else {
        return false;
    };
    if let Ok(status) = raw.parse::<u16>() {
        return is_retryable_http_status(status);
    }
    matches!(
        raw.to_ascii_uppercase().as_str(),
        "UNAVAILABLE" | "RESOURCE_EXHAUSTED" | "INTERNAL" | "DEADLINE_EXCEEDED" | "OVERLOADED"
    )
}

pub(crate) fn parse_google_retry_delay(body_bytes: &[u8]) -> Option<Duration> {
    parse_google_retry_delay_value(&parse_error_json(body_bytes)?)
}

pub(crate) fn parse_google_retry_delay_value(parsed: &serde_json::Value) -> Option<Duration> {
    let details = parsed.pointer("/error/details")?.as_array()?;
    for detail in details {
        let is_retry_info = detail
            .get("@type")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|ty| ty.ends_with("google.rpc.RetryInfo"));
        if !is_retry_info {
            continue;
        }
        if let Some(delay_str) = detail.get("retryDelay").and_then(serde_json::Value::as_str) {
            if let Some(delay) = parse_protobuf_duration_seconds(delay_str) {
                return Some(delay);
            }
        }
    }
    None
}

fn parse_protobuf_duration_seconds(raw: &str) -> Option<Duration> {
    let numeric = raw.trim().strip_suffix('s')?;
    if numeric.is_empty()
        || !numeric
            .bytes()
            .all(|byte| byte.is_ascii_digit() || byte == b'.')
    {
        return None;
    }
    Duration::try_from_secs_f64(numeric.parse().ok()?).ok()
}

#[async_trait]
impl Provider for GoogleGeminiProvider {
    fn provider_id(&self) -> &str {
        PROVIDER_MODULE_ID
    }

    async fn projection_constraints(
        &self,
        plan: &ProviderRequestPlan,
    ) -> Result<ProjectionConstraints, SdkError> {
        Ok(self.compute_projection_constraints(plan))
    }

    async fn stream_turn(
        &self,
        plan: ProviderRequestPlan,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_typed(plan, event_tx)
            .await
            .map_err(SdkError::from)
    }

    async fn stream_turn_with_options(
        &self,
        envelope: ProviderRequestEnvelope,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        envelope.validate()?;
        self.stream_turn_with_options_typed(envelope.plan, envelope.options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
