//! [`GoogleGeminiProvider`] implementing [`oms_sdk::Provider`] (OMS v2 Slot 1)
//! strictly over the brokered [`oms_sdk::HttpCredentialBroker`] boundary
//! (RFC-0001 §4.3, §4.4 Slot 1, R9–R11, R13, R19, B4, B5).

use std::{
    collections::BTreeMap,
    future::{Future, poll_fn},
    pin::pin,
    sync::Arc,
    task::Poll,
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    CredentialScope, HttpBrokerRequest, LogicalCallId, ModelRequestOptions, ProjectionConstraints,
    ProviderEvent, ProviderRequestPlan, ProviderTurnResult, ReplayMode,
};
use oms_provider_support::{
    ProjectionOutline, ResponseBody, estimate_plan_tokens,
    retry::{
        PreDeltaAttemptOutcome, PreDeltaRetryError, RetryPolicy, RetryableHttpOutcome,
        classify_http_response, evaluate_empty_completion_retry, execute_pre_delta_with_retry,
    },
};
use oms_sdk::{CancelSignal, HttpCredentialBroker, Provider, SdkError};
use tokio::sync::mpsc;

use crate::{
    config::{
        Clock, EpochProvider, GoogleGeminiConfig, LogicalCallIdAllocator, PROVIDER_MODULE_ID,
        StaticEpochProvider, SystemClock, validate_resolved_endpoint_url,
    },
    encode::{
        ContributionResolver, EncodeOptions, EncodedGenerateContentRequest, ImagePayloadResolver,
        effective_model, encode_generate_content_request_with_options,
    },
    error::{ERROR_FORMAT, GoogleError},
    parse::{
        GenerateContentStreamParser, ParseContext, PendingTurnFinalization,
        parse_generate_content_body_pending,
    },
    replay::{InMemoryReplayPayloadStore, ReplayPayloadStore},
};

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
pub struct GoogleGeminiProvider {
    config: GoogleGeminiConfig,
    http_broker: Arc<dyn HttpCredentialBroker>,
    epoch_provider: Arc<dyn EpochProvider>,
    clock: Arc<dyn Clock>,
    contribution_resolver: Option<Arc<dyn ContributionResolver>>,
    image_resolver: Option<Arc<dyn ImagePayloadResolver>>,
    replay_store: Arc<dyn ReplayPayloadStore>,
    logical_call_ids: LogicalCallIdAllocator,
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

    /// Start internal [`LogicalCallId`] allocation from a specific checked ID (e.g., on resume).
    pub fn with_initial_logical_call_id(mut self, first_id: LogicalCallId) -> Self {
        self.logical_call_ids = LogicalCallIdAllocator::new(first_id);
        self
    }

    /// Borrow the provider's immutable configuration.
    pub fn config(&self) -> &GoogleGeminiConfig {
        &self.config
    }

    /// Access the provider's [`ReplayPayloadStore`] backing immutable `ReplayAttachment`s.
    pub fn replay_store(&self) -> &Arc<dyn ReplayPayloadStore> {
        &self.replay_store
    }

    /// Build the brokered [`HttpBrokerRequest`] for an encoded Gemini `GenerateContent` request.
    ///
    /// Strictly passes [`GoogleGeminiConfig::secret_handle`] to the host broker using
    /// `x-goog-api-key` (or `authorization: Bearer `) with zero raw keys in headers or URL.
    pub fn build_http_request(
        &self,
        encoded: &EncodedGenerateContentRequest,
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

        let epochs = self.epoch_provider.current_epochs();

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
        self.stream_turn_with_options_typed(plan, ModelRequestOptions::default(), event_tx)
            .await
    }

    /// Execute a streaming provider turn with Wave 0 [`ModelRequestOptions`] returning the
    /// strongly typed [`GoogleError`].
    pub async fn stream_turn_with_options_typed(
        &self,
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, GoogleError> {
        options.validate()?;

        let mut encode_opts = EncodeOptions::new()
            .with_replay_store(self.replay_store.as_ref())
            .with_model_options(&options);
        if let Some(ref resolver) = self.contribution_resolver {
            encode_opts = encode_opts.with_contribution_resolver(resolver.as_ref());
        }
        if let Some(ref resolver) = self.image_resolver {
            encode_opts = encode_opts.with_image_resolver(resolver.as_ref());
        }

        let encoded =
            encode_generate_content_request_with_options(&self.config, &plan, &encode_opts)?;
        let turn_id = plan.turn_id;
        let retry_policy = self.config.retry_policy;
        let cancel = CancelSignal::never();

        let outcome = execute_pre_delta_with_retry(
            &retry_policy,
            &cancel,
            self.clock.as_ref(),
            |delay| sleep_until_delay_or_closed(delay, &event_tx),
            |_attempt_num| self.execute_single_attempt(&encoded, turn_id, &retry_policy, &event_tx),
        )
        .await;

        match outcome {
            Ok(pending) => pending.commit(&event_tx).await,
            Err(PreDeltaRetryError::Attempt(error)) => Err(error),
            Err(PreDeltaRetryError::Cancelled) => {
                if event_tx.is_closed() {
                    Err(GoogleError::StreamReceiverClosed)
                } else {
                    Err(GoogleError::Broker(SdkError::Cancelled(
                        "provider turn cancelled during pre-delta retry".to_owned(),
                    )))
                }
            }
        }
    }

    async fn execute_single_attempt(
        &self,
        encoded: &EncodedGenerateContentRequest,
        turn_id: oms_contracts::TurnId,
        retry_policy: &RetryPolicy,
        event_tx: &mpsc::Sender<ProviderEvent>,
    ) -> PreDeltaAttemptOutcome<PendingTurnFinalization, GoogleError> {
        if event_tx.is_closed() {
            return PreDeltaAttemptOutcome::FatalError(GoogleError::StreamReceiverClosed);
        }

        let http_req = match self.build_http_request(encoded) {
            Ok(req) => req,
            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
        };

        let response = match self.http_broker.execute_http_stream(http_req).await {
            Ok(response) => response,
            Err(error) => return classify_broker_error(error, false),
        };

        let status = response.status;
        if !(200..300).contains(&status) {
            let classification = classify_http_response(
                status,
                &response.headers,
                self.clock.now_unix_ms(),
                retry_policy,
            );
            let body = ResponseBody::new(response);
            let (provider_code, body_excerpt) =
                ERROR_FORMAT.read_http_error(&body.read_error_body().await);
            let error = GoogleError::HttpStatus {
                status,
                provider_code,
                body_excerpt,
            };
            return match classification {
                RetryableHttpOutcome::Retryable { retry_after, .. } => {
                    PreDeltaAttemptOutcome::RetryableError {
                        error,
                        emitted_any_delta: false,
                        retry_after,
                    }
                }
                RetryableHttpOutcome::NonRetryable { .. } | RetryableHttpOutcome::Success => {
                    PreDeltaAttemptOutcome::FatalError(error)
                }
            };
        }

        let mut body = ResponseBody::new(response);
        let parse_ctx = ParseContext {
            turn_id,
            covered_entries: encoded.covered_entries.clone(),
            base_projection_digest: encoded.next_projection_digest.clone(),
            compatibility_key: encoded.compatibility_key.clone(),
            now_unix_ms: self.clock.now_unix_ms(),
        };

        let replay_store = Some(self.replay_store.as_ref());
        let is_sse = match body.is_sse().await {
            Ok(is_sse) => is_sse,
            Err(error) => return classify_broker_error(error, false),
        };

        let pending = if is_sse {
            let mut parser = GenerateContentStreamParser::default();
            loop {
                match body.next_chunk().await {
                    Ok(Some(chunk)) => {
                        match parser
                            .push_chunk(&chunk, &parse_ctx, &self.logical_call_ids, event_tx)
                            .await
                        {
                            Ok(true) => break,
                            Ok(false) => {}
                            Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
                        }
                    }
                    Ok(None) => break,
                    Err(error) => {
                        return classify_broker_error(error, parser.emitted_any_delta());
                    }
                }
            }
            match parser
                .finish_pending(&parse_ctx, &self.logical_call_ids, replay_store, event_tx)
                .await
            {
                Ok(pending) => pending,
                Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
            }
        } else {
            let json = match body.read_to_end().await {
                Ok(json) => json,
                Err(error) => return classify_broker_error(error, false),
            };
            match parse_generate_content_body_pending(
                &json,
                &parse_ctx,
                &self.logical_call_ids,
                replay_store,
                event_tx,
            )
            .await
            {
                Ok(pending) => pending,
                Err(error) => return PreDeltaAttemptOutcome::FatalError(error),
            }
        };

        let empty_decision = evaluate_empty_completion_retry(
            &pending.result,
            pending.emitted_any_delta,
            0,
            Duration::ZERO,
            retry_policy,
            0.0,
        );
        if empty_decision.should_retry() {
            PreDeltaAttemptOutcome::EmptyCompletion {
                emitted_any_delta: pending.emitted_any_delta,
                result: pending,
            }
        } else {
            PreDeltaAttemptOutcome::Completed(pending)
        }
    }
}

fn classify_broker_error(
    error: SdkError,
    emitted_any_delta: bool,
) -> PreDeltaAttemptOutcome<PendingTurnFinalization, GoogleError> {
    if matches!(error, SdkError::TimedOut(_) | SdkError::ConnectionLost(_)) {
        PreDeltaAttemptOutcome::RetryableError {
            error: GoogleError::Broker(error),
            emitted_any_delta,
            retry_after: None,
        }
    } else {
        PreDeltaAttemptOutcome::FatalError(GoogleError::Broker(error))
    }
}

async fn sleep_until_delay_or_closed(delay: Duration, event_tx: &mpsc::Sender<ProviderEvent>) {
    if event_tx.is_closed() {
        return;
    }
    let mut sleep_fut = pin!(tokio::time::sleep(delay));
    let mut closed_fut = pin!(event_tx.closed());
    poll_fn(|context| {
        if closed_fut.as_mut().poll(context).is_ready() {
            return Poll::Ready(());
        }
        if sleep_fut.as_mut().poll(context).is_ready() {
            return Poll::Ready(());
        }
        Poll::Pending
    })
    .await;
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
        plan: ProviderRequestPlan,
        options: ModelRequestOptions,
        event_tx: mpsc::Sender<ProviderEvent>,
    ) -> Result<ProviderTurnResult, SdkError> {
        self.stream_turn_with_options_typed(plan, options, event_tx)
            .await
            .map_err(SdkError::from)
    }
}
