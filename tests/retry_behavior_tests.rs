//! Regression tests for `oms-provider-google` pre-delta retry behavior:
//! - Pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`,
//!   `Retry-After`, `google.rpc.RetryInfo`), in-band transient errors (including fractional
//!   `RetryInfo`), premature EOF, and `TimedOut`
//! - Immediate first `RequestAcknowledged` delivery and strict non-retry post-delta (`R9`, `R13`)
//! - Safe empty-completion retry via `is_benign_empty_completion`
//! - End-to-end verification against a local mock HTTP/1.1 server

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    CapabilityEpoch, ContentBlock, ContentDigest, HttpBrokerRequest, HttpBrokerResponse,
    LeaseEpoch, MessageRole, ModelRequestOptions, PolicyEpoch, ProviderAccountAffinity,
    ProviderEvent, ProviderFinishReason, ProviderRequestEnvelope, ProviderRequestPlan,
    RedirectPolicy, RunId, SamplingParams, SecretHandleId, ServiceTier, SessionId, TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EpochProvider, EpochSnapshot, FixedClock,
    GoogleError, GoogleGeminiConfig, GoogleGeminiProvider, GoogleThinkingConfig,
    GoogleThinkingLevel, InMemoryImagePayloadResolver, RetryPolicy, default_google_retry_policy,
};
use oms_provider_support::media::encode_base64;
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{Notify, mpsc},
};
use url::Url;

type StreamChunk = Result<Vec<u8>, SdkError>;

struct QueuedHttpBroker {
    captured: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
    on_request: Arc<Notify>,
}

impl QueuedHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
            on_request: Arc::new(Notify::new()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured.lock().unwrap().clone()
    }

    fn request_notified(&self) -> Arc<Notify> {
        self.on_request.clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured.lock().unwrap().push(req);
        self.on_request.notify_one();
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("QueuedHttpBroker ran out of queued responses")
    }
}

struct EpochAdvancingBroker {
    captured: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
    epochs: Arc<AtomicEpochProvider>,
}

impl EpochAdvancingBroker {
    fn new(
        responses: Vec<Result<HttpBrokerResponse, SdkError>>,
        epochs: Arc<AtomicEpochProvider>,
    ) -> Self {
        Self {
            captured: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
            epochs,
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for EpochAdvancingBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured.lock().unwrap().push(req);
        let current = self.epochs.current_epochs();
        self.epochs.set(EpochSnapshot {
            lease_epoch: LeaseEpoch::new(current.lease_epoch.as_u64() + 1),
            policy_epoch: current.policy_epoch,
            capability_epoch: current.capability_epoch,
        });
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("EpochAdvancingBroker ran out of queued responses")
    }
}

struct QueuedStreamBroker {
    captured: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<Result<HttpBrokerStreamResponse, SdkError>>>,
}

impl QueuedStreamBroker {
    fn new(responses: Vec<Result<HttpBrokerStreamResponse, SdkError>>) -> Self {
        Self {
            captured: Mutex::new(Vec::new()),
            responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for QueuedStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "stream broker only supports execute_http_stream".to_owned(),
        ))
    }

    async fn execute_http_stream(
        &self,
        req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        self.captured.lock().unwrap().push(req);
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("QueuedStreamBroker ran out of queued stream responses")
    }
}

fn stream_response(
    status: u16,
    content_type: &str,
    chunks: Vec<StreamChunk>,
) -> HttpBrokerStreamResponse {
    let (tx, rx) = mpsc::channel(chunks.len().max(1));
    for chunk in chunks {
        tx.try_send(chunk).unwrap();
    }
    HttpBrokerStreamResponse {
        status,
        headers: BTreeMap::from([("content-type".to_owned(), content_type.to_owned())]),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
        chunks: rx,
    }
}

fn default_config() -> GoogleGeminiConfig {
    GoogleGeminiConfig::new(
        DEFAULT_GOOGLE_API_BASE_URL,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-google-retry").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    )
    .with_max_output_tokens(4096)
    .with_thinking(GoogleThinkingConfig::with_level(GoogleThinkingLevel::High))
}

#[test]
fn incomplete_stream_maps_to_connection_lost_for_runtime_fallback() {
    let error = SdkError::from(GoogleError::IncompleteStream(
        "EOF before finishReason".to_owned(),
    ));
    assert!(matches!(error, SdkError::ConnectionLost(_)));
}

fn user_message(entry_id: u64, content: Vec<ContentBlock>) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id: None,
        turn_id: TurnId::new(1),
        role: MessageRole::User,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn sample_plan(messages: Vec<CanonicalMessage>) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: "gemini-2.5-pro".to_owned(),
        messages,
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-google-options-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"google-options-plan"),
    }
}

fn simple_user_plan() -> ProviderRequestPlan {
    sample_plan(vec![user_message(
        1,
        vec![ContentBlock::Text {
            text: "Hello Gemini".to_owned(),
        }],
    )])
}

fn sse_ok_text(response_id: &str, text: &str) -> HttpBrokerResponse {
    let body = format!(
        "data: {{\"responseId\":\"{response_id}\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"{text}\"}}]}},\"finishReason\":\"STOP\"}}],\"usageMetadata\":{{\"promptTokenCount\":20,\"candidatesTokenCount\":5,\"totalTokenCount\":25}}}}\n\n"
    );
    HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: body.into_bytes(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    }
}

fn sse_empty_stop(response_id: &str, output_tokens: u64) -> HttpBrokerResponse {
    let body = format!(
        "data: {{\"responseId\":\"{response_id}\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[]}},\"finishReason\":\"STOP\"}}],\"usageMetadata\":{{\"promptTokenCount\":20,\"candidatesTokenCount\":{output_tokens},\"totalTokenCount\":{}}}}}\n\n",
        20 + output_tokens
    );
    HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: body.into_bytes(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    }
}

fn http_error_response(
    status: u16,
    headers: BTreeMap<String, String>,
    code: &str,
    message: &str,
) -> HttpBrokerResponse {
    let body = json!({
        "error": {
            "code": status,
            "status": code,
            "message": message,
        }
    });
    HttpBrokerResponse {
        status,
        headers,
        body: serde_json::to_vec(&body).unwrap(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

// ============================================================================
// 1. Pre-Delta Transient HTTP Retries (429 / 529 / 503 + Retry-After) & Guards
// ============================================================================

#[tokio::test(start_paused = true)]
async fn pre_delta_transient_http_statuses_retry_with_retry_after_and_preserve_broker_policy() {
    // 2026-01-01T00:00:00Z in Unix ms: 1_767_225_600_000.
    // IMF-fixdate 2 seconds ahead: "Thu, 01 Jan 2026 00:00:02 GMT".
    let clock = Arc::new(FixedClock::new(1_767_225_600_000));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(10),
        policy_epoch: PolicyEpoch::new(3),
        capability_epoch: CapabilityEpoch::new(7),
    }));

    let broker = Arc::new(EpochAdvancingBroker::new(
        vec![
            Ok(http_error_response(
                429,
                BTreeMap::from([("Retry-After".to_owned(), "3".to_owned())]),
                "RESOURCE_EXHAUSTED",
                "Rate limit reached",
            )),
            Ok(http_error_response(
                529,
                BTreeMap::from([("retry-after-ms".to_owned(), "1200".to_owned())]),
                "OVERLOADED",
                "Backend overloaded",
            )),
            Ok(http_error_response(
                503,
                BTreeMap::from([(
                    "Retry-After".to_owned(),
                    "Thu, 01 Jan 2026 00:00:02 GMT".to_owned(),
                )]),
                "UNAVAILABLE",
                "Temporarily unavailable",
            )),
            Ok(sse_ok_text("gem_recovered", "Recovered after retries.")),
        ],
        epochs,
    ));

    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(200))
        .with_max_delay(Duration::from_secs(10))
        .with_max_total_wait(Duration::from_secs(30));

    let provider =
        GoogleGeminiProvider::new(default_config().with_retry_policy(policy), broker.clone())
            .unwrap()
            .with_clock(clock)
            .with_epoch_provider(broker.epochs.clone());

    let started = tokio::time::Instant::now();
    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn(simple_user_plan(), tx)
        .await
        .expect("429 -> 529 -> 503 -> 200 MUST succeed within retry budget");
    let elapsed = started.elapsed();
    let events = drain_events(rx).await;

    assert_eq!(result.response_id.as_deref(), Some("gem_recovered"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Recovered after retries.".to_owned(),
        }]
    );

    // Total wait must honor 3000ms (429 Retry-After) + 1200ms (529 retry-after-ms) + 2000ms (503 IMF-fixdate).
    assert!(
        elapsed >= Duration::from_millis(6_200),
        "expected >= 6200ms Retry-After backoff, observed {elapsed:?}"
    );

    // Every retry kept the brokered credentials, DenyAll redirects, and the epochs of the turn,
    // although the lease was replaced during each attempt.
    let captured = broker.captured();
    assert_eq!(captured.len(), 4);
    for req in &captured {
        assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(
            req.secret_handle.as_ref().map(SecretHandleId::as_str),
            Some("google-api-key")
        );
        assert_eq!(req.credential_header.as_deref(), Some("x-goog-api-key"));
        assert_eq!(req.credential_prefix, None);
        assert!(!req.url.contains("key="));
        assert!(!req.headers.contains_key("x-goog-api-key"));
        assert_eq!(req.lease_epoch, LeaseEpoch::new(10));
    }

    // Downstream received clean single turn lifecycle with zero duplicate ack/completed events.
    let ack_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
        .count();
    let completed_count = events
        .iter()
        .filter(|event| matches!(event, ProviderEvent::Completed(_)))
        .count();
    assert_eq!(ack_count, 1);
    assert_eq!(completed_count, 1);
}

#[tokio::test(start_paused = true)]
async fn a_too_long_prompt_is_not_retried_even_when_a_header_asks_for_it() {
    let overflow = http_error_response(
        400,
        BTreeMap::from([("x-should-retry".to_owned(), "true".to_owned())]),
        "INVALID_ARGUMENT",
        "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
    );
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(overflow),
        Ok(sse_ok_text("gem_should_never_run", "unreachable")),
    ]));
    let policy = RetryPolicy::default().with_max_attempts(2);
    let provider =
        GoogleGeminiProvider::new(default_config().with_retry_policy(policy), broker.clone())
            .unwrap();

    let (tx, _rx) = mpsc::channel(8);
    let error = provider
        .stream_turn(simple_user_plan(), tx)
        .await
        .unwrap_err();
    assert!(
        matches!(
            error,
            SdkError::ProviderRejected {
                status: 400,
                retryable: false,
                context_overflow: true,
                ..
            }
        ),
        "{error:?}"
    );
    assert_eq!(broker.captured().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn pre_delta_retry_covers_all_shared_transient_status_codes_and_stops_on_non_retryable() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(2)
        .with_base_delay(Duration::from_millis(50))
        .with_max_delay(Duration::from_secs(1));

    // All shared transient HTTP status codes retry cleanly pre-delta.
    for status in [408u16, 424, 429, 500, 502, 503, 504, 529] {
        let broker = Arc::new(QueuedHttpBroker::new(vec![
            Ok(http_error_response(
                status,
                BTreeMap::new(),
                "TRANSIENT",
                "temporary upstream error",
            )),
            Ok(sse_ok_text("gem_ok", "ok")),
        ]));
        let provider = GoogleGeminiProvider::new(
            default_config().with_retry_policy(fast_policy),
            broker.clone(),
        )
        .unwrap();

        let (tx, _rx) = mpsc::channel(16);
        let result = provider
            .stream_turn(simple_user_plan(), tx)
            .await
            .unwrap_or_else(|err| panic!("transient HTTP {status} must retry and succeed: {err}"));
        assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
        assert_eq!(
            broker.captured().len(),
            2,
            "expected 2 attempts for HTTP {status}"
        );
    }

    // Terminal 4xx statuses, x-should-retry: false, and zero-quota 429 MUST NOT retry.
    let non_retryable_cases: Vec<(u16, BTreeMap<String, String>)> = vec![
        (400, BTreeMap::new()),
        (401, BTreeMap::new()),
        (403, BTreeMap::new()),
        (404, BTreeMap::new()),
        (422, BTreeMap::new()),
        (
            503,
            BTreeMap::from([("x-should-retry".to_owned(), "false".to_owned())]),
        ),
        (
            429,
            BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "0".to_owned()),
                ("retry-after".to_owned(), "1".to_owned()),
            ]),
        ),
    ];

    for (status, headers) in non_retryable_cases {
        let broker = Arc::new(QueuedHttpBroker::new(vec![
            Ok(http_error_response(
                status,
                headers,
                "TERMINAL",
                "do not retry",
            )),
            Ok(sse_ok_text("gem_never", "should not be reached")),
        ]));
        let provider = GoogleGeminiProvider::new(
            default_config().with_retry_policy(fast_policy),
            broker.clone(),
        )
        .unwrap();

        let (tx, _rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(simple_user_plan(), tx)
            .await
            .expect_err("non-retryable HTTP response must fail immediately");
        assert!(
            matches!(err, GoogleError::HttpStatus { status: observed, .. } if observed == status),
            "expected HttpStatus({status}), got {err:?}"
        );
        assert_eq!(
            broker.captured().len(),
            1,
            "non-retryable status {status} must not issue a second attempt"
        );
    }

    // Broker security denials and stale epochs MUST NOT retry.
    for fatal_broker_err in [
        SdkError::CapabilityDenied("origin denied".to_owned()),
        SdkError::StaleEpoch("lease revoked".to_owned()),
    ] {
        let broker = Arc::new(QueuedHttpBroker::new(vec![
            Err(fatal_broker_err.clone()),
            Ok(sse_ok_text("gem_never", "should not be reached")),
        ]));
        let provider = GoogleGeminiProvider::new(
            default_config().with_retry_policy(fast_policy),
            broker.clone(),
        )
        .unwrap();

        let (tx, _rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(simple_user_plan(), tx)
            .await
            .expect_err("security/epoch broker error must fail immediately");
        assert_eq!(err, GoogleError::Broker(fatal_broker_err));
        assert_eq!(broker.captured().len(), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn retry_budget_exhaustion_and_no_retry_policy_surface_typed_http_error() {
    let default_cfg = default_config();
    assert_eq!(default_cfg.retry_policy, default_google_retry_policy());
    let roundtripped: GoogleGeminiConfig =
        serde_json::from_str(&serde_json::to_string(&default_cfg).unwrap()).unwrap();
    assert_eq!(roundtripped.retry_policy, default_google_retry_policy());
    // Legacy config JSON omitting `retry_policy` must default cleanly to default_google_retry_policy().
    let mut legacy_json = serde_json::to_value(&default_cfg).unwrap();
    legacy_json.as_object_mut().unwrap().remove("retry_policy");
    let legacy_decoded: GoogleGeminiConfig = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(legacy_decoded.retry_policy, default_google_retry_policy());

    let bounded_policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(50))
        .with_max_delay(Duration::from_secs(1));

    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(http_error_response(
            529,
            BTreeMap::new(),
            "OVERLOADED",
            "try 1",
        )),
        Ok(http_error_response(
            529,
            BTreeMap::new(),
            "OVERLOADED",
            "try 2",
        )),
        Ok(http_error_response(
            529,
            BTreeMap::new(),
            "OVERLOADED",
            "try 3",
        )),
    ]));
    let provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(bounded_policy),
        broker.clone(),
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("exhausted 529 retries must return HttpStatus");
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        GoogleError::HttpStatus {
            status: 529,
            provider_code: Some(ref code),
            ..
        } if code == "OVERLOADED"
    ));
    assert_eq!(broker.captured().len(), 3);
    assert_eq!(events, [] as [ProviderEvent; 0]);

    // RetryPolicy::no_retry() disables retries completely.
    let single_broker = Arc::new(QueuedHttpBroker::new(vec![Ok(http_error_response(
        429,
        BTreeMap::from([("Retry-After".to_owned(), "1".to_owned())]),
        "RESOURCE_EXHAUSTED",
        "rate limited",
    ))]));
    let single_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        single_broker.clone(),
    )
    .unwrap();
    let (tx_single, _rx_single) = mpsc::channel(8);
    let single_err = single_provider
        .stream_turn_typed(simple_user_plan(), tx_single)
        .await
        .expect_err("no_retry policy must fail after first 429");
    assert!(matches!(
        single_err,
        GoogleError::HttpStatus { status: 429, .. }
    ));
    assert_eq!(single_broker.captured().len(), 1);
}

#[tokio::test]
async fn dropping_event_receiver_during_retry_backoff_cancels_without_retrying() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(http_error_response(
            429,
            BTreeMap::from([("Retry-After".to_owned(), "30".to_owned())]),
            "RESOURCE_EXHAUSTED",
            "long backoff",
        )),
        Ok(sse_ok_text("gem_never", "must not run after receiver drop")),
    ]));
    let policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_secs(10))
        .with_max_delay(Duration::from_secs(30))
        .with_max_total_wait(Duration::from_secs(60));
    let provider = Arc::new(
        GoogleGeminiProvider::new(default_config().with_retry_policy(policy), broker.clone())
            .unwrap(),
    );

    let (tx, rx) = mpsc::channel(8);
    let notified = broker.request_notified();
    let provider_clone = provider.clone();
    let handle = tokio::spawn(async move {
        provider_clone
            .stream_turn_typed(simple_user_plan(), tx)
            .await
    });

    // Wait deterministically until attempt 1 hits the broker and enters the 30s Retry-After sleep.
    notified.notified().await;
    tokio::task::yield_now().await;
    drop(rx);

    let err = tokio::time::timeout(Duration::from_secs(2), handle)
        .await
        .expect("receiver drop must wake retry sleep immediately instead of waiting 30s")
        .unwrap()
        .expect_err("dropped receiver must fail with StreamReceiverClosed");
    assert_eq!(err, GoogleError::StreamReceiverClosed);
    assert_eq!(broker.captured().len(), 1);
}

// ============================================================================
// 2. Non-Retry Once Any Assistant Delta Is Emitted (R9, R13)
// ============================================================================

#[tokio::test(start_paused = true)]
async fn mid_stream_failure_after_assistant_delta_never_retries() {
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_base_delay(Duration::from_millis(10));

    // Positive control: a retryable disconnect BEFORE any delta (only an SSE keepalive comment)
    // DOES retry cleanly and recovers without duplicate events.
    let pre_delta_broker = Arc::new(QueuedStreamBroker::new(vec![
        Ok(stream_response(
            200,
            "text/event-stream",
            vec![
                Ok(b": keepalive\n\n".to_vec()),
                Err(SdkError::connection_lost("eof before first delta")),
            ],
        )),
        Ok(stream_response(
            200,
            "text/event-stream",
            vec![Ok(
                b"data: {\"responseId\":\"gem_after_drop\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Clean recovery\"}]},\"finishReason\":\"STOP\"}]}\n\n"
                    .to_vec(),
            )],
        )),
    ]));
    let pre_delta_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(policy),
        pre_delta_broker.clone(),
    )
    .unwrap();
    let (tx_pre, rx_pre) = mpsc::channel(16);
    let pre_result = pre_delta_provider
        .stream_turn(simple_user_plan(), tx_pre)
        .await
        .expect("pre-delta connection drop must retry and recover");
    let pre_events = drain_events(rx_pre).await;
    assert_eq!(pre_delta_broker.captured().len(), 2);
    assert_eq!(
        pre_result.assistant_content,
        vec![ContentBlock::Text {
            text: "Clean recovery".to_owned(),
        }]
    );
    assert_eq!(
        pre_events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );

    // Negative cases: once TextDelta, ReasoningDelta, or ToolCallArgumentsDelta has been emitted,
    // a subsequent retryable transport error MUST NOT trigger a second attempt.
    let delta_frames = [
        (
            "text_delta",
            b"data: {\"responseId\":\"gem_mid_text\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Partial output\"}]}}]}\n\n"
                .as_slice(),
            SdkError::connection_lost("tcp reset mid-text"),
        ),
        (
            "reasoning_delta",
            b"data: {\"responseId\":\"gem_mid_thought\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"Thinking step\"}]}}]}\n\n"
                .as_slice(),
            SdkError::TimedOut("read timeout mid-thought".to_owned()),
        ),
        (
            "tool_args_delta",
            b"data: {\"responseId\":\"gem_mid_tool\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"fc_1\",\"name\":\"read_file\",\"args\":{\"path\":\"lib.rs\"}}}]}}]}\n\n"
                .as_slice(),
            SdkError::connection_lost("tcp reset mid-tool-call"),
        ),
    ];

    for (label, delta_chunk, transport_err) in delta_frames {
        let broker = Arc::new(QueuedStreamBroker::new(vec![
            Ok(stream_response(
                200,
                "text/event-stream",
                vec![Ok(delta_chunk.to_vec()), Err(transport_err.clone())],
            )),
            Ok(stream_response(
                200,
                "text/event-stream",
                vec![Ok(
                    b"data: {\"responseId\":\"gem_must_not_run\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Duplicate\"}]}}]}\n\n"
                        .to_vec(),
                )],
            )),
        ]));
        let provider =
            GoogleGeminiProvider::new(default_config().with_retry_policy(policy), broker.clone())
                .unwrap();

        let (tx, rx) = mpsc::channel(16);
        let err = provider
            .stream_turn_typed(simple_user_plan(), tx)
            .await
            .expect_err("mid-stream failure after delta must fail without retrying");
        let events = drain_events(rx).await;

        assert_eq!(err, GoogleError::Broker(transport_err), "case={label}");
        assert_eq!(
            broker.captured().len(),
            1,
            "case={label} MUST NOT retry after delta was emitted"
        );
        assert!(
            events.iter().any(|event| matches!(
                event,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
            )),
            "case={label} should have observed the emitted delta before failure"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(_))),
            "case={label} must not emit Completed on failed mid-stream"
        );
    }
}

// ============================================================================
// 3. Safe Empty-Completion Retry via `evaluate_empty_completion_retry`
// ============================================================================

#[tokio::test(start_paused = true)]
async fn benign_empty_completion_retries_cleanly_without_duplicate_events_and_respects_guards() {
    let policy = RetryPolicy::default()
        .with_max_attempts(1)
        .with_base_delay(Duration::from_millis(50))
        .with_max_delay(Duration::from_secs(1))
        .with_empty_completion_retries(2);

    // 3A. Benign empty SSE STOP completion retries and recovers cleanly with single ack/completed.
    let recovery_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_empty_stop("gem_empty_1", 0)),
        Ok(sse_ok_text("gem_non_empty_2", "Hello after empty glitch")),
    ]));
    let recovery_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(policy),
        recovery_broker.clone(),
    )
    .unwrap();
    let (tx_rec, rx_rec) = mpsc::channel(32);
    let rec_result = recovery_provider
        .stream_turn(simple_user_plan(), tx_rec)
        .await
        .expect("empty completion retry must recover");
    let rec_events = drain_events(rx_rec).await;

    assert_eq!(recovery_broker.captured().len(), 2);
    assert_eq!(rec_result.response_id.as_deref(), Some("gem_non_empty_2"));
    assert_eq!(
        rec_result.assistant_content,
        vec![ContentBlock::Text {
            text: "Hello after empty glitch".to_owned(),
        }]
    );
    let acks: Vec<_> = rec_events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::RequestAcknowledged { response_id, .. } => Some(response_id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(acks, vec![Some("gem_empty_1".to_owned())]);
    assert_eq!(
        rec_events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // 3B. Persistent empty completions stop cleanly after empty_completion_retries budget (1 + 2 = 3).
    let exhausted_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_empty_stop("gem_empty_a", 0)),
        Ok(sse_empty_stop("gem_empty_b", 0)),
        Ok(sse_empty_stop("gem_empty_c", 0)),
    ]));
    let exhausted_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(policy),
        exhausted_broker.clone(),
    )
    .unwrap();
    let (tx_exh, rx_exh) = mpsc::channel(32);
    let exh_result = exhausted_provider
        .stream_turn(simple_user_plan(), tx_exh)
        .await
        .expect("exhausted empty retries must return final empty completion cleanly");
    let exh_events = drain_events(rx_exh).await;
    assert_eq!(exhausted_broker.captured().len(), 3);
    assert_eq!(exh_result.response_id.as_deref(), Some("gem_empty_c"));
    assert_eq!(exh_result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(exh_result.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(
        exh_events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
    assert_eq!(
        exh_events
            .iter()
            .filter(|event| matches!(event, ProviderEvent::Completed(_)))
            .count(),
        1
    );

    // 3C. Safety refusal with empty parts MUST NOT retry (non-STOP finishReason).
    let safety_sse = HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: b"data: {\"responseId\":\"gem_safety\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"SAFETY\"}]}\n\n".to_vec(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    };
    let safety_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(safety_sse),
        Ok(sse_ok_text("gem_never", "must not retry safety")),
    ]));
    let safety_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(policy),
        safety_broker.clone(),
    )
    .unwrap();
    let (tx_safe, _rx_safe) = mpsc::channel(16);
    let safe_res = safety_provider
        .stream_turn(simple_user_plan(), tx_safe)
        .await
        .unwrap();
    assert_eq!(safe_res.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(safety_broker.captured().len(), 1);

    // 3D. Empty completion with substantive output tokens (> 1) MUST NOT retry.
    let high_tokens_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_empty_stop("gem_high_tok", 12)),
        Ok(sse_ok_text("gem_never", "must not retry")),
    ]));
    let high_tokens_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(policy),
        high_tokens_broker.clone(),
    )
    .unwrap();
    let (tx_tok, _rx_tok) = mpsc::channel(16);
    let tok_res = high_tokens_provider
        .stream_turn(simple_user_plan(), tx_tok)
        .await
        .unwrap();
    assert_eq!(tok_res.usage.output_tokens, 12);
    assert_eq!(high_tokens_broker.captured().len(), 1);

    // 3E. Non-streaming JSON empty completion also retries and recovers cleanly.
    let json_empty = HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: serde_json::to_vec(&json!({
            "responseId": "gem_json_empty",
            "candidates": [{ "content": { "role": "model", "parts": [] }, "finishReason": "STOP" }],
            "usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 0 }
        }))
        .unwrap(),
        final_url: format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:generateContent"),
        redirect_count: 0,
    };
    let json_ok = HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: serde_json::to_vec(&json!({
            "responseId": "gem_json_ok",
            "candidates": [{ "content": { "role": "model", "parts": [{ "text": "JSON recovered" }] }, "finishReason": "STOP" }]
        }))
        .unwrap(),
        final_url: format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:generateContent"),
        redirect_count: 0,
    };
    let json_broker = Arc::new(QueuedHttpBroker::new(vec![Ok(json_empty), Ok(json_ok)]));
    let json_provider = GoogleGeminiProvider::new(
        default_config()
            .with_stream(false)
            .with_retry_policy(policy),
        json_broker.clone(),
    )
    .unwrap();
    let (tx_json, _rx_json) = mpsc::channel(16);
    let json_res = json_provider
        .stream_turn(simple_user_plan(), tx_json)
        .await
        .unwrap();
    assert_eq!(json_broker.captured().len(), 2);
    assert_eq!(
        json_res.assistant_content,
        vec![ContentBlock::Text {
            text: "JSON recovered".to_owned(),
        }]
    );
}

// ============================================================================
// 6. End-to-End Verification Against a Real Local Mock HTTP/1.1 Server
// ============================================================================

struct LoopbackHttpCredentialBroker {
    secret_value: String,
}

#[async_trait]
impl HttpCredentialBroker for LoopbackHttpCredentialBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        if req.redirect_policy != RedirectPolicy::DenyAll {
            return Err(SdkError::CapabilityDenied(
                "mock broker requires RedirectPolicy::DenyAll".to_owned(),
            ));
        }
        let parsed = Url::parse(&req.url)
            .map_err(|err| SdkError::InvalidArgument(format!("bad url: {err}")))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| SdkError::InvalidArgument("missing host".to_owned()))?;
        let port = parsed
            .port_or_known_default()
            .ok_or_else(|| SdkError::InvalidArgument("missing port".to_owned()))?;
        let path_and_query = match parsed.query() {
            Some(query) => format!("{}?{query}", parsed.path()),
            None => parsed.path().to_owned(),
        };

        let mut stream = TcpStream::connect((host, port))
            .await
            .map_err(|err| SdkError::connection_lost(format!("connect failed: {err}")))?;

        let mut raw_req = format!(
            "{} {} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
            req.method,
            path_and_query,
            req.body.len()
        );
        for (name, value) in &req.headers {
            write!(raw_req, "{name}: {value}\r\n").unwrap();
        }
        if let (Some(_handle), Some(header_name)) = (&req.secret_handle, &req.credential_header) {
            let prefix = req.credential_prefix.as_deref().unwrap_or("");
            write!(raw_req, "{header_name}: {prefix}{}\r\n", self.secret_value).unwrap();
        }
        raw_req.push_str("\r\n");

        stream
            .write_all(raw_req.as_bytes())
            .await
            .map_err(|err| SdkError::connection_lost(format!("write headers failed: {err}")))?;
        stream
            .write_all(&req.body)
            .await
            .map_err(|err| SdkError::connection_lost(format!("write body failed: {err}")))?;
        stream
            .flush()
            .await
            .map_err(|err| SdkError::connection_lost(format!("flush failed: {err}")))?;

        let mut raw_resp = Vec::new();
        stream
            .read_to_end(&mut raw_resp)
            .await
            .map_err(|err| SdkError::connection_lost(format!("read response failed: {err}")))?;

        let split_pos = raw_resp
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .ok_or_else(|| SdkError::Internal("malformed HTTP response".to_owned()))?;
        let head = std::str::from_utf8(&raw_resp[..split_pos])
            .map_err(|err| SdkError::Internal(format!("non-utf8 headers: {err}")))?;
        let body = raw_resp[split_pos + 4..].to_vec();

        let mut lines = head.split("\r\n");
        let status_line = lines
            .next()
            .ok_or_else(|| SdkError::Internal("missing status line".to_owned()))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|token| token.parse::<u16>().ok())
            .ok_or_else(|| SdkError::Internal(format!("bad status line: {status_line}")))?;

        let mut headers = BTreeMap::new();
        for line in lines {
            if let Some((name, value)) = line.split_once(':') {
                headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
            }
        }

        Ok(HttpBrokerResponse {
            status,
            headers,
            body,
            final_url: req.url,
            redirect_count: 0,
        })
    }
}

struct CapturedHttpWireRequest {
    request_line: String,
    headers: BTreeMap<String, String>,
    body: Vec<u8>,
}

async fn read_http_request(socket: &mut TcpStream) -> CapturedHttpWireRequest {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let read_n = socket.read(&mut tmp).await.unwrap();
        assert!(read_n > 0, "unexpected EOF while reading HTTP headers");
        buf.extend_from_slice(&tmp[..read_n]);
        if let Some(pos) = buf.windows(4).position(|window| window == b"\r\n\r\n") {
            break pos;
        }
    };
    let head_str = std::str::from_utf8(&buf[..header_end]).unwrap().to_owned();
    let mut lines = head_str.split("\r\n");
    let request_line = lines.next().unwrap().to_owned();
    let mut headers = BTreeMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
        }
    }
    let content_length = headers
        .get("content-length")
        .and_then(|val| val.parse::<usize>().ok())
        .unwrap_or(0);
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        let read_n = socket.read(&mut tmp).await.unwrap();
        assert!(read_n > 0, "unexpected EOF while reading HTTP body");
        body.extend_from_slice(&tmp[..read_n]);
    }
    body.truncate(content_length);
    CapturedHttpWireRequest {
        request_line,
        headers,
        body,
    }
}

#[tokio::test]
async fn end_to_end_mock_http_server_retries_429_529_503_and_delivers_multimodal_options() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    let server_responses = vec![
        concat!(
            "HTTP/1.1 429 Too Many Requests\r\n",
            "Content-Type: application/json\r\n",
            "Retry-After: 0\r\n",
            "retry-after-ms: 15\r\n",
            "Connection: close\r\n\r\n",
            "{\"error\":{\"code\":429,\"status\":\"RESOURCE_EXHAUSTED\",\"message\":\"rate limit\"}}"
        ),
        concat!(
            "HTTP/1.1 529 Overloaded\r\n",
            "Content-Type: application/json\r\n",
            "retry-after-ms: 15\r\n",
            "Connection: close\r\n\r\n",
            "{\"error\":{\"code\":529,\"status\":\"OVERLOADED\",\"message\":\"overloaded\"}}"
        ),
        concat!(
            "HTTP/1.1 503 Service Unavailable\r\n",
            "Content-Type: application/json\r\n",
            "retry-after-ms: 15\r\n",
            "Connection: close\r\n\r\n",
            "{\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"restarting\"}}"
        ),
        concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream\r\n",
            "Connection: close\r\n\r\n",
            "data: {\"responseId\":\"gem_http_wire\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Wire ok!\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":32,\"candidatesTokenCount\":3,\"totalTokenCount\":35}}\n\n"
        ),
    ];

    let server_task = tokio::spawn(async move {
        let mut received = Vec::new();
        for raw_response in server_responses {
            let (mut socket, _) = listener.accept().await.unwrap();
            let req = read_http_request(&mut socket).await;
            received.push(req);
            socket.write_all(raw_response.as_bytes()).await.unwrap();
            socket.flush().await.unwrap();
        }
        received
    });

    let img_bytes = b"\x89PNG\r\n\x1a\nmock-http-image".to_vec();
    let img_ref = BlobRef::new(format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(&img_bytes).as_hex()
    ))
    .unwrap();
    let mut image_resolver = InMemoryImagePayloadResolver::new();
    image_resolver.insert(img_ref.clone(), img_bytes.clone());

    let broker = Arc::new(LoopbackHttpCredentialBroker {
        secret_value: "AIzaMockServerOnlyKey".to_owned(),
    });
    let config = GoogleGeminiConfig::new(
        format!("http://{addr}/v1beta"),
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-http-wire").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    )
    .with_retry_policy(
        RetryPolicy::default()
            .with_max_attempts(4)
            .with_base_delay(Duration::from_millis(10))
            .with_max_delay(Duration::from_millis(100))
            .with_max_total_wait(Duration::from_secs(5)),
    );

    let provider = GoogleGeminiProvider::new(config, broker)
        .unwrap()
        .with_image_resolver(Arc::new(image_resolver));

    let plan = sample_plan(vec![user_message(
        1,
        vec![
            ContentBlock::Text {
                text: "Describe this image".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: img_ref,
                media_type: "image/png".to_owned(),
            },
        ],
    )]);

    let options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_sampling(
            SamplingParams::new()
                .with_temperature(0.25)
                .unwrap()
                .with_top_p(0.85)
                .unwrap()
                .with_top_k(20)
                .unwrap()
                .with_max_output_tokens(512)
                .unwrap()
                .with_stop_sequences(vec!["STOP_HERE".to_owned()])
                .unwrap(),
        )
        .unwrap();

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_with_options(ProviderRequestEnvelope::new(plan, options), tx)
        .await
        .expect("end-to-end mock HTTP server turn must retry 429/529/503 and succeed");
    let events = drain_events(rx).await;
    let received = server_task.await.unwrap();

    assert_eq!(result.response_id.as_deref(), Some("gem_http_wire"));
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        result.assistant_content,
        vec![ContentBlock::Text {
            text: "Wire ok!".to_owned(),
        }]
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Wire ok!"
    )));

    assert_eq!(received.len(), 4);
    for req in &received {
        assert_eq!(
            req.request_line,
            "POST /v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse HTTP/1.1"
        );
        assert_eq!(
            req.headers.get("x-goog-api-key").map(String::as_str),
            Some("AIzaMockServerOnlyKey")
        );
        let wire_body: Value = serde_json::from_slice(&req.body).unwrap();
        assert_eq!(wire_body["serviceTier"], json!("priority"));
        assert_eq!(wire_body["generationConfig"]["temperature"], json!(0.25));
        assert_eq!(wire_body["generationConfig"]["topP"], json!(0.85));
        assert_eq!(wire_body["generationConfig"]["topK"], json!(20));
        assert_eq!(wire_body["generationConfig"]["maxOutputTokens"], json!(512));
        assert_eq!(
            wire_body["generationConfig"]["stopSequences"],
            json!(["STOP_HERE"])
        );
        assert_eq!(
            wire_body["contents"][0]["parts"][1],
            json!({
                "inlineData": {
                    "mimeType": "image/png",
                    "data": encode_base64(&img_bytes),
                }
            })
        );
    }
}

#[tokio::test]
async fn request_acknowledged_survives_pre_delta_stream_error_and_argless_function_call() {
    let broker = Arc::new(QueuedStreamBroker::new(vec![Ok(stream_response(
        200,
        "text/event-stream",
        vec![
            Ok(
                b"data: {\"responseId\":\"gem_argless_fc\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"get_time\",\"args\":{}}}]}}]}\n\n"
                    .to_vec(),
            ),
            Err(SdkError::connection_lost(
                "socket closed after arg-less function call",
            )),
        ],
    ))]));
    let provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();

    let (tx, rx) = mpsc::channel(16);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("connection loss must fail");
    let events = drain_events(rx).await;

    assert!(matches!(
        err,
        GoogleError::Broker(SdkError::ConnectionLost(_))
    ));
    assert_eq!(
        events,
        vec![ProviderEvent::RequestAcknowledged {
            response_id: Some("gem_argless_fc".to_owned()),
            acknowledged_at_unix_ms: match events.first() {
                Some(ProviderEvent::RequestAcknowledged {
                    acknowledged_at_unix_ms,
                    ..
                }) => *acknowledged_at_unix_ms,
                _ => 0,
            },
        }]
    );
}

#[tokio::test(start_paused = true)]
async fn google_rpc_retry_info_body_delay_drives_429_retry_backoff() {
    let body = serde_json::to_vec(&json!({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "quota exceeded",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "34s"
            }]
        }
    }))
    .unwrap();
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 429,
            headers: BTreeMap::new(),
            body,
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_text("gem_retry_info_ok", "Recovered after 34s")),
    ]));
    // Default Google retry policy has max_delay=60s so a 34s RetryInfo delay retries cleanly.
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone()).unwrap();
    let started = tokio::time::Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn(simple_user_plan(), tx)
        .await
        .expect("34s RetryInfo delay must retry under default Google policy");
    assert_eq!(broker.captured().len(), 2);
    assert_eq!(result.response_id.as_deref(), Some("gem_retry_info_ok"));
    assert!(
        started.elapsed() >= Duration::from_secs(34),
        "expected >= 34s wait from RetryInfo, got {:?}",
        started.elapsed()
    );
}

#[tokio::test(start_paused = true)]
async fn timed_out_broker_error_fails_immediately_without_retrying() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Err(SdkError::TimedOut("120s request timeout".to_owned())),
        Ok(sse_ok_text("gem_never", "must not run")),
    ]));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone()).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let err = provider
        .stream_turn_typed(simple_user_plan(), tx)
        .await
        .expect_err("TimedOut must not retry");
    assert!(matches!(err, GoogleError::Broker(SdkError::TimedOut(_))));
    assert_eq!(broker.captured().len(), 1);
}

#[tokio::test(start_paused = true)]
async fn pre_delta_in_band_transient_error_and_premature_eof_retry_cleanly() {
    let fast_policy = RetryPolicy::default()
        .with_max_attempts(3)
        .with_base_delay(Duration::from_millis(20));

    // In-band 503 UNAVAILABLE before any delta retries cleanly.
    let in_band_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: b"data: {\"error\":{\"code\":503,\"status\":\"UNAVAILABLE\",\"message\":\"overloaded\"}}\n\n"
                .to_vec(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_text("gem_inband_recovered", "Recovered after in-band 503")),
    ]));
    let in_band_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(fast_policy),
        in_band_broker.clone(),
    )
    .unwrap();
    let (tx1, _rx1) = mpsc::channel(16);
    let res1 = in_band_provider
        .stream_turn(simple_user_plan(), tx1)
        .await
        .expect("in-band 503 before delta must retry");
    assert_eq!(in_band_broker.captured().len(), 2);
    assert_eq!(res1.response_id.as_deref(), Some("gem_inband_recovered"));

    // Premature SSE EOF before finishReason and before any delta retries cleanly.
    let eof_broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: b"data: {\"responseId\":\"gem_eof_1\",\"candidates\":[]}\n\n".to_vec(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_text(
            "gem_eof_recovered",
            "Recovered after premature EOF",
        )),
    ]));
    let eof_provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(fast_policy),
        eof_broker.clone(),
    )
    .unwrap();
    let (tx2, rx2) = mpsc::channel(16);
    let res2 = eof_provider
        .stream_turn(simple_user_plan(), tx2)
        .await
        .expect("premature EOF before delta must retry");
    let events2 = drain_events(rx2).await;
    assert_eq!(eof_broker.captured().len(), 2);
    assert_eq!(res2.response_id.as_deref(), Some("gem_eof_recovered"));
    assert_eq!(
        events2
            .iter()
            .filter(|event| matches!(event, ProviderEvent::RequestAcknowledged { .. }))
            .count(),
        1
    );
}

#[tokio::test(start_paused = true)]
async fn in_band_stream_error_honors_google_rpc_retry_info_fractional_delay() {
    let err_chunk = json!({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "quota exceeded mid-stream",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "34.4s"
            }]
        }
    });
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: format!("data: {err_chunk}\n\n").into_bytes(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_text(
            "gem_inband_retry_info_ok",
            "Recovered after 34.4s",
        )),
    ]));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone()).unwrap();
    let started = tokio::time::Instant::now();
    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn(simple_user_plan(), tx)
        .await
        .expect("in-stream 429 with 34.4s RetryInfo must retry cleanly");
    assert_eq!(broker.captured().len(), 2);
    assert_eq!(
        result.response_id.as_deref(),
        Some("gem_inband_retry_info_ok")
    );
    assert!(
        started.elapsed() >= Duration::from_millis(34_400),
        "expected >= 34.4s wait from in-stream RetryInfo, got {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn http_and_in_band_rejections_convert_to_typed_sdk_provider_rejected() {
    // 1. Exhausted 429 with RetryInfo -> SdkError::ProviderRejected { retryable: true, retry_after }.
    let body_429 = serde_json::to_vec(&json!({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "quota exceeded",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "12s"
            }]
        }
    }))
    .unwrap();
    let broker_429 = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 429,
        headers: BTreeMap::new(),
        body: body_429,
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    })]));
    let provider_429 = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker_429,
    )
    .unwrap();
    let (tx1, _rx1) = mpsc::channel(4);
    let err1 = provider_429
        .stream_turn(simple_user_plan(), tx1)
        .await
        .expect_err("429 must fail with ProviderRejected");
    assert!(matches!(
        err1,
        SdkError::ProviderRejected {
            status: 429,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_secs(12)
    ));

    // 2. HTTP 400 token-limit overflow -> SdkError::ProviderRejected { context_overflow: true }.
    let broker_400 = Arc::new(QueuedHttpBroker::new(vec![Ok(http_error_response(
        400,
        BTreeMap::new(),
        "INVALID_ARGUMENT",
        "The input token count (1200000) exceeds the maximum number of tokens allowed (1048576).",
    ))]));
    let provider_400 = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker_400,
    )
    .unwrap();
    let (tx2, _rx2) = mpsc::channel(4);
    let err2 = provider_400
        .stream_turn(simple_user_plan(), tx2)
        .await
        .expect_err("400 overflow must fail with ProviderRejected");
    assert!(matches!(
        err2,
        SdkError::ProviderRejected {
            status: 400,
            retryable: false,
            retry_after: None,
            context_overflow: true,
            ..
        }
    ));

    // 3. In-band UNAVAILABLE stream error with RetryInfo -> ProviderRejected { status: 503, retryable: true }.
    let err_chunk = json!({
        "error": {
            "status": "UNAVAILABLE",
            "message": "temporarily overloaded",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "5.5s"
            }]
        }
    });
    let broker_stream = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        body: format!("data: {err_chunk}\n\n").into_bytes(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    })]));
    let provider_stream = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker_stream,
    )
    .unwrap();
    let (tx3, _rx3) = mpsc::channel(4);
    let err3 = provider_stream
        .stream_turn(simple_user_plan(), tx3)
        .await
        .expect_err("in-band UNAVAILABLE must fail with ProviderRejected");
    assert!(matches!(
        err3,
        SdkError::ProviderRejected {
            status: 503,
            retryable: true,
            retry_after: Some(delay),
            context_overflow: false,
            ..
        } if delay == Duration::from_millis(5500)
    ));
}

#[test]
fn in_band_error_names_have_the_http_status_of_the_google_api() {
    for (code, expected) in [
        ("FAILED_PRECONDITION", 400),
        ("OUT_OF_RANGE", 400),
        ("ABORTED", 409),
        ("ALREADY_EXISTS", 409),
        ("CANCELLED", 499),
        ("UNIMPLEMENTED", 501),
        ("INTERNAL", 500),
    ] {
        let error = SdkError::from(GoogleError::ProviderResponseFailed {
            code: Some(code.to_owned()),
            message: "refused".to_owned(),
            retry_after: None,
        });
        assert!(
            matches!(error, SdkError::ProviderRejected { status, .. } if status == expected),
            "{code}: {error:?}"
        );
    }
}
