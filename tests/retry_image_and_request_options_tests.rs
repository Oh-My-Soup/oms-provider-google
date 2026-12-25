//! Regression tests for `oms-provider-google`:
//! - Pre-delta transient HTTP retry (`408`/`424`/`429`/`500`/`502`/`503`/`504`/`529`,
//!   `Retry-After`, `google.rpc.RetryInfo`), in-band transient errors, premature EOF, and `TimedOut`
//! - Immediate first `RequestAcknowledged` delivery and strict non-retry post-delta (`R9`, `R13`)
//! - Safe empty-completion retry via `is_benign_empty_completion`
//! - Native multimodal `ImageRef` encoding (Gemini 3+ `functionResponse.parts`, Gemini 2.x labeled
//!   follow-up turn, 20 MiB request-wide cap, graceful degradation, and fail-closed validation)
//! - Per-request `ModelRequestOptions` (`SamplingParams`, 5-stop-sequence cap, `ServiceTier`,
//!   `CacheRetention`)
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
    CapabilityEpoch, ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, LogicalCallId, MessageRole, ModelRequestOptions, ModelRole,
    PolicyEpoch, ProviderAccountAffinity, ProviderCallId, ProviderEvent, ProviderFinishReason,
    ProviderRequestEnvelope, ProviderRequestPlan, RedirectPolicy, RunId, SamplingParams,
    SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput, ToolResultBlock,
    TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, EpochProvider, EpochSnapshot,
    FixedClock, GoogleError, GoogleGeminiConfig, GoogleGeminiProvider, GoogleThinkingConfig,
    GoogleThinkingLevel, ImageEncodeError, ImagePayloadLookup, ImagePayloadResolver,
    InMemoryImagePayloadResolver, MAX_GOOGLE_STOP_SEQUENCES, MAX_TOTAL_INLINE_IMAGE_BYTES,
    RetryPolicy, default_google_retry_policy, encode_generate_content_request_with_options,
    encode_tool_outcome, model_supports_function_response_parts,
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

fn sha256_blob_ref(bytes: &[u8]) -> BlobRef {
    BlobRef::new(format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(bytes).as_hex()
    ))
    .unwrap()
}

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
        self.on_request.notify_waiters();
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

    // Every single retry attempt preserved brokered credentials, DenyAll redirects, and fresh epochs.
    let captured = broker.captured();
    assert_eq!(captured.len(), 4);
    for (idx, req) in captured.iter().enumerate() {
        assert_eq!(req.redirect_policy, RedirectPolicy::DenyAll);
        assert_eq!(
            req.secret_handle.as_ref().map(SecretHandleId::as_str),
            Some("google-api-key")
        );
        assert_eq!(req.credential_header.as_deref(), Some("x-goog-api-key"));
        assert_eq!(req.credential_prefix, None);
        assert!(!req.url.contains("key="));
        assert!(!req.headers.contains_key("x-goog-api-key"));
        assert_eq!(
            req.lease_epoch,
            LeaseEpoch::new(10 + u64::try_from(idx).unwrap())
        );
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
// 4. Multimodal `ImageRef` Native Wire Encoding & Fail-Closed Validation
// ============================================================================

struct OversizedReportingResolver;

impl ImagePayloadResolver for OversizedReportingResolver {
    fn resolve_image_bytes(
        &self,
        _blob_ref: &BlobRef,
        _media_type: &str,
        max_bytes: usize,
    ) -> ImagePayloadLookup {
        ImagePayloadLookup::TooLarge {
            byte_len: max_bytes + 1,
        }
    }
}

#[tokio::test]
async fn multimodal_image_ref_encodes_native_gemini_inline_data_with_digest_verification() {
    let mut resolver = InMemoryImagePayloadResolver::new();
    let png_bytes = b"\x89PNG\r\n\x1a\nfake-png-body".to_vec();
    let png_ref = sha256_blob_ref(&png_bytes);
    resolver.insert(png_ref.clone(), png_bytes.clone());

    let jpeg_bytes = b"\xFF\xD8\xFF\xE0fake-jpeg".to_vec();
    let jpeg_ref = sha256_blob_ref(&jpeg_bytes);
    resolver.insert(jpeg_ref.clone(), jpeg_bytes.clone());

    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBP".to_vec();
    let webp_ref = sha256_blob_ref(&webp_bytes);
    resolver.insert(webp_ref.clone(), webp_bytes.clone());

    let gif_bytes = b"GIF89a".to_vec();
    let gif_ref = sha256_blob_ref(&gif_bytes);
    resolver.insert(gif_ref.clone(), gif_bytes);

    let plan = sample_plan(vec![user_message(
        1,
        vec![
            ContentBlock::Text {
                text: "Compare these four images".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: png_ref,
                media_type: " IMAGE/PNG ; charset=binary ".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: jpeg_ref,
                media_type: "image/jpeg".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: webp_ref,
                media_type: "image/webp".to_owned(),
            },
            ContentBlock::ImageRef {
                blob_ref: gif_ref.clone(),
                media_type: "image/gif".to_owned(),
            },
        ],
    )]);

    let broker = Arc::new(QueuedHttpBroker::new(vec![Ok(sse_ok_text(
        "gem_vision",
        "All images processed.",
    ))]));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_image_resolver(Arc::new(resolver));

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn(plan, tx).await.unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let wire_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    let parts = wire_body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 5);
    assert_eq!(parts[0], json!({ "text": "Compare these four images" }));
    assert_eq!(
        parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": encode_base64(&png_bytes),
            }
        })
    );
    assert_eq!(
        parts[2],
        json!({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": encode_base64(&jpeg_bytes),
            }
        })
    );
    assert_eq!(
        parts[3],
        json!({
            "inlineData": {
                "mimeType": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );
    // Gemini does not accept GIF inlineData; GIF degrades cleanly to placeholder text.
    assert_eq!(
        parts[4],
        json!({ "text": format!("[image_ref: image/gif {gif_ref}]") })
    );
}

#[tokio::test]
async fn multimodal_image_ref_validates_fail_closed_and_degrades_unavailable_or_unconfigured() {
    let config = default_config();
    let valid_bytes = b"PNG-OK".to_vec();
    let valid_ref = sha256_blob_ref(&valid_bytes);
    let empty_ref = sha256_blob_ref(&[]);
    let non_hashed_ref = BlobRef::new("blob:legacy-unhashed-img").unwrap();
    let tampered_ref = BlobRef::new(
        "blob:sha256:1111111111111111111111111111111111111111111111111111111111111111",
    )
    .unwrap();
    let missing_ref = BlobRef::new(
        "blob:sha256:2222222222222222222222222222222222222222222222222222222222222222",
    )
    .unwrap();

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(valid_ref.clone(), valid_bytes.clone());
    resolver.insert(empty_ref.clone(), Vec::new());
    resolver.insert(non_hashed_ref.clone(), valid_bytes);
    resolver.insert(tampered_ref.clone(), b"corrupted-bytes".to_vec());
    let resolver = Arc::new(resolver);

    // Positive control: valid image with resolver encodes cleanly.
    let valid_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: valid_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    assert!(
        encode_generate_content_request_with_options(
            &config,
            &valid_plan,
            &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
        )
        .is_ok()
    );

    // 1. Disallowed or injected MIME types fail closed before touching the broker.
    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));
    let provider = GoogleGeminiProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_image_resolver(resolver.clone());

    for bad_mime in [
        "image/svg+xml",
        "image/jpg",
        "text/html",
        "application/octet-stream",
        "image/png\r\nX-Injected: 1",
        "image/png\0",
    ] {
        let bad_plan = sample_plan(vec![user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: valid_ref.clone(),
                media_type: bad_mime.to_owned(),
            }],
        )]);
        let (tx, _rx) = mpsc::channel(4);
        let err = provider
            .stream_turn_typed(bad_plan.clone(), tx)
            .await
            .expect_err(&format!("MIME `{bad_mime}` must be rejected"));
        assert!(
            matches!(
                err,
                GoogleError::ImageEncode(ImageEncodeError::UnsupportedMediaType { .. })
            ),
            "expected UnsupportedMediaType for `{bad_mime}`, got {err:?}"
        );
        assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
    }

    // 2. Empty image payload fails closed.
    let empty_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: empty_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let (tx_empty, _rx_empty) = mpsc::channel(4);
    let empty_err = provider
        .stream_turn_typed(empty_plan, tx_empty)
        .await
        .expect_err("empty image payload must fail");
    assert!(matches!(
        empty_err,
        GoogleError::ImageEncode(ImageEncodeError::EmptyPayload { .. })
    ));

    // 3. Non-content-addressed BlobRef fails closed.
    let non_hashed_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: non_hashed_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let (tx_non_hashed, _rx_non_hashed) = mpsc::channel(4);
    let non_hashed_err = provider
        .stream_turn_typed(non_hashed_plan, tx_non_hashed)
        .await
        .expect_err("non-content-addressed blob ref must fail closed");
    assert!(matches!(
        non_hashed_err,
        GoogleError::ImageEncode(ImageEncodeError::NotContentAddressed { .. })
    ));
    assert!(matches!(
        SdkError::from(non_hashed_err),
        SdkError::InvalidArgument(_)
    ));

    // 4. SHA-256 digest mismatch fails closed.
    let tampered_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: tampered_ref,
            media_type: "image/png".to_owned(),
        }],
    )]);
    let (tx_tamper, _rx_tamper) = mpsc::channel(4);
    let tamper_err = provider
        .stream_turn_typed(tampered_plan, tx_tamper)
        .await
        .expect_err("tampered sha256 image must fail");
    assert!(matches!(
        tamper_err,
        GoogleError::ImageEncode(ImageEncodeError::DigestMismatch(_))
    ));
    assert!(
        broker.captured().is_empty(),
        "broker must never be called when fail-closed image integrity checks fail"
    );

    // 5. Oversized image (> MAX_INLINE_IMAGE_BYTES), deleted/missing blob, and unconfigured
    //    resolver degrade cleanly to `[image_ref: ...]` placeholder text so sessions keep working.
    let oversized_encoded = encode_generate_content_request_with_options(
        &config,
        &valid_plan,
        &EncodeOptions::new().with_image_resolver(&OversizedReportingResolver),
    )
    .expect("oversized image must degrade to placeholder text");
    assert_eq!(
        oversized_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {valid_ref}]") })
    );

    let missing_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: missing_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    let missing_encoded = encode_generate_content_request_with_options(
        &config,
        &missing_plan,
        &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
    )
    .expect("deleted/missing blob must degrade to placeholder text");
    assert_eq!(
        missing_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {missing_ref}]") })
    );

    let no_resolver_encoded =
        encode_generate_content_request_with_options(&config, &valid_plan, &EncodeOptions::new())
            .expect("missing resolver must preserve placeholder text");
    assert_eq!(
        no_resolver_encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {valid_ref}]") })
    );
}

fn role_message(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(1),
        role,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn host_tool_call_block(call_id: u64, native_id: &str, tool_name: &str) -> ContentBlock {
    ContentBlock::ToolCall(ToolCallSpec {
        logical_call_id: LogicalCallId::new(call_id),
        provider_call_id: Some(ProviderCallId::new(native_id).unwrap()),
        provider_item_id: None,
        execution_owner: ExecutionOwner::Host,
        tool_name: tool_name.to_owned(),
        arguments_json: json!({}),
    })
}

fn completed_tool_result_block(
    call_id: u64,
    native_id: &str,
    tool_name: &str,
    content_blocks: Vec<ContentBlock>,
    details_json: Value,
    is_error: bool,
) -> ContentBlock {
    ContentBlock::ToolResult(ToolResultBlock {
        logical_call_id: LogicalCallId::new(call_id),
        provider_call_id: Some(ProviderCallId::new(native_id).unwrap()),
        provider_item_id: None,
        tool_name: tool_name.to_owned(),
        outcome: ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks,
                details_json,
                is_error,
                artifacts: Vec::new(),
            },
        },
    })
}

#[tokio::test]
async fn tool_result_image_ref_encodes_for_gemini_2_followup_turn_and_gemini_3_function_response_parts()
 {
    assert!(!model_supports_function_response_parts("gemini-2.5-pro"));
    assert!(model_supports_function_response_parts(
        "gemini-3-flash-preview"
    ));
    assert!(model_supports_function_response_parts(
        "models/gemini-4-hydrogen"
    ));

    let png_bytes = b"\x89PNG\r\n\x1a\ntool-read-file-png".to_vec();
    let png_ref = sha256_blob_ref(&png_bytes);

    let webp_bytes = b"RIFF\x00\x00\x00\x00WEBPtool-uri-shot".to_vec();
    let webp_ref = sha256_blob_ref(&webp_bytes);

    let jpeg_bytes = b"\xFF\xD8\xFF\xE0err-shot".to_vec();
    let jpeg_ref = sha256_blob_ref(&jpeg_bytes);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(png_ref.clone(), png_bytes.clone());
    resolver.insert(webp_ref.clone(), webp_bytes.clone());
    resolver.insert(jpeg_ref.clone(), jpeg_bytes.clone());
    let resolver = Arc::new(resolver);

    // Parallel tool calls with contiguous MessageRole::Tool results arriving out of order:
    // - call 1 (`read_file`): image-only with details_json metadata + uppercase MIME with params
    // - call 2 (`read_uri`): text + webp image
    // - call 3 (`mcp_capture`): is_error=true with jpeg image and no text
    let plan = sample_plan(vec![
        role_message(
            1,
            None,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Read both images and capture screen".to_owned(),
            }],
        ),
        role_message(
            2,
            Some(1),
            MessageRole::Assistant,
            vec![
                host_tool_call_block(1, "fc_read_1", "read_file"),
                host_tool_call_block(2, "fc_uri_2", "read_uri"),
                host_tool_call_block(3, "fc_err_3", "mcp_capture"),
            ],
        ),
        role_message(
            3,
            Some(2),
            MessageRole::Tool,
            vec![completed_tool_result_block(
                2,
                "fc_uri_2",
                "read_uri",
                vec![
                    ContentBlock::Text {
                        text: "fetched screenshot".to_owned(),
                    },
                    ContentBlock::ImageRef {
                        blob_ref: webp_ref.clone(),
                        media_type: "image/webp".to_owned(),
                    },
                ],
                Value::Null,
                false,
            )],
        ),
        role_message(
            4,
            Some(3),
            MessageRole::Tool,
            vec![completed_tool_result_block(
                3,
                "fc_err_3",
                "mcp_capture",
                vec![ContentBlock::ImageRef {
                    blob_ref: jpeg_ref.clone(),
                    media_type: "image/jpeg".to_owned(),
                }],
                Value::Null,
                true,
            )],
        ),
        role_message(
            5,
            Some(4),
            MessageRole::Tool,
            vec![completed_tool_result_block(
                1,
                "fc_read_1",
                "read_file",
                vec![ContentBlock::ImageRef {
                    blob_ref: png_ref.clone(),
                    media_type: " IMAGE/PNG ; charset=binary ".to_owned(),
                }],
                json!({ "path": "diagram.png" }),
                false,
            )],
        ),
    ]);

    // 1. Gemini 2.5 (`supports_function_response_parts == false`): keeps functionResponse turn
    //    pure (no trailing inlineData) and emits labeled images in a separate follow-up user turn.
    let broker = Arc::new(QueuedHttpBroker::new(vec![Ok(sse_ok_text(
        "gem_tool_vision",
        "Analyzed all tool images.",
    ))]));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_image_resolver(resolver.clone());

    let (tx, _rx) = mpsc::channel(16);
    let result = provider.stream_turn(plan.clone(), tx).await.unwrap();
    assert_eq!(result.response_id.as_deref(), Some("gem_tool_vision"));

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let raw_body_str = String::from_utf8(captured[0].body.clone()).unwrap();
    assert!(
        !raw_body_str.contains("[image_ref:"),
        "wire JSON must not downgrade supported tool-result ImageRef: {raw_body_str}"
    );

    let wire_body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    let contents = wire_body["contents"].as_array().unwrap();
    assert_eq!(contents.len(), 4);

    let tool_turn = &contents[2];
    assert_eq!(tool_turn["role"], json!("user"));
    let fr_parts = tool_turn["parts"].as_array().unwrap();
    assert_eq!(fr_parts.len(), 3);
    assert_eq!(
        fr_parts[0],
        json!({
            "functionResponse": {
                "id": "fc_read_1",
                "name": "read_file",
                "response": { "output": "[image 1]" }
            }
        })
    );
    assert_eq!(
        fr_parts[1],
        json!({
            "functionResponse": {
                "id": "fc_uri_2",
                "name": "read_uri",
                "response": { "output": "fetched screenshot\n[image 2]" }
            }
        })
    );
    assert_eq!(
        fr_parts[2],
        json!({
            "functionResponse": {
                "id": "fc_err_3",
                "name": "mcp_capture",
                "response": { "error": "[image 3]" }
            }
        })
    );

    let followup_turn = &contents[3];
    assert_eq!(followup_turn["role"], json!("user"));
    let followup_parts = followup_turn["parts"].as_array().unwrap();
    assert_eq!(followup_parts.len(), 6);
    assert_eq!(followup_parts[0], json!({ "text": "[image 1]" }));
    assert_eq!(
        followup_parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": encode_base64(&png_bytes),
            }
        })
    );
    assert_eq!(followup_parts[2], json!({ "text": "[image 2]" }));
    assert_eq!(
        followup_parts[3],
        json!({
            "inlineData": {
                "mimeType": "image/webp",
                "data": encode_base64(&webp_bytes),
            }
        })
    );
    assert_eq!(followup_parts[4], json!({ "text": "[image 3]" }));
    assert_eq!(
        followup_parts[5],
        json!({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": encode_base64(&jpeg_bytes),
            }
        })
    );

    // 2. Gemini 3+ (`supports_function_response_parts == true`): embeds each call's images inside
    //    its own `functionResponse.parts` with no extra follow-up user turn.
    let mut gemini3_plan = plan;
    gemini3_plan.model = "gemini-3-flash-preview".to_owned();
    let encoded_g3 = encode_generate_content_request_with_options(
        &default_config(),
        &gemini3_plan,
        &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
    )
    .unwrap();
    let g3_contents = encoded_g3.body["contents"].as_array().unwrap();
    assert_eq!(g3_contents.len(), 3);
    let g3_parts = g3_contents[2]["parts"].as_array().unwrap();
    assert_eq!(g3_parts.len(), 3);
    assert_eq!(
        g3_parts[0],
        json!({
            "functionResponse": {
                "id": "fc_read_1",
                "name": "read_file",
                "response": { "output": "{\"path\":\"diagram.png\"}" },
                "parts": [{
                    "inlineData": {
                        "mimeType": "image/png",
                        "data": encode_base64(&png_bytes),
                    }
                }]
            }
        })
    );
    assert_eq!(
        g3_parts[1],
        json!({
            "functionResponse": {
                "id": "fc_uri_2",
                "name": "read_uri",
                "response": { "output": "fetched screenshot" },
                "parts": [{
                    "inlineData": {
                        "mimeType": "image/webp",
                        "data": encode_base64(&webp_bytes),
                    }
                }]
            }
        })
    );
    assert_eq!(
        g3_parts[2],
        json!({
            "functionResponse": {
                "id": "fc_err_3",
                "name": "mcp_capture",
                "response": { "error": "tool execution failed" },
                "parts": [{
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": encode_base64(&jpeg_bytes),
                    }
                }]
            }
        })
    );

    // Image-only completed tool outcome without details_json produces non-empty output on Gemini 3.
    let mut image_only_plan = sample_plan(vec![
        role_message(
            1,
            None,
            MessageRole::Assistant,
            vec![host_tool_call_block(10, "fc_img_only", "read_file")],
        ),
        role_message(
            2,
            Some(1),
            MessageRole::Tool,
            vec![completed_tool_result_block(
                10,
                "fc_img_only",
                "read_file",
                vec![ContentBlock::ImageRef {
                    blob_ref: png_ref.clone(),
                    media_type: "image/png".to_owned(),
                }],
                Value::Null,
                false,
            )],
        ),
    ]);
    image_only_plan.model = "gemini-3-pro-preview".to_owned();
    let encoded_img_only = encode_generate_content_request_with_options(
        &default_config(),
        &image_only_plan,
        &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
    )
    .unwrap();
    let img_only_parts = encoded_img_only.body["contents"][1]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(
        img_only_parts[0]["functionResponse"]["response"],
        json!({ "output": "Returned 1 image." })
    );
    assert_eq!(
        img_only_parts[0]["functionResponse"]["parts"][0],
        json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": encode_base64(&png_bytes),
            }
        })
    );

    // Standalone `encode_tool_outcome` remains backwards-compatible without a resolver.
    let standalone = encode_tool_outcome(&ToolOutcome::Completed {
        output: ToolOutput {
            content_blocks: vec![ContentBlock::ImageRef {
                blob_ref: webp_ref.clone(),
                media_type: "image/webp".to_owned(),
            }],
            details_json: Value::Null,
            is_error: false,
            artifacts: Vec::new(),
        },
    });
    assert_eq!(
        standalone,
        json!({ "output": format!("[image_ref: image/webp {webp_ref}]") })
    );
}

#[test]
fn inline_tool_result_image_ref_separates_function_responses_from_user_and_image_parts() {
    let tool_jpeg = b"\xFF\xD8\xFF\xE0tool-inline-jpeg".to_vec();
    let tool_jpeg_ref = sha256_blob_ref(&tool_jpeg);
    let user_png = b"\x89PNG\r\n\x1a\nuser-followup".to_vec();
    let user_png_ref = sha256_blob_ref(&user_png);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(tool_jpeg_ref.clone(), tool_jpeg.clone());
    resolver.insert(user_png_ref.clone(), user_png.clone());

    let plan = sample_plan(vec![
        role_message(
            1,
            None,
            MessageRole::Assistant,
            vec![host_tool_call_block(1, "fc_inline_1", "mcp_read_image")],
        ),
        role_message(
            2,
            Some(1),
            MessageRole::User,
            vec![
                completed_tool_result_block(
                    1,
                    "fc_inline_1",
                    "mcp_read_image",
                    vec![
                        ContentBlock::Text {
                            text: "tool captured jpeg".to_owned(),
                        },
                        ContentBlock::ImageRef {
                            blob_ref: tool_jpeg_ref,
                            media_type: "image/jpeg".to_owned(),
                        },
                    ],
                    Value::Null,
                    false,
                ),
                ContentBlock::Text {
                    text: "Compare with this png".to_owned(),
                },
                ContentBlock::ImageRef {
                    blob_ref: user_png_ref,
                    media_type: "image/png".to_owned(),
                },
            ],
        ),
    ]);

    let encoded = encode_generate_content_request_with_options(
        &default_config(),
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let raw_body_str = String::from_utf8(encoded.body_bytes).unwrap();
    assert!(
        !raw_body_str.contains("[image_ref:"),
        "inline ToolResult ImageRef must not stringify to placeholder text: {raw_body_str}"
    );

    // Function response turn carries only functionResponse parts (never mixed with inlineData).
    let fr_parts = encoded.body["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(fr_parts.len(), 1);
    assert_eq!(
        fr_parts[0],
        json!({
            "functionResponse": {
                "id": "fc_inline_1",
                "name": "mcp_read_image",
                "response": { "output": "tool captured jpeg\n[image 1]" }
            }
        })
    );

    // Follow-up user turn carries labeled tool image followed by the user's text + PNG.
    let followup_parts = encoded.body["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(followup_parts.len(), 4);
    assert_eq!(followup_parts[0], json!({ "text": "[image 1]" }));
    assert_eq!(
        followup_parts[1],
        json!({
            "inlineData": {
                "mimeType": "image/jpeg",
                "data": encode_base64(&tool_jpeg),
            }
        })
    );
    assert_eq!(
        followup_parts[2],
        json!({ "text": "Compare with this png" })
    );
    assert_eq!(
        followup_parts[3],
        json!({
            "inlineData": {
                "mimeType": "image/png",
                "data": encode_base64(&user_png),
            }
        })
    );
}

#[tokio::test]
async fn tool_result_image_ref_validates_fail_closed_and_degrades_unavailable_images() {
    let config = default_config();
    let valid_bytes = b"\x89PNG\r\n\x1a\nvalid-tool-img".to_vec();
    let valid_ref = sha256_blob_ref(&valid_bytes);
    let empty_ref = sha256_blob_ref(&[]);
    let tampered_ref = BlobRef::new(
        "blob:sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    )
    .unwrap();
    let missing_ref = BlobRef::new(
        "blob:sha256:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )
    .unwrap();

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(valid_ref.clone(), valid_bytes);
    resolver.insert(empty_ref.clone(), Vec::new());
    resolver.insert(tampered_ref.clone(), b"corrupted-tool-image-bytes".to_vec());
    let resolver = Arc::new(resolver);

    let make_tool_image_plan =
        |role: MessageRole, blob_ref: BlobRef, media_type: &str, is_error: bool| {
            sample_plan(vec![
                role_message(
                    1,
                    None,
                    MessageRole::Assistant,
                    vec![host_tool_call_block(1, "fc_check_1", "read_file")],
                ),
                role_message(
                    2,
                    Some(1),
                    role,
                    vec![completed_tool_result_block(
                        1,
                        "fc_check_1",
                        "read_file",
                        vec![ContentBlock::ImageRef {
                            blob_ref,
                            media_type: media_type.to_owned(),
                        }],
                        Value::Null,
                        is_error,
                    )],
                ),
            ])
        };

    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));
    let provider = GoogleGeminiProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_image_resolver(resolver.clone());

    // Verify both MessageRole::Tool and inline ContentBlock::ToolResult inside MessageRole::User.
    for role in [MessageRole::Tool, MessageRole::User] {
        // 1. Disallowed and header-injected MIME types fail closed when resolver is attached.
        for (bad_mime, is_error) in [
            ("image/svg+xml", false),
            ("image/svg+xml", true),
            ("image/jpg", false),
            ("text/html", false),
            ("application/octet-stream", false),
            ("image/png\r\nX-Injected: 1", false),
            ("image/png\0", false),
        ] {
            let plan = make_tool_image_plan(role, valid_ref.clone(), bad_mime, is_error);
            let (tx, _rx) = mpsc::channel(4);
            let err = provider
                .stream_turn_typed(plan, tx)
                .await
                .expect_err(&format!(
                    "role={role:?} MIME `{bad_mime}` is_error={is_error} must fail closed"
                ));
            assert!(
                matches!(
                    err,
                    GoogleError::ImageEncode(ImageEncodeError::UnsupportedMediaType { .. })
                ),
                "expected UnsupportedMediaType for role={role:?} `{bad_mime}`, got {err:?}"
            );
            assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
        }

        // 2. Empty image payload fails closed.
        let empty_plan = make_tool_image_plan(role, empty_ref.clone(), "image/png", false);
        let (tx_empty, _rx_empty) = mpsc::channel(4);
        let empty_err = provider
            .stream_turn_typed(empty_plan, tx_empty)
            .await
            .expect_err("empty tool-result image must fail closed");
        assert!(matches!(
            empty_err,
            GoogleError::ImageEncode(ImageEncodeError::EmptyPayload { .. })
        ));

        // 3. SHA-256 digest mismatch fails closed.
        let tampered_plan = make_tool_image_plan(role, tampered_ref.clone(), "image/png", false);
        let (tx_tamper, _rx_tamper) = mpsc::channel(4);
        let tamper_err = provider
            .stream_turn_typed(tampered_plan, tx_tamper)
            .await
            .expect_err("tampered tool-result image must fail closed");
        assert!(matches!(
            tamper_err,
            GoogleError::ImageEncode(ImageEncodeError::DigestMismatch(_))
        ));

        // 4. Oversized, deleted/missing blob, and missing resolver degrade to placeholder text.
        let valid_plan = make_tool_image_plan(role, valid_ref.clone(), "image/png", false);
        let oversized = encode_generate_content_request_with_options(
            &config,
            &valid_plan,
            &EncodeOptions::new().with_image_resolver(&OversizedReportingResolver),
        )
        .expect("oversized tool-result image must degrade to placeholder text");
        assert_eq!(
            oversized.body["contents"][1]["parts"][0]["functionResponse"]["response"],
            json!({ "output": format!("[image_ref: image/png {valid_ref}]") })
        );

        let missing_plan = make_tool_image_plan(role, missing_ref.clone(), "image/png", false);
        let missing = encode_generate_content_request_with_options(
            &config,
            &missing_plan,
            &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
        )
        .expect("missing tool-result image blob must degrade to placeholder text");
        assert_eq!(
            missing.body["contents"][1]["parts"][0]["functionResponse"]["response"],
            json!({ "output": format!("[image_ref: image/png {missing_ref}]") })
        );

        let no_resolver = encode_generate_content_request_with_options(
            &config,
            &valid_plan,
            &EncodeOptions::new(),
        )
        .expect("tool-result ImageRef without resolver must preserve placeholder text");
        assert_eq!(
            no_resolver.body["contents"][1]["parts"][0]["functionResponse"]["response"],
            json!({ "output": format!("[image_ref: image/png {valid_ref}]") })
        );
    }

    assert!(
        broker.captured().is_empty(),
        "broker must never be called when tool-result multimodal integrity checks fail"
    );
}

#[test]
fn request_wide_inline_image_budget_keeps_newest_and_degrades_oldest_to_placeholder() {
    let half_plus = (MAX_TOTAL_INLINE_IMAGE_BYTES / 2) + 1024;
    let old_bytes = vec![0x11u8; half_plus];
    let new_bytes = vec![0x22u8; half_plus];
    let old_ref = sha256_blob_ref(&old_bytes);
    let new_ref = sha256_blob_ref(&new_bytes);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(old_ref.clone(), old_bytes);
    resolver.insert(new_ref.clone(), new_bytes.clone());

    let plan = sample_plan(vec![
        user_message(
            1,
            vec![ContentBlock::ImageRef {
                blob_ref: old_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        ),
        user_message(
            2,
            vec![ContentBlock::ImageRef {
                blob_ref: new_ref,
                media_type: "image/png".to_owned(),
            }],
        ),
    ]);

    let encoded = encode_generate_content_request_with_options(
        &default_config(),
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .expect("two images exceeding total 20 MiB cap must keep newest and degrade oldest");

    assert_eq!(
        encoded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {old_ref}]") })
    );
    assert_eq!(
        encoded.body["contents"][1]["parts"][0]["inlineData"]["mimeType"],
        json!("image/png")
    );
    assert_eq!(
        encoded.body["contents"][1]["parts"][0]["inlineData"]["data"],
        json!(encode_base64(&new_bytes))
    );
}

// ============================================================================
// 5. Per-Request `ModelRequestOptions` (`SamplingParams`, `ServiceTier`, `CacheRetention`)
// ============================================================================

#[tokio::test]
async fn stream_turn_with_options_maps_sampling_params_service_tier_and_cache_retention() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_ok_text("gem_opt_1", "fast")),
        Ok(sse_ok_text("gem_opt_2", "ultra_fast")),
        Ok(sse_ok_text("gem_opt_3", "slow")),
        Ok(sse_ok_text("gem_opt_4", "default_compat")),
    ]));
    let config = default_config().with_cached_content("cachedContents/workspace-prefix-01");
    let provider = GoogleGeminiProvider::new(config, broker.clone()).unwrap();

    // 1. Full SamplingParams + Fast tier + Persistent cache retention.
    let sampling = SamplingParams::new()
        .with_temperature(0.35)
        .unwrap()
        .with_top_p(0.9)
        .unwrap()
        .with_top_k(40)
        .unwrap()
        .with_max_output_tokens(1024)
        .unwrap()
        .with_stop_sequences(vec!["END".to_owned(), "</done>".to_owned()])
        .unwrap();
    let fast_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Persistent)
        .with_model_role(ModelRole::Plan)
        .with_sampling(sampling)
        .unwrap();

    let (tx1, _rx1) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(simple_user_plan(), fast_options),
            tx1,
        )
        .await
        .unwrap();

    // 2. UltraFast tier + Ephemeral cache retention (no max_output_tokens override -> keeps 4096).
    let ultra_options = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::UltraFast)
        .with_cache_retention(CacheRetention::Ephemeral)
        .with_sampling(SamplingParams::new().with_temperature(0.0).unwrap())
        .unwrap();
    let (tx2, _rx2) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(simple_user_plan(), ultra_options),
            tx2,
        )
        .await
        .unwrap();

    // 3. Slow tier -> Gemini "flex".
    let slow_options = ModelRequestOptions::new().with_service_tier(ServiceTier::Slow);
    let (tx3, _rx3) = mpsc::channel(16);
    provider
        .stream_turn_with_options(
            ProviderRequestEnvelope::new(simple_user_plan(), slow_options),
            tx3,
        )
        .await
        .unwrap();

    // 4. Backwards-compatible `Provider::stream_turn` without options.
    let (tx4, _rx4) = mpsc::channel(16);
    provider.stream_turn(simple_user_plan(), tx4).await.unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 4);

    let body1: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(body1["generationConfig"]["temperature"], json!(0.35));
    assert_eq!(body1["generationConfig"]["topP"], json!(0.9));
    assert_eq!(body1["generationConfig"]["topK"], json!(40));
    assert_eq!(body1["generationConfig"]["maxOutputTokens"], json!(1024));
    assert_eq!(
        body1["generationConfig"]["stopSequences"],
        json!(["END", "</done>"])
    );
    assert_eq!(
        body1["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        json!("HIGH")
    );
    assert_eq!(body1["serviceTier"], json!("priority"));
    assert_eq!(
        body1["cachedContent"],
        json!("cachedContents/workspace-prefix-01")
    );
    assert!(body1.get("cacheRetention").is_none());
    assert!(body1.get("cache_retention").is_none());

    let body2: Value = serde_json::from_slice(&captured[1].body).unwrap();
    assert_eq!(body2["generationConfig"]["temperature"], json!(0.0));
    assert_eq!(body2["generationConfig"]["maxOutputTokens"], json!(4096));
    assert!(body2["generationConfig"].get("topP").is_none());
    assert!(body2["generationConfig"].get("topK").is_none());
    assert!(body2["generationConfig"].get("stopSequences").is_none());
    assert_eq!(body2["serviceTier"], json!("priority"));
    assert_eq!(
        body2["cachedContent"],
        json!("cachedContents/workspace-prefix-01")
    );

    let body3: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert_eq!(body3["serviceTier"], json!("flex"));
    assert_eq!(body3["generationConfig"]["maxOutputTokens"], json!(4096));

    let body4: Value = serde_json::from_slice(&captured[3].body).unwrap();
    assert!(body4.get("serviceTier").is_none());
    assert_eq!(body4["generationConfig"]["maxOutputTokens"], json!(4096));
    assert!(body4["generationConfig"].get("temperature").is_none());
    assert!(body4["generationConfig"].get("stopSequences").is_none());

    // Minimal config without max_output_tokens/thinking + default options omits generationConfig.
    let minimal_cfg = GoogleGeminiConfig::new(
        DEFAULT_GOOGLE_API_BASE_URL,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-min").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    );
    let default_opts = ModelRequestOptions::default();
    let encoded_minimal = encode_generate_content_request_with_options(
        &minimal_cfg,
        &simple_user_plan(),
        &EncodeOptions::new().with_model_options(&default_opts),
    )
    .unwrap();
    assert!(encoded_minimal.body.get("generationConfig").is_none());
    assert!(encoded_minimal.body.get("serviceTier").is_none());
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

#[test]
fn more_than_five_stop_sequences_rejected_before_broker_dispatch() {
    let six_stops: Vec<String> = (1..=MAX_GOOGLE_STOP_SEQUENCES + 1)
        .map(|idx| format!("STOP_{idx}"))
        .collect();
    let opts = ModelRequestOptions::new()
        .with_sampling(
            SamplingParams::new()
                .with_stop_sequences(six_stops)
                .unwrap(),
        )
        .unwrap();
    let err = encode_generate_content_request_with_options(
        &default_config(),
        &simple_user_plan(),
        &EncodeOptions::new().with_model_options(&opts),
    )
    .expect_err("6 stop sequences must be rejected for Google Gemini");
    assert!(matches!(err, GoogleError::InvalidConfig(_)));
    assert!(matches!(SdkError::from(err), SdkError::InvalidArgument(_)));
}
