//! Behavior-named integration and regression tests for `oms-provider-google`:
//! - Model-aware Gemini 2.5 `thinkingBudget`, `off: 0`, and Gemini 3/4 `thinkingLevel` clamping
//! - `ServiceTier`, `CacheRetention`, and fail-closed `cachedContent` reference validation
//! - Streaming `ThinkingLoopDetector` and `StreamMarkupHealer` (Harmony / `DSML` / `<think>`)
//! - `GoogleQuotaFetcher` active queries and passive rate-limit / `QuotaFailure` snapshot capture

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    fmt::Write as _,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BranchId, CacheRetention, CanonicalMessage,
    CapabilityEpoch, ContentBlock, ContentDigest, EffortPolicy, HttpBrokerRequest,
    HttpBrokerResponse, LeaseEpoch, MessageRole, ModelRequestOptions, MountMode, PolicyEpoch,
    ProviderAccountAffinity, ProviderEvent, ProviderFinishReason, ProviderRequestPlan,
    ProviderTurnResult, RedirectPolicy, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    ServiceTier, SessionId, SpeculationClass, ThinkingEffort, ToolDescriptor, TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, EpochSnapshot, FixedClock,
    GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET, GEMINI_25_FLASH_MAX_THINKING_BUDGET,
    GEMINI_25_LOW_THINKING_BUDGET, GEMINI_25_MEDIUM_THINKING_BUDGET, GEMINI_25_MIN_THINKING_BUDGET,
    GEMINI_25_PRO_MAX_THINKING_BUDGET, GOOGLE_PER_USER_QUOTA_PATH, GOOGLE_QUOTA_SUMMARY_PATH,
    GoogleAuthMode, GoogleError, GoogleGeminiConfig, GoogleGeminiProvider, GoogleQuotaEndpoint,
    GoogleQuotaFetcher, GoogleQuotaSnapshot, GoogleQuotaSource, GoogleQuotaStatus, GoogleQuotaUnit,
    GoogleSignedBlocksPayload, GoogleStreamGuardsConfig, GoogleStreamHooks, GoogleThinkingConfig,
    GoogleThinkingLevel, GoogleThinkingMode, GoogleTurnOptions, InMemoryReplayPayloadStore,
    MAX_QUOTA_WINDOWS, ParseContext, RetryPolicy, StreamHealEvent, ThinkingLoopEvent,
    clamp_gemini_thinking_budget, effective_cache_retention, effective_service_tier,
    encode_generate_content_request_with_options, encode_service_tier, google_thinking_spec,
    load_verified_payload, map_effort_to_google_thinking_level,
    parse_generate_content_body_with_guards, parse_generate_content_stream_with_guards,
    parse_google_duration_ms, parse_google_per_user_quota_json, parse_google_quota_error_body,
    parse_google_quota_summary_json, parse_google_rate_limit_headers, parse_iso8601_utc_unix_ms,
    resolve_google_thinking, resolve_google_thinking_effort, validate_cached_content_name,
};
use oms_provider_support::{
    LogicalCallIdAllocator, ReplayPayloadStore,
    stream_heal::{HarmonyLeakDetection, StreamHealConfig},
    thinking_loop::{ThinkingLoopConfig, ThinkingLoopKind},
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

struct QueuedHttpBroker {
    captured: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl QueuedHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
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
impl HttpCredentialBroker for QueuedHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured.lock().unwrap().push(req);
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("QueuedHttpBroker ran out of queued responses")
    }
}

struct ChunkedStreamBroker {
    captured: Mutex<Vec<HttpBrokerRequest>>,
    responses: Mutex<VecDeque<Result<HttpBrokerStreamResponse, SdkError>>>,
}

impl ChunkedStreamBroker {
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
impl HttpCredentialBroker for ChunkedStreamBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal(
            "ChunkedStreamBroker only serves execute_http_stream".to_owned(),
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
            .expect("ChunkedStreamBroker ran out of queued stream responses")
    }
}

fn base_config(model: &str) -> GoogleGeminiConfig {
    GoogleGeminiConfig::new(
        DEFAULT_GOOGLE_API_BASE_URL,
        model,
        ProviderAccountAffinity::new("acct-google-parity").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    )
}

fn user_plan(model: &str, text: &str) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(1),
        attempt_id: AttemptId::initial(),
        model: model.to_owned(),
        messages: vec![CanonicalMessage {
            entry_id: 1,
            parent_entry_id: None,
            turn_id: TurnId::new(1),
            role: MessageRole::User,
            content: vec![ContentBlock::Text {
                text: text.to_owned(),
            }],
            created_at_unix_ms: 1_767_225_600_000,
            injection_receipts: Vec::new(),
        }],
        tools: Vec::new(),
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-google-parity").unwrap(),
        plan_digest: ContentDigest::sha256_of(b"google-parity-plan"),
    }
}

fn sample_tool(name: &str) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description: format!("Tool {name}"),
        input_schema_json: json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        }),
        scheduling_class: SchedulingClass::Read,
        conflict_footprint: None,
        approval_severity: ApprovalSeverity::Low,
        speculation_class: SpeculationClass::None,
        mount_mode: MountMode::TopLevel,
        required_capabilities: Vec::new(),
    }
}

fn sse_ok_with_headers(
    response_id: &str,
    text: &str,
    extra_headers: BTreeMap<String, String>,
) -> HttpBrokerResponse {
    let mut headers = extra_headers;
    headers.insert("content-type".to_owned(), "text/event-stream".to_owned());
    let body = format!(
        "data: {{\"responseId\":\"{response_id}\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"{text}\"}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
    );
    HttpBrokerResponse {
        status: 200,
        headers,
        body: body.into_bytes(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    }
}

fn sse_stream_from_chunks(chunks: Vec<Vec<u8>>) -> HttpBrokerStreamResponse {
    let (tx, rx) = mpsc::channel(chunks.len().max(1));
    for chunk in chunks {
        tx.try_send(Ok(chunk)).unwrap();
    }
    HttpBrokerStreamResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
        chunks: rx,
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(event) = rx.recv().await {
        events.push(event);
    }
    events
}

fn healing_guards() -> GoogleStreamGuardsConfig {
    GoogleStreamGuardsConfig::new()
        .with_stream_heal(Some(StreamHealConfig::new()))
        .with_thinking_loop(Some(ThinkingLoopConfig::new()))
}

async fn parse_healed_stream(
    sse: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    parse_generate_content_stream_with_guards(
        sse,
        ctx,
        id_alloc,
        replay_store,
        healing_guards(),
        GoogleStreamHooks::default(),
        event_tx,
    )
    .await
}

async fn parse_healed_body(
    json: &[u8],
    ctx: &ParseContext,
    id_alloc: &LogicalCallIdAllocator,
    replay_store: Option<&dyn ReplayPayloadStore>,
    event_tx: &mpsc::Sender<ProviderEvent>,
) -> Result<ProviderTurnResult, GoogleError> {
    parse_generate_content_body_with_guards(
        json,
        ctx,
        id_alloc,
        replay_store,
        healing_guards(),
        GoogleStreamHooks::default(),
        event_tx,
    )
    .await
}

#[tokio::test]
async fn an_answer_about_control_markup_arrives_unchanged_by_default() {
    let answer = "Harmony opens with <|start|>, prompts use <thinking> tags and DeepSeek writes <|DSML|invoke> tags.\nLast line.";
    let call_args = json!({ "path": "notes.md", "content": answer });
    let repeated_thought = "Let me reconsider the exact same step again. ".repeat(16);
    let sse = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_verbatim",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": repeated_thought },
                        { "text": answer },
                        { "functionCall": { "id": "fc_verbatim", "name": "write_file", "args": call_args } }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let broker = Arc::new(ChunkedStreamBroker::new(vec![Ok(sse_stream_from_chunks(
        vec![sse.into_bytes()],
    ))]));
    let provider = GoogleGeminiProvider::new(base_config("gemini-2.5-pro"), broker).unwrap();

    let (tx, rx) = mpsc::channel(32);
    let result = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "Explain"), tx)
        .await
        .unwrap();
    let streamed_text: String = drain_events(rx)
        .await
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(streamed_text, answer);
    assert!(result.assistant_content.contains(&ContentBlock::Text {
        text: answer.to_owned(),
    }));
    assert_eq!(result.tool_calls[0].arguments_json, call_args);
}

// ============================================================================
// 1. Model-Aware Gemini 2.5 `thinkingBudget`, `off: 0`, and Gemini 3/4 Levels
// ============================================================================

#[test]
fn gemini_two_point_five_flash_maps_off_to_zero_and_clamps_efforts_to_model_bounds() {
    for model in [
        "gemini-2.5-flash",
        "models/gemini-2.5-flash-001",
        "gemini-2.5-flash-preview-09-2025",
    ] {
        let spec = google_thinking_spec(model);
        assert_eq!(spec.mode, GoogleThinkingMode::Budget);
        assert!(spec.supports_off);
        assert_eq!(spec.min_budget, GEMINI_25_MIN_THINKING_BUDGET);
        assert_eq!(spec.max_budget, GEMINI_25_FLASH_MAX_THINKING_BUDGET);
        assert_eq!(spec.default_effort, ThinkingEffort::High);

        let off = resolve_google_thinking_effort(model, ThinkingEffort::Off);
        assert_eq!(off.effective_effort, ThinkingEffort::Off);
        assert!(!off.was_clamped);
        assert_eq!(off.thinking_config, Some(GoogleThinkingConfig::disabled()));

        let cases = [
            (
                ThinkingEffort::Minimal,
                ThinkingEffort::Minimal,
                GEMINI_25_MIN_THINKING_BUDGET,
                false,
            ),
            (
                ThinkingEffort::Low,
                ThinkingEffort::Low,
                GEMINI_25_LOW_THINKING_BUDGET,
                false,
            ),
            (
                ThinkingEffort::Medium,
                ThinkingEffort::Medium,
                GEMINI_25_MEDIUM_THINKING_BUDGET,
                false,
            ),
            (
                ThinkingEffort::High,
                ThinkingEffort::High,
                GEMINI_25_FLASH_MAX_THINKING_BUDGET,
                false,
            ),
            (
                ThinkingEffort::Xhigh,
                ThinkingEffort::High,
                GEMINI_25_FLASH_MAX_THINKING_BUDGET,
                true,
            ),
            (
                ThinkingEffort::Max,
                ThinkingEffort::High,
                GEMINI_25_FLASH_MAX_THINKING_BUDGET,
                true,
            ),
        ];

        for (requested, expected_effort, expected_budget, expected_clamped) in cases {
            let resolved = resolve_google_thinking_effort(model, requested);
            assert_eq!(resolved.mode, GoogleThinkingMode::Budget, "model={model}");
            assert_eq!(resolved.effective_effort, expected_effort, "model={model}");
            assert_eq!(resolved.was_clamped, expected_clamped, "model={model}");
            assert_eq!(
                resolved.thinking_config,
                Some(GoogleThinkingConfig::with_budget(expected_budget)),
                "model={model} requested={requested:?}"
            );
        }

        assert_eq!(clamp_gemini_thinking_budget(model, 0), Some(0));
        assert_eq!(
            clamp_gemini_thinking_budget(model, 16),
            Some(GEMINI_25_MIN_THINKING_BUDGET)
        );
        assert_eq!(clamp_gemini_thinking_budget(model, 4_096), Some(4_096));
        assert_eq!(
            clamp_gemini_thinking_budget(model, 100_000),
            Some(GEMINI_25_FLASH_MAX_THINKING_BUDGET)
        );
        assert_eq!(
            map_effort_to_google_thinking_level(model, ThinkingEffort::High),
            None
        );
    }
}

#[test]
fn gemini_two_point_five_flash_lite_defaults_off_and_clamps_positive_budgets_to_five_hundred_twelve()
 {
    for model in [
        "gemini-2.5-flash-lite",
        "models/gemini-2.5-flash-lite-001",
        "gemini-2.5-flash-lite-preview-06-17",
        "gemini-2.5-flash-lite-preview-09-2025",
    ] {
        let spec = google_thinking_spec(model);
        assert_eq!(spec.mode, GoogleThinkingMode::Budget, "model={model}");
        assert!(spec.supports_off, "model={model}");
        assert_eq!(
            spec.min_budget, GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET,
            "model={model}"
        );
        assert_eq!(spec.min_budget, 512, "model={model}");
        assert_eq!(
            spec.max_budget, GEMINI_25_FLASH_MAX_THINKING_BUDGET,
            "model={model}"
        );
        assert_eq!(spec.default_effort, ThinkingEffort::Off, "model={model}");

        // Auto and Inherit-without-parent default cleanly to thinkingBudget: 0 (disabled).
        let auto = resolve_google_thinking(model, EffortPolicy::Auto, None, false);
        assert_eq!(auto.effective_effort, ThinkingEffort::Off);
        assert!(!auto.was_clamped);
        assert_eq!(auto.thinking_config, Some(GoogleThinkingConfig::disabled()));

        let inherit_none = resolve_google_thinking(model, EffortPolicy::Inherit, None, false);
        assert_eq!(inherit_none.effective_effort, ThinkingEffort::Off);
        assert_eq!(
            inherit_none.thinking_config,
            Some(GoogleThinkingConfig::disabled())
        );

        // Minimal emits legal floor 512 (never 128, which Gemini rejects with HTTP 400).
        let minimal = resolve_google_thinking_effort(model, ThinkingEffort::Minimal);
        assert_eq!(minimal.effective_effort, ThinkingEffort::Minimal);
        assert!(!minimal.was_clamped);
        assert_eq!(
            minimal.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET
            ))
        );

        let low = resolve_google_thinking_effort(model, ThinkingEffort::Low);
        assert_eq!(
            low.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_LOW_THINKING_BUDGET
            ))
        );
        let medium = resolve_google_thinking_effort(model, ThinkingEffort::Medium);
        assert_eq!(
            medium.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_MEDIUM_THINKING_BUDGET
            ))
        );
        let high = resolve_google_thinking_effort(model, ThinkingEffort::High);
        assert_eq!(
            high.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_FLASH_MAX_THINKING_BUDGET
            ))
        );
        let max = resolve_google_thinking_effort(model, ThinkingEffort::Max);
        assert!(max.was_clamped);
        assert_eq!(max.effective_effort, ThinkingEffort::High);
        assert_eq!(
            max.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_FLASH_MAX_THINKING_BUDGET
            ))
        );

        // Direct budget clamping admits 0 and clamps 1..=511 up to 512.
        assert_eq!(clamp_gemini_thinking_budget(model, 0), Some(0));
        for low_budget in [1, 16, 128, 511, 512] {
            assert_eq!(
                clamp_gemini_thinking_budget(model, low_budget),
                Some(512),
                "model={model} budget={low_budget}"
            );
        }
        assert_eq!(clamp_gemini_thinking_budget(model, 4_096), Some(4_096));
        assert_eq!(
            clamp_gemini_thinking_budget(model, 100_000),
            Some(GEMINI_25_FLASH_MAX_THINKING_BUDGET)
        );
        assert_eq!(
            map_effort_to_google_thinking_level(model, ThinkingEffort::High),
            None
        );
    }

    // Non-reasoning media variant remains unsupported.
    assert_eq!(
        google_thinking_spec("gemini-2.5-flash-lite-image").mode,
        GoogleThinkingMode::Unsupported
    );
}

#[test]
fn gemini_two_point_five_pro_enforces_mandatory_min_budget_and_higher_max_ceiling() {
    for model in [
        "gemini-2.5-pro",
        "models/gemini-2.5-pro-001",
        "gemini-2.5-pro-preview-06-05",
    ] {
        let spec = google_thinking_spec(model);
        assert_eq!(spec.mode, GoogleThinkingMode::Budget);
        assert!(!spec.supports_off);
        assert_eq!(spec.min_budget, GEMINI_25_MIN_THINKING_BUDGET);
        assert_eq!(spec.max_budget, GEMINI_25_PRO_MAX_THINKING_BUDGET);

        // Requesting Off on mandatory-reasoning 2.5 Pro clamps to the documented 128-token
        // floor and suppresses thought summaries instead of emitting an invalid budget 0.
        let off = resolve_google_thinking_effort(model, ThinkingEffort::Off);
        assert!(off.was_clamped);
        assert_eq!(off.effective_effort, ThinkingEffort::Minimal);
        assert_eq!(
            off.thinking_config,
            Some(
                GoogleThinkingConfig::with_budget(GEMINI_25_MIN_THINKING_BUDGET)
                    .with_include_thoughts(false)
            )
        );

        let high = resolve_google_thinking_effort(model, ThinkingEffort::High);
        assert!(!high.was_clamped);
        assert_eq!(
            high.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_PRO_MAX_THINKING_BUDGET
            ))
        );

        let max = resolve_google_thinking_effort(model, ThinkingEffort::Max);
        assert!(max.was_clamped);
        assert_eq!(max.effective_effort, ThinkingEffort::High);
        assert_eq!(
            max.thinking_config,
            Some(GoogleThinkingConfig::with_budget(
                GEMINI_25_PRO_MAX_THINKING_BUDGET
            ))
        );

        assert_eq!(
            clamp_gemini_thinking_budget(model, 0),
            Some(GEMINI_25_MIN_THINKING_BUDGET)
        );
        assert_eq!(
            clamp_gemini_thinking_budget(model, 64),
            Some(GEMINI_25_MIN_THINKING_BUDGET)
        );
        assert_eq!(
            clamp_gemini_thinking_budget(model, 99_999),
            Some(GEMINI_25_PRO_MAX_THINKING_BUDGET)
        );
    }
}

#[test]
fn gemini_three_and_four_families_emit_thinking_level_and_never_thinking_budget() {
    // Gemini 3.x Pro exposes only Low and High; Medium clamps down to Low, Off/Minimal clamp up.
    let pro3_cases = [
        (
            ThinkingEffort::Off,
            ThinkingEffort::Low,
            GoogleThinkingLevel::Low,
            true,
            false,
        ),
        (
            ThinkingEffort::Minimal,
            ThinkingEffort::Low,
            GoogleThinkingLevel::Low,
            true,
            true,
        ),
        (
            ThinkingEffort::Low,
            ThinkingEffort::Low,
            GoogleThinkingLevel::Low,
            false,
            true,
        ),
        (
            ThinkingEffort::Medium,
            ThinkingEffort::Low,
            GoogleThinkingLevel::Low,
            true,
            true,
        ),
        (
            ThinkingEffort::High,
            ThinkingEffort::High,
            GoogleThinkingLevel::High,
            false,
            true,
        ),
        (
            ThinkingEffort::Max,
            ThinkingEffort::High,
            GoogleThinkingLevel::High,
            true,
            true,
        ),
    ];
    for (requested, expected_effort, expected_level, expected_clamped, expected_include) in
        pro3_cases
    {
        let resolved = resolve_google_thinking_effort("gemini-3.1-pro-preview", requested);
        assert_eq!(resolved.mode, GoogleThinkingMode::Level);
        assert_eq!(resolved.effective_effort, expected_effort);
        assert_eq!(resolved.was_clamped, expected_clamped);
        let cfg = resolved.thinking_config.unwrap();
        assert_eq!(cfg.thinking_budget, None);
        assert_eq!(cfg.thinking_level, Some(expected_level));
        assert_eq!(cfg.include_thoughts, expected_include);
    }

    // Gemini 3.0-3.6 Flash keeps Minimal..High; Gemini 3.7+ Flash drops Minimal to Low.
    assert_eq!(
        map_effort_to_google_thinking_level("gemini-3-flash-preview", ThinkingEffort::Minimal),
        Some(GoogleThinkingLevel::Minimal)
    );
    assert_eq!(
        map_effort_to_google_thinking_level("gemini-3.5-flash-lite", ThinkingEffort::Minimal),
        Some(GoogleThinkingLevel::Minimal)
    );
    assert_eq!(
        map_effort_to_google_thinking_level("gemini-3.7-flash", ThinkingEffort::Minimal),
        Some(GoogleThinkingLevel::Low)
    );
    assert_eq!(
        map_effort_to_google_thinking_level("gemini-3.8-flash", ThinkingEffort::Medium),
        Some(GoogleThinkingLevel::Medium)
    );
    assert_eq!(
        clamp_gemini_thinking_budget("gemini-3-flash-preview", 4_096),
        None
    );

    // Gemini 4 Hydrogen / Neon expose `xhigh` (lowercase wire token); Argon/Carbon cap at HIGH.
    let hydrogen_xhigh = resolve_google_thinking_effort("gemini-4-hydrogen", ThinkingEffort::Xhigh);
    assert!(!hydrogen_xhigh.was_clamped);
    let hydrogen_cfg = hydrogen_xhigh.thinking_config.unwrap();
    assert_eq!(
        hydrogen_cfg.thinking_level,
        Some(GoogleThinkingLevel::Xhigh)
    );
    assert_eq!(hydrogen_cfg.thinking_level.unwrap().as_wire_str(), "xhigh");
    assert_eq!(hydrogen_cfg.thinking_budget, None);

    let argon_xhigh = resolve_google_thinking_effort("gemini-4-argon", ThinkingEffort::Xhigh);
    assert!(argon_xhigh.was_clamped);
    assert_eq!(
        argon_xhigh.thinking_config.unwrap().thinking_level,
        Some(GoogleThinkingLevel::High)
    );
}

#[test]
fn non_reasoning_and_media_models_omit_thinking_config_cleanly() {
    for model in [
        "gemini-2.0-flash",
        "gemini-1.5-pro",
        "gemini-2.5-flash-image",
        "gemini-2.5-flash-preview-tts",
        "gemini-nano-banana-3",
        "gemini-decision-1",
        "text-embedding-004",
    ] {
        let resolved = resolve_google_thinking_effort(model, ThinkingEffort::High);
        assert_eq!(
            resolved.mode,
            GoogleThinkingMode::Unsupported,
            "model={model}"
        );
        assert_eq!(resolved.effective_effort, ThinkingEffort::Off);
        assert!(resolved.was_clamped);
        assert_eq!(resolved.thinking_config, None);
        assert_eq!(clamp_gemini_thinking_budget(model, 2_048), None);

        let cfg = base_config(model).with_thinking_effort(ThinkingEffort::High);
        let encoded = encode_generate_content_request_with_options(
            &cfg,
            &user_plan(model, "Hello"),
            &EncodeOptions::new(),
        )
        .unwrap();
        assert!(encoded.body.get("generationConfig").is_none());
    }
}

#[tokio::test]
async fn effort_policy_auto_inherit_and_hide_thinking_summary_serialize_through_provider() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_ok_with_headers("gem_off", "off", BTreeMap::new())),
        Ok(sse_ok_with_headers(
            "gem_inherit",
            "inherit",
            BTreeMap::new(),
        )),
        Ok(sse_ok_with_headers("gem_auto", "auto", BTreeMap::new())),
        Ok(sse_ok_with_headers("gem_3pro", "3pro", BTreeMap::new())),
    ]));

    let config = base_config("gemini-2.5-flash").with_effort_policy(EffortPolicy::Auto);
    let provider = GoogleGeminiProvider::new(config, broker.clone()).unwrap();

    // 1. Per-turn Off on Gemini 2.5 Flash -> thinkingBudget: 0, includeThoughts: false.
    let (tx1, _rx1) = mpsc::channel(8);
    provider
        .stream_turn_with_google_options_typed(
            user_plan("gemini-2.5-flash", "fast answer"),
            GoogleTurnOptions::new().with_thinking_effort(ThinkingEffort::Off),
            tx1,
        )
        .await
        .unwrap();

    // 2. Per-turn Inherit with parent Low + hide_thinking_summary -> thinkingBudget: 2048,
    //    includeThoughts: false.
    let (tx2, _rx2) = mpsc::channel(8);
    provider
        .stream_turn_with_google_options_typed(
            user_plan("gemini-2.5-flash", "inherited low"),
            GoogleTurnOptions::new()
                .with_effort_policy(EffortPolicy::Inherit)
                .with_parent_effort(ThinkingEffort::Low)
                .with_hide_thinking_summary(true),
            tx2,
        )
        .await
        .unwrap();

    // 3. Config-level Auto on Gemini 2.5 Flash -> thinkingBudget: 24576, includeThoughts: true.
    let (tx3, _rx3) = mpsc::channel(8);
    provider
        .stream_turn(user_plan("gemini-2.5-flash", "auto high"), tx3)
        .await
        .unwrap();

    // 4. Plan overrides model to Gemini 3.1 Pro -> switches to thinkingLevel: "HIGH" with no budget!
    let (tx4, _rx4) = mpsc::channel(8);
    provider
        .stream_turn(user_plan("gemini-3.1-pro-preview", "level mode"), tx4)
        .await
        .unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 4);

    let body1: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(
        body1["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": false, "thinkingBudget": 0 })
    );

    let body2: Value = serde_json::from_slice(&captured[1].body).unwrap();
    assert_eq!(
        body2["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": false, "thinkingBudget": 2048 })
    );

    let body3: Value = serde_json::from_slice(&captured[2].body).unwrap();
    assert_eq!(
        body3["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": true, "thinkingBudget": 24576 })
    );

    let body4: Value = serde_json::from_slice(&captured[3].body).unwrap();
    assert_eq!(
        body4["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": true, "thinkingLevel": "HIGH" })
    );
    assert!(
        body4["generationConfig"]["thinkingConfig"]
            .get("thinkingBudget")
            .is_none()
    );
}

#[test]
fn per_turn_effort_override_takes_precedence_over_static_config_and_clamps_custom_budgets() {
    let cfg = base_config("gemini-2.5-pro")
        .with_thinking(GoogleThinkingConfig::with_level(GoogleThinkingLevel::High));
    let plan = user_plan("gemini-2.5-pro", "override me");

    // Static config.thinking keeps pinned static behavior when no per-request EffortPolicy is supplied.
    let static_encoded =
        encode_generate_content_request_with_options(&cfg, &plan, &EncodeOptions::new()).unwrap();
    assert_eq!(
        static_encoded.body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        json!("HIGH")
    );

    // Per-request EffortPolicy overrides static thinking with model-aware Gemini 2.5 Pro budget.
    let overridden = encode_generate_content_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new().with_thinking_effort(ThinkingEffort::Medium),
    )
    .unwrap();
    assert_eq!(
        overridden.body["generationConfig"]["thinkingConfig"],
        json!({ "includeThoughts": true, "thinkingBudget": 8192 })
    );

    // Direct helper constructors on GoogleThinkingConfig resolve model-aware cleanly.
    assert_eq!(
        GoogleThinkingConfig::from_effort("gemini-2.5-flash", ThinkingEffort::Off),
        Some(GoogleThinkingConfig::disabled())
    );
    assert_eq!(
        GoogleThinkingConfig::from_effort_policy(
            "gemini-2.5-pro",
            EffortPolicy::Inherit,
            Some(ThinkingEffort::Max),
        ),
        Some(GoogleThinkingConfig::with_budget(
            GEMINI_25_PRO_MAX_THINKING_BUDGET
        ))
    );
    assert_eq!(
        resolve_google_thinking(
            "gemini-2.5-pro",
            EffortPolicy::Persistent(ThinkingEffort::High),
            None,
            true,
        )
        .thinking_config,
        Some(
            GoogleThinkingConfig::with_budget(GEMINI_25_PRO_MAX_THINKING_BUDGET)
                .with_include_thoughts(false)
        )
    );
}

// ============================================================================
// 2. `ServiceTier`, `CacheRetention`, and Validated `cachedContent` References
// ============================================================================

#[test]
fn config_and_request_service_tier_resolve_priority_flex_and_omit_default() {
    assert_eq!(encode_service_tier(ServiceTier::Default), None);
    assert_eq!(encode_service_tier(ServiceTier::Fast), Some("priority"));
    assert_eq!(
        encode_service_tier(ServiceTier::UltraFast),
        Some("priority")
    );
    assert_eq!(encode_service_tier(ServiceTier::Slow), Some("flex"));

    let cfg_slow = base_config("gemini-2.5-flash")
        .with_service_tier(ServiceTier::Slow)
        .with_cache_retention(CacheRetention::Persistent);

    // Config-level Slow tier applies when request options leave ServiceTier::Default.
    let default_opts = ModelRequestOptions::new();
    assert_eq!(
        effective_service_tier(&cfg_slow, Some(&default_opts)),
        ServiceTier::Slow
    );
    assert_eq!(
        effective_cache_retention(&cfg_slow, Some(&default_opts)),
        CacheRetention::Persistent
    );
    let encoded_slow = encode_generate_content_request_with_options(
        &cfg_slow,
        &user_plan("gemini-2.5-flash", "hello"),
        &EncodeOptions::new().with_model_options(&default_opts),
    )
    .unwrap();
    assert_eq!(encoded_slow.body["serviceTier"], json!("flex"));

    // Non-default request-level ServiceTier::Fast overrides config-level Slow tier.
    let fast_opts = ModelRequestOptions::new()
        .with_service_tier(ServiceTier::Fast)
        .with_cache_retention(CacheRetention::Ephemeral);
    assert_eq!(
        effective_service_tier(&cfg_slow, Some(&fast_opts)),
        ServiceTier::Fast
    );
    assert_eq!(
        effective_cache_retention(&cfg_slow, Some(&fast_opts)),
        CacheRetention::Ephemeral
    );
    let encoded_fast = encode_generate_content_request_with_options(
        &cfg_slow,
        &user_plan("gemini-2.5-flash", "hello"),
        &EncodeOptions::new().with_model_options(&fast_opts),
    )
    .unwrap();
    assert_eq!(encoded_fast.body["serviceTier"], json!("priority"));

    // Config JSON serialization round-trips thinking, service tier, and cache fields and omits default ones cleanly.
    let serialized = serde_json::to_string(&cfg_slow).unwrap();
    let roundtripped: GoogleGeminiConfig = serde_json::from_str(&serialized).unwrap();
    assert_eq!(roundtripped, cfg_slow);
}

#[test]
fn cached_content_reference_validates_fail_closed_and_rejects_system_or_tool_conflicts() {
    for valid in [
        "cachedContents/workspace-prefix-01",
        "projects/demo-proj/locations/us-central1/cachedContents/corpus-abc",
    ] {
        assert_eq!(validate_cached_content_name(valid), Ok(valid));
    }

    for invalid in [
        "",
        "   ",
        "\t\n",
        "cachedContents/has space",
        "cachedContents/bad\0nul",
        "cachedContents/bad\r\nheader",
        "cachedContents/../escape",
        "cachedContents/foo?key=AIzaSecret",
        "cachedContents/foo#frag",
        &"a".repeat(600),
    ] {
        assert!(
            matches!(
                validate_cached_content_name(invalid),
                Err(GoogleError::InvalidConfig(_))
            ),
            "expected invalid cachedContent to fail closed: {invalid:?}"
        );
    }

    // Blank cachedContent fails config validation before any request can be sent.
    let blank_cfg = base_config("gemini-2.5-flash").with_cached_content("   ");
    assert!(matches!(
        blank_cfg.validate(),
        Err(GoogleError::InvalidConfig(_))
    ));

    // Combining cachedContent with request-level systemInstruction fails closed.
    let sys_conflict_cfg = base_config("gemini-2.5-flash")
        .with_system_instruction_override("system prompt")
        .with_cached_content("cachedContents/corpus-01");
    let sys_err = encode_generate_content_request_with_options(
        &sys_conflict_cfg,
        &user_plan("gemini-2.5-flash", "query"),
        &EncodeOptions::new(),
    )
    .expect_err("cachedContent + systemInstruction must fail closed");
    assert!(
        matches!(sys_err, GoogleError::InvalidConfig(ref msg) if msg.contains("systemInstruction")),
        "unexpected error: {sys_err:?}"
    );

    // Combining cachedContent with request-level tools fails closed.
    let mut plan_with_tools = user_plan("gemini-2.5-flash", "query");
    plan_with_tools.tools.push(sample_tool("read_file"));
    let tools_err = encode_generate_content_request_with_options(
        &base_config("gemini-2.5-flash"),
        &plan_with_tools,
        &EncodeOptions::new().with_cached_content("cachedContents/corpus-01"),
    )
    .expect_err("cachedContent + tools must fail closed");
    assert!(
        matches!(tools_err, GoogleError::InvalidConfig(ref msg) if msg.contains("tools")),
        "unexpected error: {tools_err:?}"
    );
}

#[tokio::test]
async fn per_turn_cached_content_override_and_cache_retention_serialize_wire_reference() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![Ok(sse_ok_with_headers(
        "gem_cached_turn",
        "from cache",
        BTreeMap::new(),
    ))]));
    let provider = GoogleGeminiProvider::new(
        base_config("gemini-2.5-flash").with_cached_content("cachedContents/default-cache"),
        broker.clone(),
    )
    .unwrap();

    let turn_opts = GoogleTurnOptions::new()
        .with_model_options(
            ModelRequestOptions::new()
                .with_cache_retention(CacheRetention::Persistent)
                .with_service_tier(ServiceTier::Fast),
        )
        .with_cached_content("cachedContents/turn-specific-corpus");

    let (tx, _rx) = mpsc::channel(8);
    provider
        .stream_turn_with_google_options_typed(
            user_plan("gemini-2.5-flash", "answer from corpus"),
            turn_opts,
            tx,
        )
        .await
        .unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 1);
    let body: Value = serde_json::from_slice(&captured[0].body).unwrap();
    assert_eq!(
        body["cachedContent"],
        json!("cachedContents/turn-specific-corpus")
    );
    assert_eq!(body["serviceTier"], json!("priority"));
    assert!(body.get("systemInstruction").is_none());
    assert!(body.get("tools").is_none());
}

// ============================================================================
// 3. Stream Healing (`StreamMarkupHealer`) & Thinking-Loop Detection
// ============================================================================

#[tokio::test]
async fn streamed_harmony_and_dsml_leaks_heal_across_split_chunks_while_preserving_code_fences() {
    let payload = concat!(
        "<|channel|>analysis<|message|>private plan<|end|>",
        "<|start|>assistant<|channel|>final<|message|>",
        "Clean answer.\n",
        "<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\">bad</｜DSML｜invoke></｜DSML｜function_calls>",
        "```rust\n",
        "let doc = \"<|channel|>kept_inside_fence<|end|>\";\n",
        "```\n",
        "Done.<|EOT|>"
    );

    // Split across small UTF-8 character slices so Harmony and multi-byte fullwidth `｜` DSML
    // tags cross SSE event boundaries.
    let mut sse_chunks = Vec::new();
    let chars: Vec<char> = payload.chars().collect();
    for group in chars.chunks(3) {
        let piece: String = group.iter().collect();
        let frame = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_healed_01",
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": piece }] }
                }]
            })
        );
        sse_chunks.push(frame.into_bytes());
    }
    sse_chunks.push(
        b"data: {\"responseId\":\"gem_healed_01\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"STOP\"}]}\n\n"
            .to_vec(),
    );

    let healed_events = Arc::new(Mutex::new(Vec::<StreamHealEvent>::new()));
    let harmony_events = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let healed_writer = Arc::clone(&healed_events);
    let harmony_writer = Arc::clone(&harmony_events);

    let broker = Arc::new(ChunkedStreamBroker::new(vec![Ok(sse_stream_from_chunks(
        sse_chunks,
    ))]));
    let provider = GoogleGeminiProvider::new(base_config("gemini-2.5-flash"), broker)
        .unwrap()
        .with_stream_guards(healing_guards())
        .with_stream_hooks(
            GoogleStreamHooks::new()
                .with_on_stream_healed(Arc::new(move |event| {
                    healed_writer.lock().unwrap().push(*event);
                }))
                .with_on_harmony_leak(Arc::new(move |leak| {
                    harmony_writer.lock().unwrap().push(leak.clone());
                })),
        );

    let (tx, rx) = mpsc::channel(256);
    let result = provider
        .stream_turn_typed(user_plan("gemini-2.5-flash", "heal me"), tx)
        .await
        .unwrap();
    let events = drain_events(rx).await;

    let streamed_reasoning: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::ReasoningDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    let streamed_text: String = events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();

    assert_eq!(streamed_reasoning, "private plan");
    assert!(streamed_text.contains("Clean answer."));
    assert!(streamed_text.contains("let doc = \"<|channel|>kept_inside_fence<|end|>\";"));
    assert!(streamed_text.contains("Done."));
    assert!(!streamed_text.contains("DSML"));
    assert!(!streamed_text.contains("<|EOT|>"));
    assert!(!streamed_text.contains("<|start|>"));
    assert!(!streamed_text.contains("analysis"));

    assert!(result.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Reasoning { text, signature: None } if text == "private plan"
    )));
    let joined_text: String = result
        .assistant_content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(joined_text, streamed_text);

    let recorded_heals = healed_events.lock().unwrap();
    assert!(
        recorded_heals.iter().any(|event| event.stripped_tokens > 0),
        "expected on_stream_healed hook to report stripped Harmony/DSML tokens"
    );
    assert!(
        recorded_heals
            .iter()
            .any(|event| event.routed_thinking_bytes > 0),
        "expected on_stream_healed hook to report routed analysis thinking bytes"
    );
    let recorded_harmony = harmony_events.lock().unwrap();
    assert!(
        !recorded_harmony.is_empty(),
        "expected on_harmony_leak hook to fire on split Harmony control tokens"
    );
    // Tokens inside the fenced Rust code block must NOT be reported as leaks.
    assert!(recorded_harmony.iter().all(|leak| {
        !leak
            .signals
            .iter()
            .any(|sig| sig.text.contains("kept_inside_fence"))
    }));
}

#[tokio::test]
async fn leaked_think_tags_route_into_reasoning_deltas_and_fire_heal_hooks() {
    let sse = concat!(
        "data: {\"responseId\":\"gem_think_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>Step one: inspect.\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_think_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\" Step two.</think>Visible result.\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );

    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"think-leak"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };
    let id_alloc = LogicalCallIdAllocator::default();
    let (tx, rx) = mpsc::channel(32);

    let result = parse_healed_stream(sse.as_bytes(), &ctx, &id_alloc, None, &tx)
        .await
        .unwrap();
    drop(tx);
    let events = drain_events(rx).await;

    assert_eq!(
        result.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Step one: inspect. Step two.".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Visible result.".to_owned(),
            },
        ]
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta.contains("Step one")
    )));
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Visible result."
    )));
}

#[tokio::test]
async fn dsml_argument_leaks_strip_cleanly_while_preserving_quoted_dsml_values() {
    let sse = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_dsml_args",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "id": "fc_dsml_1",
                                "name": "write_file",
                                "args": {
                                    "path": "src/main.rs</｜DSML｜parameter>",
                                    "doc": "literal example: \"<｜DSML｜parameter>\" stays intact"
                                }
                            }
                        }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );

    let healed = Arc::new(Mutex::new(Vec::<StreamHealEvent>::new()));
    let healed_writer = Arc::clone(&healed);
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"dsml-args"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };
    let (tx, _rx) = mpsc::channel(16);
    let result = parse_generate_content_stream_with_guards(
        sse.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_stream_healed(Arc::new(move |event| {
            healed_writer.lock().unwrap().push(*event);
        })),
        &tx,
    )
    .await
    .unwrap();

    assert_eq!(result.tool_calls.len(), 1);
    assert_eq!(
        result.tool_calls[0].arguments_json["path"],
        json!("src/main.rs")
    );
    assert_eq!(
        result.tool_calls[0].arguments_json["doc"],
        json!("literal example: \"<｜DSML｜parameter>\" stays intact")
    );
    assert_eq!(healed.lock().unwrap().len(), 1);
    assert_eq!(healed.lock().unwrap()[0].stripped_tokens, 1);
}

#[tokio::test]
async fn exact_cycle_thinking_loop_aborts_sse_stream_without_retry_or_completed_event() {
    let repeated_unit = "Wait, let me re-verify that exact condition again. ";
    let mut chunks = Vec::new();
    for _ in 0..10 {
        let frame = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_loop_01",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "thought": true, "text": repeated_unit }]
                    }
                }]
            })
        );
        chunks.push(frame.into_bytes());
    }
    chunks.push(
        b"data: {\"responseId\":\"gem_loop_01\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Never reached\"}]},\"finishReason\":\"STOP\"}]}\n\n"
            .to_vec(),
    );

    let loop_events = Arc::new(Mutex::new(Vec::<ThinkingLoopEvent>::new()));
    let loop_writer = Arc::clone(&loop_events);

    let broker = Arc::new(ChunkedStreamBroker::new(vec![
        Ok(sse_stream_from_chunks(chunks)),
        Ok(sse_stream_from_chunks(vec![
            b"data: {\"responseId\":\"gem_must_not_retry\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"dup\"}]},\"finishReason\":\"STOP\"}]}\n\n"
                .to_vec(),
        ])),
    ]));

    let provider = GoogleGeminiProvider::new(
        base_config("gemini-2.5-pro")
            .with_retry_policy(RetryPolicy::default().with_max_attempts(3)),
        broker.clone(),
    )
    .unwrap()
    .with_stream_guards(healing_guards())
    .with_stream_hooks(
        GoogleStreamHooks::new().with_on_thinking_loop(Arc::new(move |event| {
            loop_writer.lock().unwrap().push(*event);
        })),
    );

    let (tx, rx) = mpsc::channel(64);
    let err = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "solve"), tx)
        .await
        .expect_err("degenerate exact-cycle thinking loop must abort stream");
    let events = drain_events(rx).await;

    assert!(err.is_thinking_loop_detected());
    assert!(matches!(
        err,
        GoogleError::ThinkingLoopDetected {
            kind: Some(ThinkingLoopKind::ExactCycle),
            detection,
            ..
        } if detection.repeat_count >= 4 && detection.repeated_excerpt_len > 0
    ));
    // Must not retry after detecting a thinking loop, and must never emit Completed.
    assert_eq!(broker.captured().len(), 1);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, ProviderEvent::TextDelta { delta } if delta.contains("Never reached")))
    );
    assert_eq!(loop_events.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn semantic_near_duplicate_thinking_loop_triggers_guard_and_supports_observe_only_mode() {
    let mut sse = String::new();
    let prefixes = [
        "Wait,",
        "Actually,",
        "Hmm,",
        "Okay,",
        "Hold on,",
        "Let me check,",
        "Still,",
        "Again,",
        "Now,",
        "Right,",
    ];
    for prefix in prefixes {
        let paragraph = format!(
            "{prefix} I need to carefully inspect the configuration file and verify whether the environment flags match the schema constraints before editing anything.\n\n"
        );
        write!(
            sse,
            "data: {}\n\n",
            json!({
                "responseId": "gem_semantic_loop",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "thought": true, "text": paragraph }]
                    }
                }]
            })
        )
        .unwrap();
    }
    sse.push_str(
        "data: {\"responseId\":\"gem_semantic_loop\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Final answer.\"}]},\"finishReason\":\"STOP\"}]}\n\n",
    );

    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"semantic-loop"),
        compatibility_key: base_config("gemini-2.5-pro").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Default aborting mode interrupts semantic near-duplicate loop.
    let (tx_abort, _rx_abort) = mpsc::channel(64);
    let err = parse_generate_content_stream_with_guards(
        sse.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        GoogleStreamGuardsConfig::new()
            .with_thinking_loop(Some(
                ThinkingLoopConfig::new().with_semantic_heuristics(true),
            ))
            .with_abort_on_thinking_loop(true),
        GoogleStreamHooks::default(),
        &tx_abort,
    )
    .await
    .expect_err("semantic near-duplicate thinking loop must trip guard");
    assert!(matches!(
        err,
        GoogleError::ThinkingLoopDetected {
            kind: Some(ThinkingLoopKind::NearDuplicateParagraph),
            ..
        }
    ));

    // 2. Observe-only mode fires hook once and lets the stream finish cleanly.
    let observed = Arc::new(Mutex::new(Vec::<ThinkingLoopEvent>::new()));
    let observed_writer = Arc::clone(&observed);
    let (tx_obs, _rx_obs) = mpsc::channel(64);
    let result = parse_generate_content_stream_with_guards(
        sse.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        GoogleStreamGuardsConfig::new()
            .with_stream_heal(Some(StreamHealConfig::new()))
            .with_thinking_loop(Some(
                ThinkingLoopConfig::new().with_semantic_heuristics(true),
            ))
            .with_abort_on_thinking_loop(false),
        GoogleStreamHooks::new().with_on_thinking_loop(Arc::new(move |event| {
            observed_writer.lock().unwrap().push(*event);
        })),
        &tx_obs,
    )
    .await
    .expect("observe-only guard must not abort stream");
    assert_eq!(observed.lock().unwrap().len(), 1);
    assert_eq!(
        observed.lock().unwrap()[0].kind,
        Some(ThinkingLoopKind::NearDuplicateParagraph)
    );
    assert!(result.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Final answer."
    )));
}

#[tokio::test]
async fn stream_guards_preserve_verbatim_thought_signature_replay_roundtrip() {
    let thought_sig = "CiQBAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4fICEiIw==";
    let text_sig = "CiQBAgME_SIGNED_VISIBLE_TEXT_BYTES_1234==";
    let sse = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_sig_guarded",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": "Reasoning summary.", "thoughtSignature": thought_sig },
                        { "text": "Signed visible text.", "thoughtSignature": text_sig }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );

    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("content-type".to_owned(), "text/event-stream".to_owned())]),
            body: sse.into_bytes(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_with_headers(
            "gem_sig_turn2",
            "Follow-up",
            BTreeMap::new(),
        )),
    ]));

    let provider = GoogleGeminiProvider::new(base_config("gemini-2.5-pro"), broker.clone())
        .unwrap()
        .with_stream_guards(healing_guards());

    let (tx1, _rx1) = mpsc::channel(32);
    let res1 = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "first"), tx1)
        .await
        .unwrap();
    assert!(
        res1.replay_attachments
            .iter()
            .any(|att| att.replay_mode == ReplayMode::SignedBlock)
    );
    let signed_attachment = res1
        .replay_attachments
        .iter()
        .find(|attachment| attachment.replay_mode == ReplayMode::SignedBlock)
        .unwrap();
    let payload_bytes = load_verified_payload(
        provider.replay_store().as_ref(),
        &signed_attachment.payload_ref,
    )
    .unwrap()
    .unwrap();
    let payload: GoogleSignedBlocksPayload = serde_json::from_slice(&payload_bytes).unwrap();
    assert!(
        payload.parts.iter().all(|part| part.segments.is_empty()),
        "single-segment signed parts must use the record-level signature without duplicate segment metadata"
    );

    let mut plan2 = user_plan("gemini-2.5-pro", "first");
    plan2.turn_id = TurnId::new(2);
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res1.assistant_content,
        created_at_unix_ms: 1_767_225_600_100,
        injection_receipts: Vec::new(),
    });
    plan2.messages.push(CanonicalMessage {
        entry_id: 3,
        parent_entry_id: Some(2),
        turn_id: TurnId::new(2),
        role: MessageRole::User,
        content: vec![ContentBlock::Text {
            text: "second".to_owned(),
        }],
        created_at_unix_ms: 1_767_225_600_200,
        injection_receipts: Vec::new(),
    });
    plan2.replay_attachments = res1.replay_attachments;

    let (tx2, _rx2) = mpsc::channel(32);
    provider.stream_turn_typed(plan2, tx2).await.unwrap();

    let body2: Value = serde_json::from_slice(&broker.captured()[1].body).unwrap();
    let model_parts = body2["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(model_parts[0]["thoughtSignature"], json!(thought_sig));
    assert_eq!(model_parts[1]["thoughtSignature"], json!(text_sig));
    assert_eq!(model_parts[1]["text"], json!("Signed visible text."));
}

// ============================================================================
// 4. `GoogleQuotaFetcher` & Passive Rate-Limit / Quota Snapshot Parsing
// ============================================================================

#[test]
fn rate_limit_headers_parse_requests_tokens_resets_and_status_thresholds() {
    let now_ms = 1_767_225_600_000_u64; // 2026-01-01T00:00:00Z
    let affinity = ProviderAccountAffinity::new("acct-quota-headers").unwrap();

    let headers = BTreeMap::from([
        ("X-RateLimit-Limit-Requests".to_owned(), "100".to_owned()),
        ("X-RateLimit-Remaining-Requests".to_owned(), "15".to_owned()),
        ("X-RateLimit-Reset-Requests".to_owned(), "1m30s".to_owned()),
        (
            "x-goog-ratelimit-limit-tokens".to_owned(),
            "1000000".to_owned(),
        ),
        (
            "x-goog-ratelimit-remaining-tokens".to_owned(),
            "750000".to_owned(),
        ),
        (
            "x-goog-ratelimit-reset-tokens".to_owned(),
            "2026-01-01T00:05:00Z".to_owned(),
        ),
        ("x-goog-request-id".to_owned(), "req-abc-123".to_owned()),
    ]);

    let snap = parse_google_rate_limit_headers(&headers, affinity.clone(), now_ms, Some(200))
        .expect("rate-limit headers must produce a quota snapshot");

    assert_eq!(snap.source, GoogleQuotaSource::ResponseHeaders);
    assert_eq!(snap.status, GoogleQuotaStatus::Warning);
    assert_eq!(snap.request_id.as_deref(), Some("req-abc-123"));
    assert_eq!(snap.windows.len(), 2);

    let req_win = &snap.windows[0];
    assert_eq!(req_win.id, "requests");
    assert_eq!(req_win.unit, GoogleQuotaUnit::Requests);
    assert_eq!(req_win.limit, Some(100));
    assert_eq!(req_win.remaining, Some(15));
    assert_eq!(req_win.used, Some(85));
    assert_eq!(req_win.used_pct, Some(85.0));
    assert_eq!(req_win.remaining_pct, Some(15.0));
    assert_eq!(req_win.resets_at_unix_ms, Some(now_ms + 90_000));
    assert_eq!(req_win.status, GoogleQuotaStatus::Warning);

    let tok_win = &snap.windows[1];
    assert_eq!(tok_win.id, "tokens");
    assert_eq!(tok_win.unit, GoogleQuotaUnit::Tokens);
    assert_eq!(tok_win.used_pct, Some(25.0));
    assert_eq!(tok_win.resets_at_unix_ms, Some(now_ms + 300_000));
    assert_eq!(tok_win.status, GoogleQuotaStatus::Ok);

    assert_eq!(snap.max_used_pct(), Some(85.0));
    assert_eq!(snap.min_remaining_pct(), Some(15.0));
    assert_eq!(snap.earliest_reset_unix_ms(), Some(now_ms + 90_000));
    assert!(!snap.is_exhausted());

    // Duration & ISO-8601 UTC helper edge cases.
    assert_eq!(parse_google_duration_ms("42s"), Some(42_000));
    assert_eq!(parse_google_duration_ms("1.5s"), Some(1_500));
    assert_eq!(parse_google_duration_ms("2h15m10s500ms"), Some(8_110_500));
    assert_eq!(parse_google_duration_ms("-5s"), None);
    assert_eq!(
        parse_iso8601_utc_unix_ms("2026-01-01T00:00:00.250Z"),
        Some(1_767_225_600_250)
    );
    assert_eq!(parse_iso8601_utc_unix_ms("2023-02-29T00:00:00Z"), None);

    // Absent rate-limit headers return None.
    assert_eq!(
        parse_google_rate_limit_headers(&BTreeMap::new(), affinity, now_ms, Some(200)),
        None
    );
}

#[test]
fn per_user_quota_json_preserves_tenths_precision_model_shares_and_fails_closed() {
    let now_ms = 1_767_225_600_000_u64;
    let affinity = ProviderAccountAffinity::new("acct-ultra").unwrap();

    // Preserves 0.1% remaining precision as Warning rather than premature Exhausted.
    let body = json!({
        "remainingPercentage": 0.1,
        "resetTime": "2026-02-01T00:00:00Z",
        "modelUsages": [
            { "modelId": "gemini-2.5-pro", "usedPercentage": 61.4 },
            { "modelId": "gemini-3-flash", "usedPercentage": 38.5 }
        ]
    });
    let snap = parse_google_per_user_quota_json(
        &serde_json::to_vec(&body).unwrap(),
        affinity.clone(),
        now_ms,
    )
    .unwrap();
    assert_eq!(snap.source, GoogleQuotaSource::PerUserQuotaEndpoint);
    assert_eq!(snap.status, GoogleQuotaStatus::Warning);
    assert!(!snap.is_exhausted());
    assert_eq!(snap.windows.len(), 1);
    assert_eq!(snap.windows[0].remaining_pct, Some(0.1));
    assert_eq!(snap.windows[0].used_pct, Some(99.9));
    assert_eq!(
        snap.windows[0].resets_at_unix_ms,
        parse_iso8601_utc_unix_ms("2026-02-01T00:00:00Z")
    );
    assert_eq!(snap.windows[0].model_usages.len(), 2);
    assert_eq!(snap.windows[0].model_usages[0].model_id, "gemini-2.5-pro");
    assert_eq!(snap.windows[0].model_usages[0].used_pct, 61.4);

    // Explicit 0.0% remaining marks Exhausted.
    let exhausted = parse_google_per_user_quota_json(
        br#"{"remainingPercentage":0.0,"resetTime":"2026-02-01T00:00:00Z"}"#,
        affinity.clone(),
        now_ms,
    )
    .unwrap();
    assert!(exhausted.is_exhausted());
    assert_eq!(exhausted.max_used_pct(), Some(100.0));

    // Missing remainingPercentage fails closed.
    assert!(matches!(
        parse_google_per_user_quota_json(b"{}", affinity, now_ms),
        Err(GoogleError::MalformedResponse(_))
    ));
}

#[test]
fn quota_summary_json_parses_buckets_groups_models_and_enforces_window_bounds() {
    let now_ms = 1_767_225_600_000_u64;
    let affinity = ProviderAccountAffinity::new("acct-cca").unwrap();

    let summary = json!({
        "groups": [
            {
                "displayName": "Gemini 2.5",
                "buckets": [
                    {
                        "bucketId": "gemini-daily",
                        "displayName": "Daily Pool",
                        "remainingFraction": 0.42,
                        "resetTime": "2026-01-02T00:00:00Z"
                    },
                    {
                        "bucketId": "gemini-exhausted",
                        "displayName": "Exhausted Bucket",
                        "resetTime": "2026-01-02T06:00:00Z"
                    }
                ]
            }
        ],
        "models": {
            "gemini-2.5-pro": {
                "displayName": "Gemini 2.5 Pro",
                "quotaInfo": {
                    "windowId": "5h",
                    "windowLabel": "5 Hour",
                    "remainingFraction": 0.85,
                    "resetTime": "2026-01-01T05:00:00Z"
                }
            }
        }
    });

    let snap = parse_google_quota_summary_json(
        &serde_json::to_vec(&summary).unwrap(),
        affinity.clone(),
        now_ms,
    )
    .unwrap();
    assert_eq!(snap.source, GoogleQuotaSource::QuotaSummaryEndpoint);
    assert_eq!(snap.status, GoogleQuotaStatus::Exhausted);
    assert_eq!(snap.windows.len(), 3);
    assert_eq!(snap.windows[0].id, "gemini-daily");
    assert_eq!(snap.windows[0].remaining_pct, Some(42.0));
    assert_eq!(snap.windows[0].used_pct, Some(58.0));
    assert_eq!(snap.windows[0].status, GoogleQuotaStatus::Ok);
    // Omitted remainingFraction with resetTime maps to exhausted (0% remaining).
    assert_eq!(snap.windows[1].id, "gemini-exhausted");
    assert_eq!(snap.windows[1].remaining_pct, Some(0.0));
    assert_eq!(snap.windows[1].status, GoogleQuotaStatus::Exhausted);
    assert_eq!(snap.windows[2].model_id.as_deref(), Some("gemini-2.5-pro"));
    assert_eq!(snap.windows[2].remaining_pct, Some(85.0));

    // Oversized bucket lists are hard-bounded to MAX_QUOTA_WINDOWS.
    let many_buckets: Vec<Value> = (0..(MAX_QUOTA_WINDOWS + 25))
        .map(|idx| {
            json!({
                "bucketId": format!("bucket-{idx}"),
                "remainingFraction": 0.5
            })
        })
        .collect();
    let bounded = parse_google_quota_summary_json(
        &serde_json::to_vec(&json!({ "buckets": many_buckets })).unwrap(),
        affinity,
        now_ms,
    )
    .unwrap();
    assert_eq!(bounded.windows.len(), MAX_QUOTA_WINDOWS);
}

#[test]
fn quota_failure_error_body_extracts_violations_retry_delay_and_zero_quota_refusal() {
    let now_ms = 1_767_225_600_000_u64;
    let affinity = ProviderAccountAffinity::new("acct-rpc").unwrap();
    let body = json!({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "Quota exceeded for model gemini-2.5-pro",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [
                        {
                            "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                            "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                            "quotaValue": "0",
                            "quotaDimensions": { "model": "gemini-2.5-pro" },
                            "description": "Free tier quota exhausted for key=AIzaSyRawSecretToken"
                        }
                    ]
                },
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "45.5s"
                }
            ]
        }
    });
    let headers = BTreeMap::from([("retry-after".to_owned(), "12".to_owned())]);

    let snap = parse_google_quota_error_body(
        &serde_json::to_vec(&body).unwrap(),
        &headers,
        affinity,
        now_ms,
        429,
    )
    .expect("QuotaFailure error body must yield an Exhausted snapshot");

    assert_eq!(snap.source, GoogleQuotaSource::QuotaFailureError);
    assert_eq!(snap.status, GoogleQuotaStatus::Exhausted);
    assert!(snap.is_exhausted());
    assert!(snap.has_zero_quota_refusal());
    // Picks the larger of Retry-After (12s) and google.rpc.RetryInfo (45.5s).
    assert_eq!(snap.retry_after_ms, Some(45_500));
    assert_eq!(snap.violations.len(), 1);
    let violation = &snap.violations[0];
    assert!(violation.is_allowance_limit);
    assert_eq!(violation.quota_value, Some(0));
    assert_eq!(violation.model.as_deref(), Some("gemini-2.5-pro"));
    assert!(
        violation.description.as_deref().is_some_and(
            |desc| desc.contains("[REDACTED]") && !desc.contains("AIzaSyRawSecretToken")
        )
    );
}

#[tokio::test]
async fn quota_fetcher_queries_per_user_summary_and_model_probe_over_brokered_http() {
    let clock = Arc::new(FixedClock::new(1_767_225_600_000));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(5),
        policy_epoch: PolicyEpoch::new(2),
        capability_epoch: CapabilityEpoch::new(9),
    }));

    let broker = Arc::new(QueuedHttpBroker::new(vec![
        // 1. OAuth Auto -> GET /v1alpha:getUsagePerUserQuota
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([("x-goog-request-id".to_owned(), "req-oauth-1".to_owned())]),
            body: br#"{"remainingPercentage":64.5,"resetTime":"2026-02-01T00:00:00Z"}"#.to_vec(),
            final_url: format!(
                "https://generativelanguage.googleapis.com{GOOGLE_PER_USER_QUOTA_PATH}"
            ),
            redirect_count: 0,
        }),
        // 2. Explicit QuotaSummary POST
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::new(),
            body: br#"{"buckets":[{"bucketId":"gemini-5h","remainingFraction":0.75}]}"#.to_vec(),
            final_url: format!(
                "https://generativelanguage.googleapis.com{GOOGLE_QUOTA_SUMMARY_PATH}"
            ),
            redirect_count: 0,
        }),
        // 3. API Key Auto -> GET /v1beta/models/gemini-2.5-flash probe with rate-limit headers
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "60".to_owned()),
                ("x-ratelimit-remaining-requests".to_owned(), "48".to_owned()),
                ("x-ratelimit-reset-requests".to_owned(), "30s".to_owned()),
            ]),
            body: br#"{"name":"models/gemini-2.5-flash"}"#.to_vec(),
            final_url: format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash"),
            redirect_count: 0,
        }),
    ]));

    // 1. OAuth Auto
    let oauth_fetcher = GoogleQuotaFetcher::new(
        base_config("gemini-2.5-pro").with_auth_mode(GoogleAuthMode::OAuthBearer),
        broker.clone(),
    )
    .unwrap()
    .with_clock(clock.clone())
    .with_epoch_provider(epochs.clone());
    let snap1 = oauth_fetcher.fetch_quota().await.unwrap();
    assert_eq!(snap1.source, GoogleQuotaSource::PerUserQuotaEndpoint);
    assert_eq!(snap1.max_used_pct(), Some(35.5));
    assert_eq!(snap1.request_id.as_deref(), Some("req-oauth-1"));

    // 2. QuotaSummary POST with project_id
    let summary_fetcher = oauth_fetcher.with_endpoint(GoogleQuotaEndpoint::QuotaSummary {
        project_id: Some("demo-project".to_owned()),
    });
    let snap2 = summary_fetcher.fetch_quota().await.unwrap();
    assert_eq!(snap2.source, GoogleQuotaSource::QuotaSummaryEndpoint);
    assert_eq!(snap2.min_remaining_pct(), Some(75.0));

    // 3. API Key Auto -> ModelProbe
    let api_key_fetcher = GoogleQuotaFetcher::new(
        base_config("gemini-2.5-flash").with_auth_mode(GoogleAuthMode::ApiKeyHeader),
        broker.clone(),
    )
    .unwrap()
    .with_clock(clock)
    .with_epoch_provider(epochs);
    let snap3 = api_key_fetcher.fetch_quota().await.unwrap();
    assert_eq!(snap3.source, GoogleQuotaSource::ResponseHeaders);
    assert_eq!(snap3.windows[0].remaining, Some(48));

    let captured = broker.captured();
    assert_eq!(captured.len(), 3);
    assert_eq!(captured[0].method, "GET");
    assert_eq!(
        captured[0].url,
        format!("https://generativelanguage.googleapis.com{GOOGLE_PER_USER_QUOTA_PATH}")
    );
    assert_eq!(
        captured[0].credential_header.as_deref(),
        Some("authorization")
    );
    assert_eq!(captured[0].credential_prefix.as_deref(), Some("Bearer "));
    assert_eq!(captured[0].redirect_policy, RedirectPolicy::DenyAll);
    assert_eq!(captured[0].lease_epoch, LeaseEpoch::new(5));

    assert_eq!(captured[1].method, "POST");
    assert_eq!(
        serde_json::from_slice::<Value>(&captured[1].body).unwrap(),
        json!({ "project": "demo-project" })
    );

    assert_eq!(captured[2].method, "GET");
    assert_eq!(
        captured[2].url,
        format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash")
    );
    assert_eq!(
        captured[2].credential_header.as_deref(),
        Some("x-goog-api-key")
    );
    assert_eq!(captured[2].credential_prefix, None);
    assert!(!captured[2].url.contains("key="));
}

#[tokio::test]
async fn quota_fetcher_rejects_unsafe_custom_urls_and_scrubs_upstream_credentials() {
    let broker = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 403,
        headers: BTreeMap::new(),
        body: br#"{"error":{"code":403,"status":"PERMISSION_DENIED","message":"Invalid token Bearer ya29.secret_oauth_token_12345"}}"#
            .to_vec(),
        final_url: format!("https://generativelanguage.googleapis.com{GOOGLE_PER_USER_QUOTA_PATH}"),
        redirect_count: 0,
    })]));

    for unsafe_url in [
        "https://generativelanguage.googleapis.com/v1alpha:getUsagePerUserQuota?key=AIzaBadKey",
        "https://alice:super_secret_pw@generativelanguage.googleapis.com/v1alpha:getUsagePerUserQuota",
        "https://generativelanguage.googleapis.com/v1alpha/../secret",
        "https://generativelanguage.googleapis.com/v1alpha:getUsagePerUserQuota#frag",
    ] {
        let fetcher = GoogleQuotaFetcher::new(base_config("gemini-2.5-flash"), broker.clone())
            .unwrap()
            .with_endpoint(GoogleQuotaEndpoint::CustomUrl {
                url: unsafe_url.to_owned(),
            });
        // Debug formatting must never leak raw custom URLs containing secrets.
        let debug_repr = format!("{fetcher:?}");
        assert!(!debug_repr.contains("AIzaBadKey"));
        assert!(!debug_repr.contains("super_secret_pw"));

        let err = fetcher
            .build_http_request()
            .expect_err("unsafe custom quota URL must fail closed");
        assert!(matches!(err, GoogleError::InvalidConfig(_)));
        assert!(!err.to_string().contains("AIzaBadKey"));
        assert!(!err.to_string().contains("super_secret_pw"));
    }

    let oauth_fetcher = GoogleQuotaFetcher::new(
        base_config("gemini-2.5-flash").with_auth_mode(GoogleAuthMode::OAuthBearer),
        broker,
    )
    .unwrap();
    let err = oauth_fetcher
        .fetch_quota()
        .await
        .expect_err("403 response must return scrubbed HttpStatus error");
    assert!(matches!(err, GoogleError::HttpStatus { status: 403, .. }));
    assert!(err.to_string().contains("[REDACTED]"));
    assert!(!err.to_string().contains("ya29.secret_oauth_token_12345"));
}

#[tokio::test(start_paused = true)]
async fn provider_passively_captures_rate_limit_and_quota_failure_snapshots_for_usage_observers() {
    let clock = Arc::new(FixedClock::new(1_767_225_600_000));
    let observed = Arc::new(Mutex::new(Vec::<GoogleQuotaSnapshot>::new()));
    let observed_writer = Arc::clone(&observed);

    let retry_body = json!({
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "message": "Per-minute burst limit reached",
            "details": [
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "2s"
                }
            ]
        }
    });
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(HttpBrokerResponse {
            status: 429,
            headers: BTreeMap::from([("retry-after".to_owned(), "1".to_owned())]),
            body: serde_json::to_vec(&retry_body).unwrap(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_with_headers(
            "gem_usage_after_retry",
            "Recovered",
            BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "100".to_owned()),
                ("x-ratelimit-remaining-requests".to_owned(), "70".to_owned()),
            ]),
        )),
    ]));

    let provider = GoogleGeminiProvider::new(
        base_config("gemini-2.5-flash").with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(2)
                .with_base_delay(Duration::from_millis(50)),
        ),
        broker,
    )
    .unwrap()
    .with_clock(clock)
    .with_quota_observer(Arc::new(move |snapshot| {
        observed_writer.lock().unwrap().push(snapshot.clone());
    }));

    assert_eq!(provider.last_quota_snapshot(), None);

    let (tx, _rx) = mpsc::channel(16);
    let result = provider
        .stream_turn_typed(user_plan("gemini-2.5-flash", "hello"), tx)
        .await
        .unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::Stop);

    // Observer saw BOTH the initial 429 QuotaFailure snapshot and the recovered 200 header snapshot.
    let snapshots = observed.lock().unwrap();
    assert_eq!(snapshots.len(), 2);
    assert_eq!(snapshots[0].source, GoogleQuotaSource::QuotaFailureError);
    assert_eq!(snapshots[0].status, GoogleQuotaStatus::Exhausted);
    assert_eq!(snapshots[0].retry_after_ms, Some(2_000));
    assert_eq!(snapshots[1].source, GoogleQuotaSource::ResponseHeaders);
    assert_eq!(snapshots[1].status, GoogleQuotaStatus::Ok);
    assert_eq!(snapshots[1].max_used_pct(), Some(30.0));

    // Provider retains the latest snapshot for `oms usage` / `/usage` inspection.
    assert_eq!(provider.last_quota_snapshot(), Some(snapshots[1].clone()));
    // Active quota fetcher inherits the provider's validated configuration and broker.
    let active_req = provider.quota_fetcher().build_http_request().unwrap();
    assert_eq!(
        active_req.url,
        format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash")
    );
}

// ============================================================================
// 5. Flush Boundaries, Signature Isolation, Quota Merging, and Fence Resets
// ============================================================================

#[tokio::test]
async fn unterminated_think_tag_flushes_at_part_boundaries_so_subsequent_text_stays_visible() {
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"unterminated-think-boundary"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Unterminated <think> in part 0 followed by a second text part (part_idx > 0).
    let sse_second_text = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unterm_text",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "<think>leaked reasoning without close" },
                        { "text": "Visible second text part." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, rx) = mpsc::channel(32);
    let res = parse_healed_stream(
        sse_second_text.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events = drain_events(rx).await;
    assert_eq!(
        res.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "leaked reasoning without close".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Visible second text part.".to_owned(),
            },
        ]
    );
    assert!(events.iter().any(|event| matches!(
        event,
        ProviderEvent::TextDelta { delta } if delta == "Visible second text part."
    )));

    // 2. Unterminated <think> followed by a functionCall and then a visible text part.
    let sse_after_call = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unterm_fc",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "<think>plan before tool" },
                        { "functionCall": { "id": "fc_1", "name": "read_file", "args": { "path": "a.rs" } } },
                        { "text": "Visible text after call." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res = parse_healed_stream(
        sse_after_call.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert!(res.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Visible text after call."
    )));

    // 3. Unterminated <think> followed by a native thought part and then a visible text part.
    let sse_after_thought = concat!(
        "data: {\"responseId\":\"gem_unterm_th\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>leaked\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_unterm_th\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\" native\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_unterm_th\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Visible after thought.\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let (tx, _rx) = mpsc::channel(32);
    let res = parse_healed_stream(
        sse_after_thought.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert!(res.assistant_content.iter().any(|block| matches!(
        block,
        ContentBlock::Text { text } if text == "Visible after thought."
    )));
}

#[tokio::test]
async fn unterminated_dsml_envelope_and_harmony_tool_body_reset_at_part_boundaries() {
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"unterminated-envelopes"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // Unterminated DSML envelope in part 0 must not swallow part 1 visible text.
    let sse_dsml = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unterm_dsml",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "<｜DSML｜function_calls><｜DSML｜invoke name=\"bash\">unclosed" },
                        { "text": "Visible after DSML envelope." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_dsml = parse_healed_stream(
        sse_dsml.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_dsml.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible after DSML envelope.".to_owned(),
        }]
    );

    // Unterminated HarmonyToolBody in part 0 must not swallow part 1 visible text.
    let sse_harmony_tool = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unterm_harmony_tool",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "<|channel|>commentary to=functions.bash<|message|>{\"cmd\":\"ls\"}" },
                        { "text": "Visible after Harmony tool body." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_harmony = parse_healed_stream(
        sse_harmony_tool.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_harmony.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible after Harmony tool body.".to_owned(),
        }]
    );
}

#[tokio::test]
async fn dangling_harmony_prefix_flushes_at_eof_and_part_boundary_for_both_strip_modes() {
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"dangling-harmony"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. strip_harmony_tokens = true: dangling <|start|>, <|start|>assistant, <|channel|> at EOF
    //    must fire on_stream_healed with stripped_tokens > 0 even though healer.buffered_len() == 0.
    for prefix in ["<|start|>", "<|start|>assistant", "<|channel|>"] {
        let sse = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_dangling_strip",
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": prefix }] },
                    "finishReason": "STOP"
                }]
            })
        );
        let healed = Arc::new(Mutex::new(Vec::<StreamHealEvent>::new()));
        let healed_writer = Arc::clone(&healed);
        let (tx, _rx) = mpsc::channel(16);
        let res = parse_generate_content_stream_with_guards(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            healing_guards(),
            GoogleStreamHooks::new().with_on_stream_healed(Arc::new(move |event| {
                healed_writer.lock().unwrap().push(*event);
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            res.assistant_content.is_empty(),
            "stripped dangling prefix {prefix:?} must not emit visible prose"
        );
        let stripped_total: usize = healed
            .lock()
            .unwrap()
            .iter()
            .map(|event| event.stripped_tokens)
            .sum();
        assert!(
            stripped_total >= 1,
            "expected on_stream_healed stripped_tokens >= 1 for dangling {prefix:?}"
        );
    }

    // 2. strip_harmony_tokens = true at part boundary: dangling <|start|> in part 0 must NOT
    //    swallow a leading "assistant" word in part 1.
    let sse_boundary = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_dangling_part_boundary",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "<|start|>" },
                        { "text": "assistant confirmed the deployment." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(16);
    let res_boundary = parse_healed_stream(
        sse_boundary.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_boundary.assistant_content,
        vec![ContentBlock::Text {
            text: "assistant confirmed the deployment.".to_owned(),
        }]
    );

    // 3. strip_harmony_tokens = false: dangling Harmony prefixes at EOF must flush verbatim as
    //    visible prose rather than being silently deleted.
    let preserve_cfg = GoogleStreamGuardsConfig::new().with_stream_heal(Some(
        StreamHealConfig::new().with_strip_harmony_tokens(false),
    ));
    for prefix in ["<|start|>", "<|start|>assistant", "<|channel|>"] {
        let sse = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_dangling_preserve",
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": prefix }] },
                    "finishReason": "STOP"
                }]
            })
        );
        let (tx, _rx) = mpsc::channel(16);
        let res = parse_generate_content_stream_with_guards(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            preserve_cfg,
            GoogleStreamHooks::default(),
            &tx,
        )
        .await
        .unwrap();
        assert_eq!(
            res.assistant_content,
            vec![ContentBlock::Text {
                text: prefix.to_owned(),
            }],
            "dangling {prefix:?} must flush as prose when strip_harmony_tokens is false"
        );
    }
}

#[tokio::test]
async fn conflicting_thought_signature_flushes_buffered_healer_bytes_onto_original_signed_part() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"sig-conflict-flush"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // Case 1: Chunk 1 has "a <" with SIG_1 (healer emits "a " and buffers "<"), then Chunk 2
    // (part_idx == 0) has "b" with SIG_2. "<" must flush onto SIG_1, NOT migrate onto SIG_2.
    let sse_text_conflict = concat!(
        "data: {\"responseId\":\"gem_sig_1\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"a <\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_sig_1\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"b\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let replay_store = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res1 = parse_healed_stream(
        sse_text_conflict.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res1.assistant_content,
        vec![ContentBlock::Text {
            text: "a <b".to_owned(),
        }]
    );

    // Replay into next turn and verify exact verbatim (text, thoughtSignature) pairs.
    let mut plan2 = user_plan("gemini-2.5-pro", "first");
    plan2.turn_id = TurnId::new(2);
    plan2.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res1.assistant_content,
        created_at_unix_ms: 1_767_225_600_100,
        injection_receipts: Vec::new(),
    });
    plan2.replay_attachments = res1.replay_attachments;
    let encoded = encode_generate_content_request_with_options(
        &config,
        &plan2,
        &EncodeOptions::new().with_replay_store(&replay_store),
    )
    .unwrap();
    let replayed_parts = encoded.body["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(
        replayed_parts,
        &vec![
            json!({ "text": "a <", "thoughtSignature": "SIG_1" }),
            json!({ "text": "b", "thoughtSignature": "SIG_2" }),
        ]
    );

    // Case 2: Chunk 1 has "a <" with SIG_1, then Chunk 2 has empty text "" with SIG_2.
    // Must flush "<" onto SIG_1 BEFORE handling piece.is_empty().
    let sse_empty_conflict = concat!(
        "data: {\"responseId\":\"gem_sig_2\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"a <\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_sig_2\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let replay_store_empty = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res2 = parse_healed_stream(
        sse_empty_conflict.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&replay_store_empty),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res2.assistant_content,
        vec![ContentBlock::Text {
            text: "a <".to_owned(),
        }]
    );
    let mut plan3 = user_plan("gemini-2.5-pro", "first");
    plan3.turn_id = TurnId::new(2);
    plan3.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: res2.assistant_content,
        created_at_unix_ms: 1_767_225_600_100,
        injection_receipts: Vec::new(),
    });
    plan3.replay_attachments = res2.replay_attachments;
    let encoded_empty = encode_generate_content_request_with_options(
        &config,
        &plan3,
        &EncodeOptions::new().with_replay_store(&replay_store_empty),
    )
    .unwrap();
    let replayed_empty_parts = encoded_empty.body["contents"][1]["parts"]
        .as_array()
        .unwrap();
    assert_eq!(
        replayed_empty_parts,
        &vec![
            json!({ "text": "a <", "thoughtSignature": "SIG_1" }),
            json!({ "text": "", "thoughtSignature": "SIG_2" }),
        ]
    );

    // Case 3: Chunk 1 has "a <|channel|>analysis<|message|>secret" with SIG_1 (parts.last() becomes Thought), then
    // Chunk 2 arrives with visible "b" and SIG_2; SIG_2 must flush InThinkingTag first.
    let sse_think_sig_conflict = concat!(
        "data: {\"responseId\":\"gem_sig_3\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"a <|channel|>analysis<|message|>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_sig_3\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"b\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let (tx, _rx) = mpsc::channel(32);
    let res3 = parse_healed_stream(
        sse_think_sig_conflict.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res3.assistant_content,
        vec![
            ContentBlock::Text {
                text: "a ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "b".to_owned(),
            },
        ]
    );
}

#[tokio::test]
async fn quota_fetcher_recomputes_snapshot_status_when_http_headers_report_exhaustion_or_warning() {
    let clock = Arc::new(FixedClock::new(1_767_225_600_000));
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        // 1. 200 OK per-user monthly quota is Ok (10% used), but HTTP headers report exhausted
        //    requests counter and Retry-After.
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "100".to_owned()),
                ("x-ratelimit-remaining-requests".to_owned(), "0".to_owned()),
                ("retry-after".to_owned(), "25".to_owned()),
            ]),
            body: br#"{"remainingPercentage":90.0,"resetTime":"2026-02-01T00:00:00Z"}"#.to_vec(),
            final_url: format!(
                "https://generativelanguage.googleapis.com{GOOGLE_PER_USER_QUOTA_PATH}"
            ),
            redirect_count: 0,
        }),
        // 2. 200 OK summary bucket is Ok (20% used), but HTTP headers report Warning (85% used).
        Ok(HttpBrokerResponse {
            status: 200,
            headers: BTreeMap::from([
                ("x-ratelimit-limit-tokens".to_owned(), "1000".to_owned()),
                ("x-ratelimit-remaining-tokens".to_owned(), "150".to_owned()),
            ]),
            body: br#"{"buckets":[{"bucketId":"gemini-5h","remainingFraction":0.8}]}"#.to_vec(),
            final_url: format!(
                "https://generativelanguage.googleapis.com{GOOGLE_QUOTA_SUMMARY_PATH}"
            ),
            redirect_count: 0,
        }),
    ]));

    let fetcher = GoogleQuotaFetcher::new(
        base_config("gemini-2.5-pro").with_auth_mode(GoogleAuthMode::OAuthBearer),
        broker,
    )
    .unwrap()
    .with_clock(clock);

    let exhausted_snap = fetcher.fetch_quota().await.unwrap();
    assert_eq!(exhausted_snap.status, GoogleQuotaStatus::Exhausted);
    assert!(exhausted_snap.is_exhausted());
    assert_eq!(exhausted_snap.max_used_pct(), Some(100.0));
    assert_eq!(exhausted_snap.retry_after_ms, Some(25_000));

    let warning_snap = fetcher
        .with_endpoint(GoogleQuotaEndpoint::QuotaSummary { project_id: None })
        .fetch_quota()
        .await
        .unwrap();
    assert_eq!(warning_snap.status, GoogleQuotaStatus::Warning);
    assert!(!warning_snap.is_exhausted());
    assert_eq!(warning_snap.max_used_pct(), Some(85.0));
}

#[test]
fn rate_limit_counter_headers_round_remaining_percentage_to_tenths_without_float_drift() {
    let now_ms = 1_767_225_600_000_u64;
    let affinity = ProviderAccountAffinity::new("acct-tenths").unwrap();

    for (limit, remaining, expected_used, expected_rem, expected_status) in [
        ("1000", "1", 99.9, 0.1, GoogleQuotaStatus::Warning),
        ("1000", "3", 99.7, 0.3, GoogleQuotaStatus::Warning),
        ("1000", "999", 0.1, 99.9, GoogleQuotaStatus::Ok),
    ] {
        let headers = BTreeMap::from([
            ("x-ratelimit-limit-requests".to_owned(), limit.to_owned()),
            (
                "x-ratelimit-remaining-requests".to_owned(),
                remaining.to_owned(),
            ),
        ]);
        let snap = parse_google_rate_limit_headers(&headers, affinity.clone(), now_ms, Some(200))
            .expect("counter headers must parse");
        assert_eq!(snap.windows.len(), 1);
        assert_eq!(
            snap.windows[0].used_pct,
            Some(expected_used),
            "limit={limit} remaining={remaining}"
        );
        assert_eq!(
            snap.windows[0].remaining_pct,
            Some(expected_rem),
            "limit={limit} remaining={remaining}"
        );
        assert_eq!(snap.windows[0].status, expected_status);
    }
}

#[tokio::test]
async fn harmony_leak_scanner_enforces_commonmark_three_space_fence_indent_limit() {
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"fence-indent-limit"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. 4-space indented ``` and tab-indented ``` are indented code blocks (NOT fences), so
    //    subsequent Harmony prose leaks MUST still trigger on_harmony_leak.
    for fake_fence_line in ["    ```rust\n", "\t```rust\n"] {
        let payload = format!("{fake_fence_line}<|start|>assistant\n");
        let sse = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_indent_fence",
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": payload }] },
                    "finishReason": "STOP"
                }]
            })
        );
        let leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let leaks_writer = Arc::clone(&leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            healing_guards(),
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                leaks_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !leaks.lock().unwrap().is_empty(),
            "line {fake_fence_line:?} must not open a fence and suppress on_harmony_leak"
        );
    }

    // 2. 3-space indented ``` IS a legal CommonMark fence; a 4-space indented ``` inside it does
    //    NOT close it, while a 3-space indented ``` closes it so later leaks fire.
    let valid_fence_payload = concat!(
        "   ```rust\n",
        "let inside_one = \"<|start|>\";\n",
        "    ```\n",
        "let still_inside = \"<|channel|>\";\n",
        "   ```\n",
        "After close: <|end|>\n"
    );
    let sse_valid = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_valid_fence_3sp",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": valid_fence_payload }] },
                "finishReason": "STOP"
            }]
        })
    );
    let leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let leaks_writer = Arc::clone(&leaks);
    let (tx, _rx) = mpsc::channel(16);
    parse_generate_content_stream_with_guards(
        sse_valid.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
            leaks_writer.lock().unwrap().push(leak.clone());
        })),
        &tx,
    )
    .await
    .unwrap();
    let seen_tokens: Vec<String> = leaks
        .lock()
        .unwrap()
        .iter()
        .flat_map(|leak| leak.signals.iter().map(|sig| sig.text.clone()))
        .collect();
    assert_eq!(seen_tokens, vec!["<|end|>".to_owned()]);
}

fn replay_encoded_model_parts(
    config: &GoogleGeminiConfig,
    result: &ProviderTurnResult,
    replay_store: &InMemoryReplayPayloadStore,
) -> Vec<Value> {
    let mut followup_plan = user_plan(&config.model, "first");
    followup_plan.turn_id = TurnId::new(2);
    followup_plan.messages.push(CanonicalMessage {
        entry_id: 2,
        parent_entry_id: Some(1),
        turn_id: TurnId::new(1),
        role: MessageRole::Assistant,
        content: result.assistant_content.clone(),
        created_at_unix_ms: 1_767_225_600_100,
        injection_receipts: Vec::new(),
    });
    followup_plan.replay_attachments = result.replay_attachments.clone();
    let encoded = encode_generate_content_request_with_options(
        config,
        &followup_plan,
        &EncodeOptions::new().with_replay_store(replay_store),
    )
    .unwrap();
    encoded.body["contents"][1]["parts"]
        .as_array()
        .unwrap()
        .clone()
}

#[tokio::test]
async fn healed_thinking_never_coalesces_with_native_signed_thought_parts_in_either_direction() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"thought-origin-isolation"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // Signed native thought followed by leaked <think> block in a visible text part.
    let sse_native_then_think = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_native_then_think",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": "Native plan.", "thoughtSignature": "SIG_NATIVE" },
                        { "text": "<think>leaked reasoning</think>Visible answer." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let store_native_first = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_native_first = parse_healed_stream(
        sse_native_then_think.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_native_first),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_native_first.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Native plan.".to_owned(),
                signature: Some("SIG_NATIVE".to_owned()),
            },
            ContentBlock::Reasoning {
                text: "leaked reasoning".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Visible answer.".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_native_first, &store_native_first),
        vec![
            json!({ "thought": true, "text": "Native plan.", "thoughtSignature": "SIG_NATIVE" }),
            json!({ "text": "Visible answer." }),
        ]
    );

    // Signed native thought followed by leaked Harmony analysis block in a visible text part.
    let sse_native_then_harmony = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_native_then_harmony",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": "Native plan.", "thoughtSignature": "SIG_NATIVE" },
                        { "text": "<|channel|>analysis<|message|>leaked harmony<|end|><|start|>assistant<|channel|>final<|message|>Clean answer." }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let store_harmony = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_harmony = parse_healed_stream(
        sse_native_then_harmony.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_harmony),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_harmony.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Native plan.".to_owned(),
                signature: Some("SIG_NATIVE".to_owned()),
            },
            ContentBlock::Reasoning {
                text: "leaked harmony".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Clean answer.".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_harmony, &store_harmony),
        vec![
            json!({ "thought": true, "text": "Native plan.", "thoughtSignature": "SIG_NATIVE" }),
            json!({ "text": "Clean answer." }),
        ]
    );

    // Symmetric direction: healed <think> followed in the next chunk by a signed native thought.
    let sse_healed_then_signed_native = concat!(
        "data: {\"responseId\":\"gem_healed_then_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>leaked reasoning</think>\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_healed_then_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"Native thought.\",\"thoughtSignature\":\"SIG_NATIVE\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_healed_then_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Final reply.\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_healed_first = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_healed_first = parse_healed_stream(
        sse_healed_then_signed_native.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_healed_first),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_healed_first.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "leaked reasoning".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "Native thought.".to_owned(),
                signature: Some("SIG_NATIVE".to_owned()),
            },
            ContentBlock::Text {
                text: "Final reply.".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_healed_first, &store_healed_first),
        vec![
            json!({ "thought": true, "text": "Native thought.", "thoughtSignature": "SIG_NATIVE" }),
            json!({ "text": "Final reply." }),
        ]
    );

    // Multi-chunk native thought following an unterminated healed <think> coalesces only with
    // itself and never attaches its signature onto leaked text.
    let sse_unterminated_healed_then_split_native = concat!(
        "data: {\"responseId\":\"gem_split_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>leaked draft\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_split_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"Native part one \"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_split_native\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"part two.\",\"thoughtSignature\":\"SIG_SPLIT\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_split = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_split = parse_healed_stream(
        sse_unterminated_healed_then_split_native.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_split),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_split.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "leaked draft".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "Native part one part two.".to_owned(),
                signature: Some("SIG_SPLIT".to_owned()),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_split, &store_split),
        vec![
            json!({
                "thought": true,
                "text": "Native part one "
            }),
            json!({
                "thought": true,
                "text": "part two.",
                "thoughtSignature": "SIG_SPLIT"
            }),
        ]
    );
}

#[tokio::test]
async fn distinct_text_part_starting_with_healer_buffered_bytes_preserves_signature_boundaries() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"buffered-part-boundaries"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // Signed part followed by an unsigned distinct part whose entire prefix is held back by the
    // healer must never coalesce into the signed part at EOF flush.
    for buffered_prefix in ["<", "<t", "`", "~~~"] {
        let sse = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_buf_unsigned_second",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "Signed", "thoughtSignature": "SIG_1" },
                            { "text": buffered_prefix }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let store = InMemoryReplayPayloadStore::new();
        let (tx, _rx) = mpsc::channel(32);
        let res = parse_healed_stream(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            Some(&store),
            &tx,
        )
        .await
        .unwrap();
        assert_eq!(
            res.assistant_content,
            vec![ContentBlock::Text {
                text: format!("Signed{buffered_prefix}"),
            }],
            "prefix={buffered_prefix:?}"
        );
        assert_eq!(
            replay_encoded_model_parts(&config, &res, &store),
            vec![
                json!({ "text": "Signed", "thoughtSignature": "SIG_1" }),
                json!({ "text": buffered_prefix }),
            ],
            "prefix={buffered_prefix:?}"
        );
    }

    // Unsigned part followed by a signed distinct part starting with held-back bytes must keep the
    // signature strictly on the second part.
    let sse_unsigned_then_signed_buf = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_buf_signed_second",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Unsigned" },
                        { "text": "<t", "thoughtSignature": "SIG_2" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let store_signed_second = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_signed_second = parse_healed_stream(
        sse_unsigned_then_signed_buf.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_signed_second),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_signed_second, &store_signed_second),
        vec![
            json!({ "text": "Unsigned" }),
            json!({ "text": "<t", "thoughtSignature": "SIG_2" }),
        ]
    );

    // Unsigned part followed by a signed distinct part carrying only a stripped Harmony channel
    // header must attach the signature to a fresh empty part, never onto the unsigned first part.
    let sse_unsigned_then_harmony_sig = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_buf_harmony_sig",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Unsigned" },
                        { "text": "<|channel|>final", "thoughtSignature": "SIG_2" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let store_harmony_sig = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_harmony_sig = parse_healed_stream(
        sse_unsigned_then_harmony_sig.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_harmony_sig),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_harmony_sig, &store_harmony_sig),
        vec![
            json!({ "text": "Unsigned" }),
            json!({ "text": "", "thoughtSignature": "SIG_2" }),
        ]
    );

    // Across streaming chunks: signed first part + buffered second part followed by continuation
    // chunk must emit "<test" as its own unsigned second part, never merging into signed first.
    let sse_cross_chunk_unsigned = concat!(
        "data: {\"responseId\":\"gem_cross_chunk_unsigned\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Signed\",\"thoughtSignature\":\"SIG_1\"},{\"text\":\"<t\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cross_chunk_unsigned\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"est\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_cross_unsigned = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_cross_unsigned = parse_healed_stream(
        sse_cross_chunk_unsigned.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_cross_unsigned),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_cross_unsigned, &store_cross_unsigned),
        vec![
            json!({ "text": "Signed", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<test" }),
        ]
    );

    // Across streaming chunks when the continuation carries its own thoughtSignature: the buffered
    // second part combines into "<test" under SIG_2 without colliding with the signed first part.
    let sse_cross_chunk_signed = concat!(
        "data: {\"responseId\":\"gem_cross_chunk_signed\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Signed\",\"thoughtSignature\":\"SIG_1\"},{\"text\":\"<t\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cross_chunk_signed\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"est\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_cross_signed = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_cross_signed = parse_healed_stream(
        sse_cross_chunk_signed.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_cross_signed),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_cross_signed, &store_cross_signed),
        vec![
            json!({ "text": "Signed", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<test", "thoughtSignature": "SIG_2" }),
        ]
    );

    // Across streaming chunks, a trailing empty text carrier supplies SIG_2 while the second
    // part still has held-back healer bytes. The unsigned text coalesces canonically, and SIG_2
    // replays verbatim on its own empty carrier without bleeding onto that text.
    let sse_cross_chunk_empty_sig = concat!(
        "data: {\"responseId\":\"gem_cross_empty_sig\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Unsigned\"},{\"text\":\"<t\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cross_empty_sig\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_cross_empty = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_cross_empty = parse_healed_stream(
        sse_cross_chunk_empty_sig.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_cross_empty),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_cross_empty, &store_cross_empty),
        vec![
            json!({ "text": "Unsigned<t" }),
            json!({ "text": "", "thoughtSignature": "SIG_2" }),
        ]
    );
}

#[tokio::test(start_paused = true)]
async fn non_rate_limit_errors_with_retry_info_do_not_fabricate_exhausted_quota_snapshots() {
    let now_ms = 1_767_225_600_000_u64;
    let affinity = ProviderAccountAffinity::new("acct-transient-overload").unwrap();

    // Transient non-429 gRPC/REST errors with RetryInfo and no rate-limit headers must return None
    // instead of fabricating a 100%-exhausted QuotaFailureError snapshot.
    for (status_code, rpc_status) in [
        (503_u16, "UNAVAILABLE"),
        (504_u16, "DEADLINE_EXCEEDED"),
        (409_u16, "ABORTED"),
    ] {
        let body = json!({
            "error": {
                "code": status_code,
                "status": rpc_status,
                "message": "Transient backend overload",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "5s"
                }]
            }
        });
        let raw_body = serde_json::to_vec(&body).unwrap();

        assert_eq!(
            parse_google_quota_error_body(
                &raw_body,
                &BTreeMap::new(),
                affinity.clone(),
                now_ms,
                status_code,
            ),
            None,
            "status={status_code} rpc_status={rpc_status} must not fabricate QuotaFailureError"
        );

        // When healthy rate-limit headers accompany the transient error, preserve the header
        // snapshot verbatim without upgrading status to Exhausted or 100% utilization.
        let healthy_headers = BTreeMap::from([
            ("x-ratelimit-limit-requests".to_owned(), "100".to_owned()),
            ("x-ratelimit-remaining-requests".to_owned(), "85".to_owned()),
        ]);
        let header_snap = parse_google_quota_error_body(
            &raw_body,
            &healthy_headers,
            affinity.clone(),
            now_ms,
            status_code,
        )
        .expect("healthy rate-limit headers should still be preserved");
        assert_eq!(header_snap.source, GoogleQuotaSource::ResponseHeaders);
        assert_eq!(header_snap.status, GoogleQuotaStatus::Ok);
        assert!(!header_snap.is_exhausted());
        assert_eq!(header_snap.max_used_pct(), Some(15.0));

        // When only Retry-After header accompanies a non-429 error, keep non-exhausted Warning
        // with unknown utilization rather than fabricated 100% exhaustion.
        let retry_headers = BTreeMap::from([("retry-after".to_owned(), "3".to_owned())]);
        let retry_snap = parse_google_quota_error_body(
            &raw_body,
            &retry_headers,
            affinity.clone(),
            now_ms,
            status_code,
        )
        .expect("Retry-After header should still be parsed");
        assert_eq!(retry_snap.source, GoogleQuotaSource::ResponseHeaders);
        assert_eq!(retry_snap.status, GoogleQuotaStatus::Warning);
        assert!(!retry_snap.is_exhausted());
        assert_eq!(retry_snap.max_used_pct(), None);
    }

    // Genuine HTTP 429 carrying only RetryInfo (or non-429 carrying explicit RESOURCE_EXHAUSTED or
    // QuotaFailure violations) still produces an Exhausted QuotaFailureError snapshot.
    let retry_only_429 = json!({
        "error": {
            "code": 429,
            "message": "Rate limited",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "7s"
            }]
        }
    });
    let snap_429 = parse_google_quota_error_body(
        &serde_json::to_vec(&retry_only_429).unwrap(),
        &BTreeMap::new(),
        affinity.clone(),
        now_ms,
        429,
    )
    .expect("HTTP 429 with RetryInfo must still record Exhausted QuotaFailureError");
    assert_eq!(snap_429.source, GoogleQuotaSource::QuotaFailureError);
    assert_eq!(snap_429.status, GoogleQuotaStatus::Exhausted);
    assert_eq!(snap_429.retry_after_ms, Some(7_000));

    let explicit_violation_503 = json!({
        "error": {
            "code": 503,
            "status": "UNAVAILABLE",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{
                    "quotaId": "RequestsPerMinute",
                    "quotaValue": "60"
                }]
            }]
        }
    });
    let snap_violation = parse_google_quota_error_body(
        &serde_json::to_vec(&explicit_violation_503).unwrap(),
        &BTreeMap::new(),
        affinity,
        now_ms,
        503,
    )
    .expect("explicit QuotaFailure violations must still record Exhausted");
    assert_eq!(snap_violation.source, GoogleQuotaSource::QuotaFailureError);
    assert_eq!(snap_violation.status, GoogleQuotaStatus::Exhausted);

    // End-to-end provider flow: a transient 503 UNAVAILABLE with RetryInfo during retry must not
    // poison last_quota_snapshot or notify quota_observer with a fabricated Exhausted snapshot.
    let clock = Arc::new(FixedClock::new(now_ms));
    let observed = Arc::new(Mutex::new(Vec::<GoogleQuotaSnapshot>::new()));
    let observed_writer = Arc::clone(&observed);
    let overload_503_body = json!({
        "error": {
            "code": 503,
            "status": "UNAVAILABLE",
            "message": "Service temporarily overloaded",
            "details": [{
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "1s"
            }]
        }
    });
    let broker = Arc::new(QueuedHttpBroker::new(vec![
        Ok(sse_ok_with_headers(
            "gem_healthy_turn",
            "Healthy",
            BTreeMap::from([
                ("x-ratelimit-limit-requests".to_owned(), "100".to_owned()),
                ("x-ratelimit-remaining-requests".to_owned(), "80".to_owned()),
            ]),
        )),
        Ok(HttpBrokerResponse {
            status: 503,
            headers: BTreeMap::new(),
            body: serde_json::to_vec(&overload_503_body).unwrap(),
            final_url: format!(
                "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
            ),
            redirect_count: 0,
        }),
        Ok(sse_ok_with_headers(
            "gem_recovered_turn",
            "Recovered",
            BTreeMap::new(),
        )),
    ]));
    let provider = GoogleGeminiProvider::new(
        base_config("gemini-2.5-flash").with_retry_policy(
            RetryPolicy::default()
                .with_max_attempts(2)
                .with_base_delay(Duration::from_millis(25)),
        ),
        broker,
    )
    .unwrap()
    .with_clock(clock)
    .with_quota_observer(Arc::new(move |snapshot| {
        observed_writer.lock().unwrap().push(snapshot.clone());
    }));

    let (tx_first, _rx_first) = mpsc::channel(16);
    provider
        .stream_turn_typed(user_plan("gemini-2.5-flash", "turn one"), tx_first)
        .await
        .unwrap();

    let (tx_second, _rx_second) = mpsc::channel(16);
    let recovered = provider
        .stream_turn_typed(user_plan("gemini-2.5-flash", "turn two"), tx_second)
        .await
        .unwrap();
    assert_eq!(recovered.finish_reason, ProviderFinishReason::Stop);

    let snapshots = observed.lock().unwrap();
    assert_eq!(snapshots.len(), 1);
    assert_eq!(snapshots[0].source, GoogleQuotaSource::ResponseHeaders);
    assert_eq!(snapshots[0].status, GoogleQuotaStatus::Ok);
    assert_eq!(snapshots[0].max_used_pct(), Some(20.0));
    assert_eq!(provider.last_quota_snapshot(), Some(snapshots[0].clone()));
}

#[tokio::test]
async fn rolling_harmony_scanner_resets_at_text_and_thought_part_boundaries_even_without_healer() {
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"harmony-scanner-part-reset"),
        compatibility_key: base_config("gemini-2.5-flash").compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    let guard_modes = [
        healing_guards(),
        GoogleStreamGuardsConfig::new().with_stream_heal(None),
    ];

    for guards in guard_modes {
        // Unclosed code fence in part 0 must not suppress on_harmony_leak in part 1.
        let sse_unclosed_fence = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_fence_part_reset",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "```rust\nlet sample = 1;" },
                            { "text": "<|start|>assistant" }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let leaks_writer = Arc::clone(&leaks);
        let (tx, _rx) = mpsc::channel(16);
        let unclosed_fence_result = parse_generate_content_stream_with_guards(
            sse_unclosed_fence.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            guards,
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                leaks_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !leaks.lock().unwrap().is_empty(),
            "unclosed fence in part 0 must not suppress Harmony leak in part 1 (healer={:?})",
            guards.stream_heal.is_some()
        );
        if guards.stream_heal.is_some() {
            assert_eq!(
                unclosed_fence_result.assistant_content,
                vec![ContentBlock::Text {
                    text: "```rust\nlet sample = 1;".to_owned(),
                }],
                "unclosed fence in part 0 must not leave StreamMarkupHealer stuck in code mode"
            );
        }

        // Trailing partial prefix "<|st" in part 0 must not join with "art|>" in separate part 1.
        let sse_split_parts_tail = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_tail_part_reset",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "prefix <|st" },
                            { "text": "art|> suffix" }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let spurious_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let spurious_writer = Arc::clone(&spurious_leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse_split_parts_tail.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            guards,
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                spurious_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            spurious_leaks.lock().unwrap().is_empty(),
            "partial Harmony prefix must not concatenate across separate text parts (healer={:?})",
            guards.stream_heal.is_some()
        );

        // Partial fence line prefix "```" in part 0 must not merge with "\n" in part 1 to open a
        // fence and hide a Harmony leak.
        let sse_line_prefix_reset = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_line_prefix_reset",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "```" },
                            { "text": "\n<|start|>assistant" }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let prefix_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let prefix_writer = Arc::clone(&prefix_leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse_line_prefix_reset.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            guards,
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                prefix_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !prefix_leaks.lock().unwrap().is_empty(),
            "line_prefix must reset across text part boundaries (healer={:?})",
            guards.stream_heal.is_some()
        );

        // Unclosed fence before a functionCall or conflicting thoughtSignature resets scanner.
        let sse_across_call = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_fence_before_call",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "```rust\nunclosed" },
                            { "functionCall": { "id": "fc_reset", "name": "read_file", "args": { "path": "a.rs" } } },
                            { "text": "<|start|>assistant" }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let call_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let call_writer = Arc::clone(&call_leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse_across_call.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            guards,
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                call_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !call_leaks.lock().unwrap().is_empty(),
            "scanner must reset before functionCall (healer={:?})",
            guards.stream_heal.is_some()
        );

        let sse_sig_conflict_fence = concat!(
            "data: {\"responseId\":\"gem_sig_fence\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"```rust\\nunclosed\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
            "data: {\"responseId\":\"gem_sig_fence\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|start|>assistant\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
        );
        let sig_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let sig_writer = Arc::clone(&sig_leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse_sig_conflict_fence.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            guards,
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                sig_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !sig_leaks.lock().unwrap().is_empty(),
            "scanner must reset on conflicting thoughtSignature (healer={:?})",
            guards.stream_heal.is_some()
        );
    }

    // Non-coalescing native thought boundaries reset thinking_harmony_scanner: unclosed fence in
    // thought part 0 does not mask part 1, and split prefixes across distinct thought parts or
    // conflicting signatures do not fabricate a spurious leak.
    let sse_thought_fence_reset = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_thought_fence_reset",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": "```rust\nunclosed" },
                        { "thought": true, "text": "<|start|>assistant" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let thought_fence_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let thought_fence_writer = Arc::clone(&thought_fence_leaks);
    let (tx, _rx) = mpsc::channel(16);
    parse_generate_content_stream_with_guards(
        sse_thought_fence_reset.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
            thought_fence_writer.lock().unwrap().push(leak.clone());
        })),
        &tx,
    )
    .await
    .unwrap();
    assert!(!thought_fence_leaks.lock().unwrap().is_empty());

    let sse_thought_split_non_coalescing = concat!(
        "data: {\"responseId\":\"gem_thought_sig_split\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"<|st\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_thought_sig_split\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"art|>\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let thought_spurious = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let thought_spurious_writer = Arc::clone(&thought_spurious);
    let (tx, _rx) = mpsc::channel(16);
    parse_generate_content_stream_with_guards(
        sse_thought_split_non_coalescing.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
            thought_spurious_writer.lock().unwrap().push(leak.clone());
        })),
        &tx,
    )
    .await
    .unwrap();
    assert!(thought_spurious.lock().unwrap().is_empty());

    // Coalescing native thought deltas across chunks continue detecting split Harmony tokens.
    let sse_thought_split_coalescing = concat!(
        "data: {\"responseId\":\"gem_thought_coalesce\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"<|st\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_thought_coalesce\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"art|>\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let thought_coalesced_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let thought_coalesced_writer = Arc::clone(&thought_coalesced_leaks);
    let (tx, _rx) = mpsc::channel(16);
    parse_generate_content_stream_with_guards(
        sse_thought_split_coalescing.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
            thought_coalesced_writer.lock().unwrap().push(leak.clone());
        })),
        &tx,
    )
    .await
    .unwrap();
    assert!(!thought_coalesced_leaks.lock().unwrap().is_empty());

    // Cross-origin thought boundaries (healed -> native and native -> healed) also reset
    // thinking_harmony_scanner so an unclosed fence in one never suppresses leaks in the other.
    for sse_cross_origin in [
        concat!(
            "data: {\"responseId\":\"gem_healed_fence_native_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>```rust\\nunclosed</think>\"}]}}]}\n\n",
            "data: {\"responseId\":\"gem_healed_fence_native_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"<|start|>assistant\"}]},\"finishReason\":\"STOP\"}]}\n\n"
        ),
        concat!(
            "data: {\"responseId\":\"gem_native_fence_healed_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":\"```rust\\nunclosed\"}]}}]}\n\n",
            "data: {\"responseId\":\"gem_native_fence_healed_leak\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think><|start|>assistant</think>\"}]},\"finishReason\":\"STOP\"}]}\n\n"
        ),
    ] {
        let cross_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
        let cross_writer = Arc::clone(&cross_leaks);
        let (tx, _rx) = mpsc::channel(16);
        parse_generate_content_stream_with_guards(
            sse_cross_origin.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            healing_guards(),
            GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
                cross_writer.lock().unwrap().push(leak.clone());
            })),
            &tx,
        )
        .await
        .unwrap();
        assert!(
            !cross_leaks.lock().unwrap().is_empty(),
            "cross-origin thought boundary must reset thinking_harmony_scanner"
        );
    }
}

#[tokio::test]
async fn stream_markup_healer_resets_code_fence_inline_code_indent_and_escape_state_across_part_boundaries()
 {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"healer-reset-part-boundaries"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Unclosed Markdown code fence in part 0 must NOT bypass healing of <think>, Harmony
    //    control tokens, or DSML envelopes in part 1 (directly adjacent, across functionCall,
    //    across native thought: true, across conflicting thoughtSignature, or across a distinct
    //    unsigned part following a signed text part).
    let leaked_payloads: &[(&str, &str, Option<&str>, &str)] = &[
        (
            "think_tag",
            "<think>hidden plan</think>Clean answer",
            Some("hidden plan"),
            "Clean answer",
        ),
        (
            "harmony_header",
            "<|start|>assistant<|channel|>final<|message|>Clean answer",
            None,
            "Clean answer",
        ),
        (
            "dsml_envelope",
            "<｜DSML｜function_calls><｜DSML｜invoke name=\"read_file\"/></｜DSML｜function_calls>Clean answer",
            None,
            "Clean answer",
        ),
    ];

    for &(label, leaked_part, expected_reasoning, expected_text) in leaked_payloads {
        // Adjacent distinct parts in one chunk
        let sse_adjacent = format!(
            "data: {}\n\n",
            json!({
                "responseId": "gem_unclosed_fence_adj",
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            { "text": "```rust\nlet sample = 1;" },
                            { "text": leaked_part }
                        ]
                    },
                    "finishReason": "STOP"
                }]
            })
        );
        let (tx, mut rx) = mpsc::channel(32);
        let res = parse_healed_stream(
            sse_adjacent.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            &tx,
        )
        .await
        .unwrap();
        let expected_blocks = if let Some(thought) = expected_reasoning {
            vec![
                ContentBlock::Text {
                    text: "```rust\nlet sample = 1;".to_owned(),
                },
                ContentBlock::Reasoning {
                    text: thought.to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: expected_text.to_owned(),
                },
            ]
        } else {
            vec![ContentBlock::Text {
                text: format!("```rust\nlet sample = 1;{expected_text}"),
            }]
        };
        assert_eq!(res.assistant_content, expected_blocks, "adjacent {label}");

        let mut streamed_text = String::new();
        while let Ok(event) = rx.try_recv() {
            if let ProviderEvent::TextDelta { delta } = event {
                streamed_text.push_str(&delta);
            }
        }
        assert!(
            !streamed_text.contains("<think>")
                && !streamed_text.contains("<|start|>")
                && !streamed_text.contains("DSML"),
            "leaked markup reached TextDelta for adjacent {label}: {streamed_text:?}"
        );
    }

    // Across functionCall, native thought: true, conflicting thoughtSignature, and distinct
    // unsigned part (`part_idx == 1`) after a signed unclosed fence.
    let sse_across_call = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unclosed_fence_call",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "```rust\nlet sample = 1;" },
                        { "functionCall": { "id": "fc_1", "name": "read_file", "args": { "path": "a.rs" } } },
                        { "text": "<|start|>assistant<|channel|>final<|message|>After call" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_call = parse_healed_stream(
        sse_across_call.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(res_call.assistant_content.len(), 3);
    assert_eq!(
        res_call.assistant_content[2],
        ContentBlock::Text {
            text: "After call".to_owned(),
        }
    );

    let sse_across_thought = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unclosed_fence_thought",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "```rust\nlet sample = 1;" },
                        { "thought": true, "text": "Native check." },
                        { "text": "<think>leaked</think>After thought" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_thought = parse_healed_stream(
        sse_across_thought.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_thought.assistant_content,
        vec![
            ContentBlock::Text {
                text: "```rust\nlet sample = 1;".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "Native check.".to_owned(),
                signature: None,
            },
            ContentBlock::Reasoning {
                text: "leaked".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "After thought".to_owned(),
            },
        ]
    );

    for (case_name, sse_sig_boundary) in [
        (
            "conflicting_signature",
            concat!(
                "data: {\"responseId\":\"gem_fence_sig_conflict\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"```rust\\nlet sample = 1;\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
                "data: {\"responseId\":\"gem_fence_sig_conflict\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|start|>assistant<|channel|>final<|message|>After conflict\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
            ),
        ),
        (
            "distinct_unsigned_part_after_signed",
            "data: {\"responseId\":\"gem_fence_sig_unsigned\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"```rust\\nlet sample = 1;\",\"thoughtSignature\":\"SIG_1\"},{\"text\":\"<|start|>assistant<|channel|>final<|message|>After conflict\"}]},\"finishReason\":\"STOP\"}]}\n\n",
        ),
    ] {
        let (tx, _rx) = mpsc::channel(32);
        let res_sig = parse_healed_stream(
            sse_sig_boundary.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            &tx,
        )
        .await
        .unwrap();
        assert_eq!(
            res_sig.assistant_content,
            vec![ContentBlock::Text {
                text: "```rust\nlet sample = 1;After conflict".to_owned(),
            }],
            "{case_name}"
        );
    }

    // 2. Unclosed inline backtick span in part 0 must reset before part 1 so leaked tags/tokens
    //    heal cleanly.
    let sse_unclosed_inline = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_unclosed_inline_reset",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "See `unclosed_identifier" },
                        { "text": "<think>secret inline</think><|start|>assistantClean prose" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_inline = parse_healed_stream(
        sse_unclosed_inline.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_inline.assistant_content,
        vec![
            ContentBlock::Text {
                text: "See `unclosed_identifier".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret inline".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Clean prose".to_owned(),
            },
        ]
    );

    // 3. Part 0 ending without '\n' must reset line_indent to Some(0) so column-0 ```thinking in
    //    part 1 heals properly.
    let sse_no_newline = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_no_newline_reset",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Part zero without trailing newline" },
                        { "text": "```thinking\ncolumn zero reasoning\n```\nFinal answer" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_no_nl = parse_healed_stream(
        sse_no_newline.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_no_nl.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Part zero without trailing newline".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "column zero reasoning\n".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "\nFinal answer".to_owned(),
            },
        ]
    );

    // 4. Part 0 ending with a trailing odd backslash must reset escaped = false so leading
    //    backticks in part 1 neither break ```thinking healing nor corrupt inline code spans.
    let sse_trailing_backslash_fenced = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_backslash_fenced",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Path ends with \\" },
                        { "text": "```thinking\nbackslash thought\n```\nAnswer" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_bs_fenced = parse_healed_stream(
        sse_trailing_backslash_fenced.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_bs_fenced.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Path ends with \\".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "backslash thought\n".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "\nAnswer".to_owned(),
            },
        ]
    );

    let sse_trailing_backslash_inline = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_backslash_inline",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "Path ends with \\" },
                        { "text": "`<think>literal code</think>`" }
                    ]
                },
                "finishReason": "STOP"
            }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let res_bs_inline = parse_healed_stream(
        sse_trailing_backslash_inline.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_bs_inline.assistant_content,
        vec![ContentBlock::Text {
            text: "Path ends with \\`<think>literal code</think>`".to_owned(),
        }]
    );
}

#[tokio::test]
async fn deferred_thought_signature_waits_through_open_thinking_and_non_prose_healer_states() {
    struct SplitSignatureCase<'a> {
        label: &'a str,
        chunks: &'a [&'a str],
        expected_content: Vec<ContentBlock>,
        expected_replayed: Vec<Value>,
    }

    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"deferred-sig-non-prose"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // Helper comparing split chunks (where chunk 1 carries SIG_1 while entering a non-prose
    // healer state with an empty lookahead buffer) directly against an unsplit single chunk.
    let split_vs_unsplit_cases = [
        SplitSignatureCase {
            label: "in_thinking_tag_two_chunks",
            chunks: &["<think>secret", " more</think>Answer"],
            expected_content: vec![
                ContentBlock::Reasoning {
                    text: "secret more".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Answer".to_owned(),
                },
            ],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "in_thinking_tag_three_chunks",
            chunks: &["<think>step 1", " step 2", "</think>Answer"],
            expected_content: vec![
                ContentBlock::Reasoning {
                    text: "step 1 step 2".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Answer".to_owned(),
                },
            ],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "in_fenced_thinking",
            chunks: &["```thinking\nsecret\n", "more\n```\nAnswer"],
            expected_content: vec![
                ContentBlock::Reasoning {
                    text: "secret\nmore\n".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "\nAnswer".to_owned(),
                },
            ],
            expected_replayed: vec![json!({ "text": "\nAnswer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "harmony_after_start",
            chunks: &["<|start|>", "assistant<|channel|>final<|message|>Answer"],
            expected_content: vec![ContentBlock::Text {
                text: "Answer".to_owned(),
            }],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "harmony_after_assistant",
            chunks: &["<|start|>assistant", "<|channel|>final<|message|>Answer"],
            expected_content: vec![ContentBlock::Text {
                text: "Answer".to_owned(),
            }],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "harmony_channel_header_empty_buf",
            chunks: &["<|channel|>", "final<|message|>Answer"],
            expected_content: vec![ContentBlock::Text {
                text: "Answer".to_owned(),
            }],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "harmony_tool_body",
            chunks: &[
                "<|channel|>commentary to=functions.read<|message|>{\"p\":1}",
                "<|end|>Answer",
            ],
            expected_content: vec![ContentBlock::Text {
                text: "Answer".to_owned(),
            }],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "dsml_envelope",
            chunks: &[
                "<｜DSML｜function_calls><｜DSML｜invoke name=\"read\"/>",
                "</｜DSML｜function_calls>Answer",
            ],
            expected_content: vec![ContentBlock::Text {
                text: "Answer".to_owned(),
            }],
            expected_replayed: vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })],
        },
        SplitSignatureCase {
            label: "unterminated_thinking_eof_preserves_signature",
            chunks: &["<think>secret", " still open"],
            expected_content: vec![ContentBlock::Reasoning {
                text: "secret still open".to_owned(),
                signature: None,
            }],
            expected_replayed: vec![json!({ "text": "", "thoughtSignature": "SIG_1" })],
        },
    ];

    for case in &split_vs_unsplit_cases {
        let label = case.label;
        let mut split_sse = String::new();
        for (idx, chunk_text) in case.chunks.iter().enumerate() {
            let is_last = idx + 1 == case.chunks.len();
            let part = if idx == 0 {
                json!({ "text": chunk_text, "thoughtSignature": "SIG_1" })
            } else {
                json!({ "text": chunk_text })
            };
            let candidate = if is_last {
                json!({ "content": { "role": "model", "parts": [part] }, "finishReason": "STOP" })
            } else {
                json!({ "content": { "role": "model", "parts": [part] } })
            };
            writeln!(
                split_sse,
                "data: {}\n",
                json!({ "responseId": format!("gem_split_{label}"), "candidates": [candidate] })
            )
            .unwrap();
        }

        let unsplit_text = case.chunks.concat();
        let unsplit_sse = format!(
            "data: {}\n\n",
            json!({
                "responseId": format!("gem_unsplit_{label}"),
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": unsplit_text, "thoughtSignature": "SIG_1" }] },
                    "finishReason": "STOP"
                }]
            })
        );

        let split_store = InMemoryReplayPayloadStore::new();
        let (tx_split, _rx_split) = mpsc::channel(32);
        let split_res = parse_healed_stream(
            split_sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            Some(&split_store),
            &tx_split,
        )
        .await
        .unwrap();

        let unsplit_store = InMemoryReplayPayloadStore::new();
        let (tx_unsplit, _rx_unsplit) = mpsc::channel(32);
        let unsplit_res = parse_healed_stream(
            unsplit_sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            Some(&unsplit_store),
            &tx_unsplit,
        )
        .await
        .unwrap();

        let split_replayed = replay_encoded_model_parts(&config, &split_res, &split_store);
        let unsplit_replayed = replay_encoded_model_parts(&config, &unsplit_res, &unsplit_store);

        assert_eq!(
            split_res.assistant_content, case.expected_content,
            "split assistant_content mismatch for {label}"
        );
        assert_eq!(
            split_res.assistant_content, unsplit_res.assistant_content,
            "split vs unsplit assistant_content diverged for {label}"
        );
        assert_eq!(
            split_replayed, case.expected_replayed,
            "split replayed parts mismatch for {label}"
        );
        assert_eq!(
            split_replayed, unsplit_replayed,
            "split vs unsplit replayed parts diverged for {label}"
        );
    }

    // Empty carrier arriving while healer is inside InThinkingTag must also defer SIG_1 until
    // visible text follows.
    let sse_empty_carrier_in_think = concat!(
        "data: {\"responseId\":\"gem_empty_in_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>secret\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_empty_in_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_empty_in_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\" more</think>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let empty_carrier_store = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_empty_in_think = parse_healed_stream(
        sse_empty_carrier_in_think.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&empty_carrier_store),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_empty_in_think.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "secret more".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Answer".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_empty_in_think, &empty_carrier_store),
        vec![json!({ "text": "Answer", "thoughtSignature": "SIG_1" })]
    );

    // Conflicting SIG_2 arriving while SIG_1 is deferred in InThinkingTag flushes SIG_1 cleanly
    // onto an empty text carrier and emits SIG_2 on the new visible part.
    let sse_conflict_while_deferred = concat!(
        "data: {\"responseId\":\"gem_conflict_deferred\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_conflict_deferred\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Other\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let conflict_store = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_conflict = parse_healed_stream(
        sse_conflict_while_deferred.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&conflict_store),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_conflict.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Other".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_conflict, &conflict_store),
        vec![
            json!({ "text": "", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Other", "thoughtSignature": "SIG_2" }),
        ]
    );
}

#[tokio::test]
async fn unsigned_continuation_after_signed_text_preserves_healer_state_and_signature_isolation() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"unsigned-continuation-healer-state"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Signed visible text opening a Harmony analysis message followed by an unsigned continuation chunk must NOT
    //    flush/reset `StreamMarkupHealer` or leak reasoning into `TextDelta` / `ContentBlock::Text`.
    let sse_split_think_open = concat!(
        "data: {\"responseId\":\"gem_cont_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <|channel|>analysis<|message|>\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"PRIVATE THOUGHT<|end|>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_think = InMemoryReplayPayloadStore::new();
    let (tx, rx) = mpsc::channel(32);
    let res_think = parse_healed_stream(
        sse_split_think_open.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_think),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_think = drain_events(rx).await;
    let streamed_text_think: String = events_think
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text_think, "Intro Answer");
    assert!(!streamed_text_think.contains("PRIVATE THOUGHT"));
    assert_eq!(
        res_think.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Intro ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "PRIVATE THOUGHT".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Answer".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_think, &store_think),
        vec![
            json!({ "text": "Intro ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Answer" }),
        ]
    );

    // 2. Signed visible text ending on split `<|ch` prefix followed by the unsigned rest of a Harmony analysis message.
    let sse_split_think_prefix = concat!(
        "data: {\"responseId\":\"gem_cont_prefix\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <|ch\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_prefix\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"annel|>analysis<|message|>PRIVATE<|end|>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_prefix = InMemoryReplayPayloadStore::new();
    let (tx, rx) = mpsc::channel(32);
    let res_prefix = parse_healed_stream(
        sse_split_think_prefix.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_prefix),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_prefix = drain_events(rx).await;
    let streamed_text_prefix: String = events_prefix
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text_prefix, "Intro Answer");
    assert_eq!(
        res_prefix.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Intro ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "PRIVATE".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Answer".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_prefix, &store_prefix),
        vec![
            json!({ "text": "Intro ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Answer" }),
        ]
    );

    // 3. Signed visible text entering Harmony tool body followed by unsigned continuation closing `<|end|>`.
    let sse_split_harmony_tool = concat!(
        "data: {\"responseId\":\"gem_cont_harmony\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <|channel|>commentary to=functions.read<|message|>{\\\"p\\\":\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_harmony\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"1}<|end|>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_harmony = InMemoryReplayPayloadStore::new();
    let (tx, rx) = mpsc::channel(32);
    let res_harmony = parse_healed_stream(
        sse_split_harmony_tool.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_harmony),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_harmony = drain_events(rx).await;
    let streamed_text_harmony: String = events_harmony
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(streamed_text_harmony, "Intro Answer");
    assert_eq!(
        res_harmony.assistant_content,
        vec![ContentBlock::Text {
            text: "Intro Answer".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_harmony, &store_harmony),
        vec![
            json!({ "text": "Intro ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Answer" }),
        ]
    );

    // 4. Signed visible text entering a DSML envelope followed by unsigned closing continuation.
    let sse_split_dsml = concat!(
        "data: {\"responseId\":\"gem_cont_dsml\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <｜DSML｜function_calls><｜DSML｜invoke name=\\\"read\\\">\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_dsml\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"payload</｜DSML｜function_calls>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_dsml = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_dsml = parse_healed_stream(
        sse_split_dsml.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_dsml),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_dsml.assistant_content,
        vec![ContentBlock::Text {
            text: "Intro Answer".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_dsml, &store_dsml),
        vec![
            json!({ "text": "Intro ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Answer" }),
        ]
    );

    // 5. Signed visible text opening a fenced code block followed by unsigned `<think>literal</think>\n``` `
    //    must keep the fenced code block intact without routing literal XML into `Reasoning`,
    //    must suppress Harmony leak false positives inside the fence, and must isolate `SIG_1`.
    let sse_split_fence = concat!(
        "data: {\"responseId\":\"gem_cont_fence\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"```xml\\n\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_fence\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<think>literal example</think>\\n<|start|>assistant\\n```\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let fence_leaks = Arc::new(Mutex::new(Vec::<HarmonyLeakDetection>::new()));
    let fence_leaks_writer = Arc::clone(&fence_leaks);
    let store_fence = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_fence = parse_generate_content_stream_with_guards(
        sse_split_fence.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_fence),
        healing_guards(),
        GoogleStreamHooks::new().with_on_harmony_leak(Arc::new(move |leak| {
            fence_leaks_writer.lock().unwrap().push(leak.clone());
        })),
        &tx,
    )
    .await
    .unwrap();
    assert!(
        fence_leaks.lock().unwrap().is_empty(),
        "Harmony tokens inside a signed-opened fenced code block must not trigger leak hooks"
    );
    assert_eq!(
        res_fence.assistant_content,
        vec![ContentBlock::Text {
            text: "```xml\n<think>literal example</think>\n<|start|>assistant\n```".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_fence, &store_fence),
        vec![
            json!({ "text": "```xml\n", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<think>literal example</think>\n<|start|>assistant\n```" }),
        ]
    );

    // 6. Signed visible text opening an inline code span followed by unsigned closing continuation.
    let sse_split_inline = concat!(
        "data: {\"responseId\":\"gem_cont_inline\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Use `<think>\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_inline\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"literal</think>` here.\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_inline = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_inline = parse_healed_stream(
        sse_split_inline.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_inline),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_inline.assistant_content,
        vec![ContentBlock::Text {
            text: "Use `<think>literal</think>` here.".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_inline, &store_inline),
        vec![
            json!({ "text": "Use `<think>", "thoughtSignature": "SIG_1" }),
            json!({ "text": "literal</think>` here." }),
        ]
    );

    // 7. Unsigned held-back lookahead chunk after signed text must NOT coalesce into `SIG_1` at EOF,
    //    and must coalesce cleanly with a subsequent `SIG_2` continuation.
    let sse_unsigned_buf_eof = concat!(
        "data: {\"responseId\":\"gem_cont_buf_eof\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Signed\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_buf_eof\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_buf_eof = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_buf_eof = parse_healed_stream(
        sse_unsigned_buf_eof.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_buf_eof),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_buf_eof, &store_buf_eof),
        vec![
            json!({ "text": "Signed", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<|" }),
        ]
    );

    let sse_unsigned_buf_then_sig2 = concat!(
        "data: {\"responseId\":\"gem_cont_buf_sig2\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Signed\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_buf_sig2\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_cont_buf_sig2\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"est\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_buf_sig2 = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_buf_sig2 = parse_healed_stream(
        sse_unsigned_buf_then_sig2.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_buf_sig2),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        replay_encoded_model_parts(&config, &res_buf_sig2, &store_buf_sig2),
        vec![
            json!({ "text": "Signed", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<|est", "thoughtSignature": "SIG_2" }),
        ]
    );

    // 8. End-to-end through `GoogleGeminiProvider::stream_turn`.
    let broker = Arc::new(ChunkedStreamBroker::new(vec![Ok(sse_stream_from_chunks(
        vec![
            b"data: {\"responseId\":\"gem_provider_cont\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <|channel|>analysis<|message|>\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n".to_vec(),
            b"data: {\"responseId\":\"gem_provider_cont\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"PRIVATE THOUGHT<|end|>Answer\"}]},\"finishReason\":\"STOP\"}]}\n\n".to_vec(),
        ],
    ))]));
    let provider = GoogleGeminiProvider::new(config, broker)
        .unwrap()
        .with_stream_guards(healing_guards());
    let (tx, rx) = mpsc::channel(32);
    let provider_res = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "hello"), tx)
        .await
        .unwrap();
    let provider_events = drain_events(rx).await;
    let provider_text: String = provider_events
        .iter()
        .filter_map(|event| match event {
            ProviderEvent::TextDelta { delta } => Some(delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(provider_text, "Intro Answer");
    assert_eq!(
        provider_res.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Intro ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "PRIVATE THOUGHT".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Answer".to_owned(),
            },
        ]
    );
}

#[tokio::test]
async fn safety_refusal_and_prompt_block_isolation_precedes_guard_flush_and_loop_abort() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"safety-isolation-before-guards"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };
    let cyclic_reasoning = "Checking the exact same constraint again. ".repeat(12);

    let assert_no_content_deltas = |events: &[ProviderEvent], label: &str| {
        assert!(
            !events.iter().any(|event| matches!(
                event,
                ProviderEvent::TextDelta { .. }
                    | ProviderEvent::ReasoningDelta { .. }
                    | ProviderEvent::ToolCallArgumentsDelta { .. }
                    | ProviderEvent::ToolCallProposed(_)
            )),
            "isolated response `{label}` must emit zero content or tool deltas; got {events:?}"
        );
    };

    // 1. Non-streaming JSON single object with held-back healer bytes and safety/refusal finishReason.
    for (reason, expected_finish) in [
        ("SAFETY", ProviderFinishReason::ContentFilter),
        ("RECITATION", ProviderFinishReason::ContentFilter),
        ("PROHIBITED_CONTENT", ProviderFinishReason::ContentFilter),
        ("MALFORMED_FUNCTION_CALL", ProviderFinishReason::Error),
    ] {
        let body = json!({
            "responseId": format!("gem_json_iso_{reason}"),
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<th" }] },
                "finishReason": reason
            }],
            "usageMetadata": { "promptTokenCount": 40, "candidatesTokenCount": 3, "totalTokenCount": 43 }
        });
        let (tx, rx) = mpsc::channel(32);
        let res = parse_healed_body(
            &serde_json::to_vec(&body).unwrap(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            &tx,
        )
        .await
        .unwrap();
        drop(tx);
        let events = drain_events(rx).await;
        assert_eq!(res.finish_reason, expected_finish, "{reason}");
        assert!(res.assistant_content.is_empty(), "{reason}");
        assert_no_content_deltas(&events, reason);
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == reason
        )));
    }

    // 2. Non-streaming JSON object with cyclic thinking loop + SAFETY finishReason must isolate
    //    instead of aborting with `ThinkingLoopDetected` or invoking `on_thinking_loop`.
    let loop_hits = Arc::new(Mutex::new(Vec::<ThinkingLoopEvent>::new()));
    let loop_hits_writer = Arc::clone(&loop_hits);
    let safety_loop_json = json!({
        "responseId": "gem_json_safety_loop",
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [
                    { "thought": true, "text": cyclic_reasoning },
                    { "text": "<th" }
                ]
            },
            "finishReason": "SAFETY"
        }]
    });
    let (tx, rx) = mpsc::channel(32);
    let res_loop_json = parse_generate_content_body_with_guards(
        &serde_json::to_vec(&safety_loop_json).unwrap(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        healing_guards(),
        GoogleStreamHooks::new().with_on_thinking_loop(Arc::new(move |event| {
            loop_hits_writer.lock().unwrap().push(*event);
        })),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_loop_json = drain_events(rx).await;
    assert_eq!(
        res_loop_json.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(res_loop_json.assistant_content, [] as [ContentBlock; 0]);
    assert!(loop_hits.lock().unwrap().is_empty());
    assert_no_content_deltas(&events_loop_json, "json_safety_loop");
    assert!(events_loop_json.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "SAFETY"
    )));

    // 3. Non-streaming JSON array where chunk 0 carries visible text + cyclic reasoning and chunk 1
    //    carries `finishReason: "SAFETY"` (or `promptFeedback.blockReason`) must emit zero deltas
    //    and isolate cleanly without triggering `ThinkingLoopDetected`.
    let multi_chunk_safety_array = json!([
        {
            "responseId": "gem_arr_safety",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": cyclic_reasoning },
                        { "text": "Unsafe partial text" }
                    ]
                }
            }]
        },
        {
            "responseId": "gem_arr_safety",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "<th" }] },
                "finishReason": "SAFETY"
            }],
            "usageMetadata": { "promptTokenCount": 55, "candidatesTokenCount": 12, "totalTokenCount": 67 }
        }
    ]);
    let (tx, rx) = mpsc::channel(32);
    let res_arr = parse_healed_body(
        &serde_json::to_vec(&multi_chunk_safety_array).unwrap(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_arr = drain_events(rx).await;
    assert_eq!(res_arr.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(res_arr.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(res_arr.usage.input_tokens, 55);
    assert_no_content_deltas(&events_arr, "json_array_safety");
    assert!(events_arr.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "SAFETY"
    )));

    // 4. Non-streaming JSON object with `promptFeedback.blockReason` alongside candidate parts.
    let prompt_block_with_parts = json!({
        "responseId": "gem_pf_parts",
        "promptFeedback": {
            "blockReason": "PROHIBITED_CONTENT",
            "blockReasonMessage": "Blocked by policy"
        },
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [
                    { "thought": true, "text": cyclic_reasoning },
                    { "text": "<th" }
                ]
            }
        }]
    });
    let (tx, rx) = mpsc::channel(32);
    let res_pf = parse_healed_body(
        &serde_json::to_vec(&prompt_block_with_parts).unwrap(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_pf = drain_events(rx).await;
    assert_eq!(res_pf.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(res_pf.assistant_content, [] as [ContentBlock; 0]);
    assert_no_content_deltas(&events_pf, "json_prompt_block_parts");
    assert!(events_pf.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic {
            message,
            provider_code: Some(code),
        } if code == "PROHIBITED_CONTENT" && message.contains("Blocked by policy")
    )));

    // 5. SSE single frame with held-back `"<th"` + cyclic reasoning and `finishReason: "SAFETY"`.
    let sse_single_safety = format!(
        "data: {}\n\n",
        json!({
            "responseId": "gem_sse_single_safety",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "thought": true, "text": cyclic_reasoning },
                        { "text": "<th" }
                    ]
                },
                "finishReason": "SAFETY"
            }]
        })
    );
    let (tx, rx) = mpsc::channel(32);
    let res_sse_single = parse_healed_stream(
        sse_single_safety.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_sse_single = drain_events(rx).await;
    assert_eq!(
        res_sse_single.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(res_sse_single.assistant_content, [] as [ContentBlock; 0]);
    assert_no_content_deltas(&events_sse_single, "sse_single_safety");
    assert!(events_sse_single.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "SAFETY"
    )));

    // 6. SSE multi-frame: frame 1 buffers `"<th"` in `StreamMarkupHealer`, frame 2 finishes with
    //    `SAFETY` (or `promptFeedback.blockReason`); `finish_pending` must skip flushing `"<th"`.
    for (label, frame2, expected_code) in [
        (
            "sse_multi_safety",
            json!({
                "responseId": "gem_sse_multi_safety",
                "candidates": [{ "content": { "role": "model", "parts": [] }, "finishReason": "SAFETY" }]
            }),
            "SAFETY",
        ),
        (
            "sse_multi_prompt_block",
            json!({
                "responseId": "gem_sse_multi_pf",
                "promptFeedback": { "blockReason": "SAFETY" }
            }),
            "SAFETY",
        ),
    ] {
        let sse = format!(
            "data: {}\n\ndata: {}\n\n",
            json!({
                "responseId": format!("gem_{label}"),
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "<th" }] }
                }]
            }),
            frame2
        );
        let (tx, rx) = mpsc::channel(32);
        let res = parse_healed_stream(
            sse.as_bytes(),
            &ctx,
            &LogicalCallIdAllocator::default(),
            None,
            &tx,
        )
        .await
        .unwrap();
        drop(tx);
        let events = drain_events(rx).await;
        assert_eq!(
            res.finish_reason,
            ProviderFinishReason::ContentFilter,
            "{label}"
        );
        assert!(res.assistant_content.is_empty(), "{label}");
        assert_no_content_deltas(&events, label);
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == expected_code
        )));
    }

    // 7. SSE multi-frame where frame 1 streams cyclic reasoning that only `ThinkingLoopDetector::flush()`
    //    detects at EOF (stride larger than payload) and frame 2 ends with `SAFETY`: `finish_pending`
    //    must skip `ThinkingLoopDetector::flush()` and return isolated `ContentFilter`.
    let eof_loop_guards = GoogleStreamGuardsConfig::new().with_thinking_loop(Some(
        ThinkingLoopConfig::new()
            .with_semantic_heuristics(false)
            .with_exact_check_stride_bytes(4_096),
    ));
    let eof_cycle_text = "Stuck repeating the same verification step. ".repeat(6);
    // Sanity check: under `finishReason: "STOP"`, the exact same stream aborts at EOF flush.
    let sse_eof_loop_stop = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({
            "responseId": "gem_eof_loop_stop",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": eof_cycle_text }] }
            }]
        }),
        json!({
            "responseId": "gem_eof_loop_stop",
            "candidates": [{ "content": { "role": "model", "parts": [] }, "finishReason": "STOP" }]
        })
    );
    let (tx, _rx) = mpsc::channel(32);
    let stop_err = parse_generate_content_stream_with_guards(
        sse_eof_loop_stop.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        eof_loop_guards,
        GoogleStreamHooks::default(),
        &tx,
    )
    .await
    .expect_err("STOP stream must still abort on ThinkingLoopDetector::flush()");
    assert!(matches!(stop_err, GoogleError::ThinkingLoopDetected { .. }));

    // Under `finishReason: "SAFETY"`, `finish_pending` isolates instead of aborting on EOF flush.
    let sse_eof_loop_safety = format!(
        "data: {}\n\ndata: {}\n\n",
        json!({
            "responseId": "gem_eof_loop_safety",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "thought": true, "text": eof_cycle_text }] }
            }]
        }),
        json!({
            "responseId": "gem_eof_loop_safety",
            "candidates": [{ "content": { "role": "model", "parts": [] }, "finishReason": "SAFETY" }]
        })
    );
    let (tx, rx) = mpsc::channel(32);
    let res_eof_safety = parse_generate_content_stream_with_guards(
        sse_eof_loop_safety.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        None,
        eof_loop_guards,
        GoogleStreamHooks::default(),
        &tx,
    )
    .await
    .unwrap();
    drop(tx);
    let events_eof_safety = drain_events(rx).await;
    assert_eq!(
        res_eof_safety.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(res_eof_safety.assistant_content, [] as [ContentBlock; 0]);
    assert!(events_eof_safety.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "SAFETY"
    )));

    // 8. End-to-end provider JSON body fallback with held-back `"<th"` + `SAFETY` emits zero deltas.
    let provider_broker = Arc::new(QueuedHttpBroker::new(vec![Ok(HttpBrokerResponse {
        status: 200,
        headers: BTreeMap::from([("content-type".to_owned(), "application/json".to_owned())]),
        body: serde_json::to_vec(&safety_loop_json).unwrap(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    })]));
    let provider = GoogleGeminiProvider::new(config, provider_broker)
        .unwrap()
        .with_stream_guards(healing_guards());
    let (tx, rx) = mpsc::channel(32);
    let provider_res = provider
        .stream_turn_typed(user_plan("gemini-2.5-pro", "test"), tx)
        .await
        .unwrap();
    let provider_events = drain_events(rx).await;
    assert_eq!(
        provider_res.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    assert_eq!(provider_res.assistant_content, [] as [ContentBlock; 0]);
    assert_no_content_deltas(&provider_events, "provider_json_safety_loop");
}

#[tokio::test]
async fn healed_thinking_to_unsigned_text_clears_stale_signature_for_subsequent_signed_continuation()
 {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"clear-stale-active-sig"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Signed chunk ending inside a Harmony analysis message -> unsigned chunk closing `<|end|>After ` ->
    //    signed chunk `"end"` (`SIG_2`) must stay in one `Text("After end")` block without a false
    //    signature conflict while replaying unsigned `"After "` and signed `"end"` verbatim.
    let sse_think_to_sig2 = concat!(
        "data: {\"responseId\":\"gem_stale_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Before <|channel|>analysis<|message|>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|end|>After \"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_think\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"end\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_think = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_think = parse_healed_stream(
        sse_think_to_sig2.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_think),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_think.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Before ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "After end".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_think, &store_think),
        vec![
            json!({ "text": "Before ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "After " }),
            json!({ "text": "end", "thoughtSignature": "SIG_2" }),
        ]
    );

    // 2. Closing `<|end|>` followed immediately by buffered lookahead `"<|"`, then signed `"est"` (`SIG_2`).
    let sse_think_to_buffered_sig2 = concat!(
        "data: {\"responseId\":\"gem_stale_buf\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Before <|channel|>analysis<|message|>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_buf\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|end|><|\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_buf\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"est\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_buf = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_buf = parse_healed_stream(
        sse_think_to_buffered_sig2.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_buf),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_buf.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Before ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "<|est".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_buf, &store_buf),
        vec![
            json!({ "text": "Before ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<|est", "thoughtSignature": "SIG_2" }),
        ]
    );

    // 3. Harmony analysis thinking -> unsigned final text -> `SIG_2` continuation.
    let sse_harmony_to_sig2 = concat!(
        "data: {\"responseId\":\"gem_stale_harmony\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Before <|channel|>analysis<|message|>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_harmony\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"<|end|><|start|>assistant<|channel|>final<|message|>After \"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_harmony\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"end\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_harmony = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_harmony = parse_healed_stream(
        sse_harmony_to_sig2.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_harmony),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_harmony.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Before ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "After end".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_harmony, &store_harmony),
        vec![
            json!({ "text": "Before ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "After " }),
            json!({ "text": "end", "thoughtSignature": "SIG_2" }),
        ]
    );

    // 4. Negative control: when the analysis message was NOT closed before `SIG_2` arrives,
    //    `SIG_2` still conflicts with `SIG_1` and flushes the message so `"Other"` stays visible
    //    under `SIG_2`.
    let sse_unclosed_conflict = concat!(
        "data: {\"responseId\":\"gem_stale_unclosed\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Before <|channel|>analysis<|message|>secret\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_stale_unclosed\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Other\",\"thoughtSignature\":\"SIG_2\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_unclosed = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_unclosed = parse_healed_stream(
        sse_unclosed_conflict.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_unclosed),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_unclosed.assistant_content,
        vec![
            ContentBlock::Text {
                text: "Before ".to_owned(),
            },
            ContentBlock::Reasoning {
                text: "secret".to_owned(),
                signature: None,
            },
            ContentBlock::Text {
                text: "Other".to_owned(),
            },
        ]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_unclosed, &store_unclosed),
        vec![
            json!({ "text": "Before ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "Other", "thoughtSignature": "SIG_2" }),
        ]
    );
}

#[tokio::test]
async fn redacted_segmented_text_preserves_call_signature_index_and_unsigned_lookahead_stays_isolated()
 {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"segmented-redaction-and-lookahead"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Gemini 2.5 first-chunk-signed text followed by unsigned text and a signed function call:
    //    redacting the single logical `ContentBlock::Text` in history must keep logical indexing
    //    aligned so the following `functionCall` still receives its verbatim `thoughtSignature`.
    let sse_segmented_with_call = concat!(
        "data: {\"responseId\":\"gem_redact_seg\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"I'll \",\"thoughtSignature\":\"SIG_TEXT\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_redact_seg\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"inspect secret.txt.\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_redact_seg\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"fc_redact\",\"name\":\"read_file\",\"args\":{\"path\":\"secret.txt\"}},\"thoughtSignature\":\"SIG_CALL\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_redact = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_redact = parse_healed_stream(
        sse_segmented_with_call.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_redact),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(res_redact.assistant_content.len(), 2);
    assert_eq!(
        res_redact.assistant_content[0],
        ContentBlock::Text {
            text: "I'll inspect secret.txt.".to_owned(),
        }
    );

    let mut redacted_result = res_redact.clone();
    redacted_result.assistant_content[0] = ContentBlock::Redacted {
        reason: "policy".to_owned(),
        digest: None,
    };
    assert_eq!(
        replay_encoded_model_parts(&config, &redacted_result, &store_redact),
        vec![
            json!({ "text": "[redacted: policy]" }),
            json!({
                "functionCall": { "id": "fc_redact", "name": "read_file", "args": { "path": "secret.txt" } },
                "thoughtSignature": "SIG_CALL"
            }),
        ]
    );

    // 2. Signed chunk ending in healer lookahead (`"Intro <"`) followed by an unsigned continuation
    //    byte (`"|"`) still buffered at EOF must flush `"<|"` as unsigned without polluting `SIG_1`.
    let sse_signed_lookahead_then_unsigned = concat!(
        "data: {\"responseId\":\"gem_lookahead_iso\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_lookahead_iso\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"|\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_lookahead = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_lookahead = parse_healed_stream(
        sse_signed_lookahead_then_unsigned.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_lookahead),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_lookahead.assistant_content,
        vec![ContentBlock::Text {
            text: "Intro <|".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_lookahead, &store_lookahead),
        vec![
            json!({ "text": "Intro ", "thoughtSignature": "SIG_1" }),
            json!({ "text": "<|" }),
        ]
    );
}

#[tokio::test]
async fn empty_signed_carriers_during_visible_holdback_preserve_exact_signature_boundaries() {
    let config = base_config("gemini-2.5-pro");
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"empty-carrier-visible-holdback"),
        compatibility_key: config.compatibility_key(),
        now_unix_ms: 1_767_225_600_000,
    };

    // 1. Gemini 3 trailing empty signed carrier after unsigned visible holdback keeps the
    //    holdback unsigned and replays the empty carrier verbatim after it.
    let sse_trailing = concat!(
        "data: {\"responseId\":\"gem_hold_trail\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Visible <|sta\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_hold_trail\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_HOLD_TRAIL\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_trailing = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_trailing = parse_healed_stream(
        sse_trailing.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_trailing),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_trailing.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible <|sta".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_trailing, &store_trailing),
        vec![
            json!({ "text": "Visible <|sta" }),
            json!({ "text": "", "thoughtSignature": "SIG_HOLD_TRAIL" }),
        ]
    );

    // 2. Mid-stream empty signed carrier followed by an unsigned continuation releasing holdback
    //    never staples `SIG_MID` onto the unsigned `"<|stax"` text.
    let sse_mid = concat!(
        "data: {\"responseId\":\"gem_hold_mid\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Visible <|sta\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_hold_mid\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_MID\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_hold_mid\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"x\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_mid = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_mid = parse_healed_stream(
        sse_mid.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_mid),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_mid.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible <|stax".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_mid, &store_mid),
        vec![
            json!({ "text": "Visible " }),
            json!({ "text": "", "thoughtSignature": "SIG_MID" }),
            json!({ "text": "<|stax" }),
        ]
    );

    // 3. Signed visible holdback followed by a same-signature empty carrier preserves
    //    `healer_tail_ownership` so `"<"` extends `"Intro "` under `SIG_1` and the separate
    //    empty carrier replays verbatim afterward.
    let sse_same_sig = concat!(
        "data: {\"responseId\":\"gem_hold_same_sig\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Intro <\",\"thoughtSignature\":\"SIG_1\"}]}}]}\n\n",
        "data: {\"responseId\":\"gem_hold_same_sig\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\",\"thoughtSignature\":\"SIG_1\"}]},\"finishReason\":\"STOP\"}]}\n\n"
    );
    let store_same_sig = InMemoryReplayPayloadStore::new();
    let (tx, _rx) = mpsc::channel(32);
    let res_same_sig = parse_healed_stream(
        sse_same_sig.as_bytes(),
        &ctx,
        &LogicalCallIdAllocator::default(),
        Some(&store_same_sig),
        &tx,
    )
    .await
    .unwrap();
    assert_eq!(
        res_same_sig.assistant_content,
        vec![ContentBlock::Text {
            text: "Intro <".to_owned(),
        }]
    );
    assert_eq!(
        replay_encoded_model_parts(&config, &res_same_sig, &store_same_sig),
        vec![
            json!({ "text": "Intro <", "thoughtSignature": "SIG_1" }),
            json!({ "text": "", "thoughtSignature": "SIG_1" }),
        ]
    );
}
