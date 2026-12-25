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
    RedirectPolicy, ReplayMode, RunId, SchedulingClass, SecretHandleId, ServiceTier, SessionId,
    SpeculationClass, ThinkingEffort, ToolDescriptor, TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, EpochSnapshot, FixedClock,
    GEMINI_25_FLASH_MAX_THINKING_BUDGET, GEMINI_25_LOW_THINKING_BUDGET,
    GEMINI_25_MEDIUM_THINKING_BUDGET, GEMINI_25_MIN_THINKING_BUDGET,
    GEMINI_25_PRO_MAX_THINKING_BUDGET, GOOGLE_PER_USER_QUOTA_PATH, GOOGLE_QUOTA_SUMMARY_PATH,
    GoogleAuthMode, GoogleError, GoogleGeminiConfig, GoogleGeminiProvider, GoogleQuotaEndpoint,
    GoogleQuotaFetcher, GoogleQuotaSnapshot, GoogleQuotaSource, GoogleQuotaStatus, GoogleQuotaUnit,
    GoogleStreamGuardsConfig, GoogleStreamHooks, GoogleThinkingConfig, GoogleThinkingLevel,
    GoogleThinkingMode, GoogleTurnOptions, MAX_QUOTA_WINDOWS, ParseContext, RetryPolicy,
    StreamHealEvent, ThinkingLoopEvent, clamp_gemini_thinking_budget, effective_cache_retention,
    effective_service_tier, encode_generate_content_request_with_options, encode_service_tier,
    google_thinking_spec, map_effort_to_google_thinking_level, parse_generate_content_stream,
    parse_generate_content_stream_with_guards, parse_google_duration_ms,
    parse_google_per_user_quota_json, parse_google_quota_error_body,
    parse_google_quota_summary_json, parse_google_rate_limit_headers, parse_iso8601_utc_unix_ms,
    resolve_google_thinking, resolve_google_thinking_effort, validate_cached_content_name,
};
use oms_provider_support::{
    LogicalCallIdAllocator,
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

// ============================================================================
// 1. Model-Aware Gemini 2.5 `thinkingBudget`, `off: 0`, and Gemini 3/4 Levels
// ============================================================================

#[test]
fn gemini_two_point_five_flash_maps_off_to_zero_and_clamps_efforts_to_model_bounds() {
    for model in [
        "gemini-2.5-flash",
        "models/gemini-2.5-flash-001",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash-preview-09-2025",
    ] {
        let spec = google_thinking_spec(model);
        assert_eq!(spec.mode, GoogleThinkingMode::Budget);
        assert!(spec.supports_off);
        assert_eq!(spec.min_budget, GEMINI_25_MIN_THINKING_BUDGET);
        assert_eq!(spec.max_budget, GEMINI_25_FLASH_MAX_THINKING_BUDGET);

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

    // Static config.thinking keeps Wave 1 behavior when no per-request EffortPolicy is supplied.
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

    // Config JSON serialization round-trips Wave 2 fields and omits default ones cleanly.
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

    let result = parse_generate_content_stream(sse.as_bytes(), &ctx, &id_alloc, None, &tx)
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
        GoogleStreamGuardsConfig::default(),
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
    for step in 1..=10 {
        let paragraph = format!(
            "Step {step}: I need to carefully inspect the configuration file and verify whether the environment flags match the schema constraints before editing anything.\n\n"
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
            .with_thinking_loop(Some(ThinkingLoopConfig::new()))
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
            .with_thinking_loop(Some(ThinkingLoopConfig::new()))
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
        .with_stream_guards(GoogleStreamGuardsConfig::new());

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
