//! Comprehensive test suite for `oms-provider-google`
//! (RFC-0001 v5 §§4.4 Slot 1, 5.2, R9–R11, R19, B4).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, ArtifactDigest, AttemptId, AuthorizationDomain, BlobRef, BranchId,
    CanonicalMessage, CapabilityEpoch, CapabilitySpec, ContentBlock, ContentDigest, ContractSlot,
    DeliveryState, EffectLifecycleState, ExecutionContextScope, HttpBrokerRequest,
    HttpBrokerResponse, InjectionReceipt, LeaseEpoch, LogicalCallId, MessageRole, ModuleId,
    ModuleManifest, MountMode, NetworkProtocol, PolicyEpoch, PromptRegion, ProviderAccountAffinity,
    ProviderEvent, ProviderFinishReason, ProviderRequestPlan, ProviderTurnResult, RedirectPolicy,
    ReplayAttachment, ReplayCompatibilityKey, ReplayMode, RunId, SchedulingClass, SecretHandleId,
    SessionId, SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock,
    TrustClass, TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, EpochSnapshot, FixedClock,
    GOOGLE_GEMINI_API_FAMILY, GoogleAuthMode, GoogleError, GoogleGeminiConfig,
    GoogleGeminiProvider, GoogleThinkingConfig, GoogleThinkingLevel, InMemoryContributionResolver,
    InMemoryReplayPayloadStore, LogicalCallIdAllocator, MAX_API_BASE_URL_LEN, MAX_MODEL_ID_LEN,
    MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, MalformedCorrelationKind, PROVIDER_MODULE_ID,
    ParseContext, ReplayPayloadStore, RetryPolicy, encode_generate_content_request_with_options,
    encode_tool_outcome, parse_generate_content_stream, resolve_google_endpoint, validate_model_id,
};
use oms_sdk::{HttpBrokerStreamResponse, HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

// ============================================================================
// Mock Host HTTP/Credential Broker & Fixtures
// ============================================================================

struct MockHttpBroker {
    captured_requests: Mutex<Vec<HttpBrokerRequest>>,
    queued_responses: Mutex<VecDeque<Result<HttpBrokerResponse, SdkError>>>,
}

impl MockHttpBroker {
    fn new(responses: Vec<Result<HttpBrokerResponse, SdkError>>) -> Self {
        Self {
            captured_requests: Mutex::new(Vec::new()),
            queued_responses: Mutex::new(responses.into()),
        }
    }

    fn captured(&self) -> Vec<HttpBrokerRequest> {
        self.captured_requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl HttpCredentialBroker for MockHttpBroker {
    async fn execute_http(&self, req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        self.captured_requests.lock().unwrap().push(req);
        self.queued_responses
            .lock()
            .unwrap()
            .pop_front()
            .expect("MockHttpBroker ran out of queued responses")
    }
}

fn sse_ok(body: &str) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "text/event-stream".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: body.as_bytes().to_vec(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    }
}

fn json_ok(body: &Value) -> HttpBrokerResponse {
    let mut headers = BTreeMap::new();
    headers.insert("content-type".to_owned(), "application/json".to_owned());
    HttpBrokerResponse {
        status: 200,
        headers,
        body: serde_json::to_vec(body).unwrap(),
        final_url: format!("{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:generateContent"),
        redirect_count: 0,
    }
}

fn default_config() -> GoogleGeminiConfig {
    GoogleGeminiConfig::new(
        DEFAULT_GOOGLE_API_BASE_URL,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-google-primary").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    )
    .with_system_instruction_override("You are a rigorous OMS engineering assistant.")
    .with_max_output_tokens(4096)
    .with_thinking(GoogleThinkingConfig::with_level(GoogleThinkingLevel::High))
}

fn sample_tool(name: &str) -> ToolDescriptor {
    ToolDescriptor {
        tool_id: name.to_owned(),
        description: format!("Run {name} via brokered host capabilities"),
        input_schema_json: json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" }
            },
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

fn msg(
    entry_id: u64,
    parent_entry_id: Option<u64>,
    turn_id: u64,
    role: MessageRole,
    content: Vec<ContentBlock>,
) -> CanonicalMessage {
    CanonicalMessage {
        entry_id,
        parent_entry_id,
        turn_id: TurnId::new(turn_id),
        role,
        content,
        created_at_unix_ms: 1_700_000_000_000 + entry_id,
        injection_receipts: Vec::new(),
    }
}

fn base_plan(
    turn_id: u64,
    messages: Vec<CanonicalMessage>,
    tools: Vec<ToolDescriptor>,
) -> ProviderRequestPlan {
    ProviderRequestPlan {
        session_id: SessionId::initial(),
        branch_id: BranchId::initial(),
        run_id: RunId::initial(),
        turn_id: TurnId::new(turn_id),
        attempt_id: AttemptId::initial(),
        model: "gemini-2.5-pro".to_owned(),
        messages,
        tools,
        rendered_contributions: Vec::new(),
        replay_attachments: Vec::new(),
        continuation: None,
        projection_constraints: None,
        cache_routing_key: None,
        prefix_fingerprint: None,
        authorization_domain: AuthorizationDomain::new("domain-google-test").unwrap(),
        plan_digest: ContentDigest::sha256_of(format!("plan-{turn_id}").as_bytes()),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<ProviderEvent>) -> Vec<ProviderEvent> {
    let mut events = Vec::new();
    while let Some(ev) = rx.recv().await {
        events.push(ev);
    }
    events
}

// ============================================================================
// TEST 1: SSE Streaming Text + `thought` with `thoughtSignature` + `functionCall`
//         -> Verbatim `thoughtSignature` Replayed on Next Turn + Ordered `functionResponse`
// ============================================================================

#[tokio::test]
async fn test_1_sse_thought_signature_and_ordered_function_response_replay() {
    let thought_sig = "CiQBAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4fICEiIw==";
    let fc_sig = "CkUBRlVOQ1RJT05fQ0FMTF9USE9VR0hUX1NJR05BVFVSRV8xMjM=";

    let sse_turn1 = format!(
        concat!(
            "data: {{\"responseId\":\"gem_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"Checking workspace \"}}]}}}}]}}\n\n",
            "data: {{\"responseId\":\"gem_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"files first.\",\"thoughtSignature\":\"{thought_sig}\"}}]}}}},{{\"content\":{{\"role\":\"model\",\"parts\":[]}}}}]}}\n\n",
            "data: {{\"responseId\":\"gem_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"text\":\"Inspecting Cargo.toml and src.\"}}]}}}},{{\"index\":1}}]}}\n\n",
            "data: {{\"responseId\":\"gem_resp_001\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"functionCall\":{{\"id\":\"fc_01\",\"name\":\"read_file\",\"args\":{{\"path\":\"Cargo.toml\"}}}},\"thoughtSignature\":\"{fc_sig}\"}},{{\"functionCall\":{{\"id\":\"fc_02\",\"name\":\"list_dir\",\"args\":{{\"path\":\"src\"}}}}}}]}},\"finishReason\":\"STOP\"}}],\"usageMetadata\":{{\"promptTokenCount\":300,\"candidatesTokenCount\":40,\"thoughtsTokenCount\":85,\"cachedContentTokenCount\":120,\"totalTokenCount\":425}}}}\n\n"
        ),
        thought_sig = thought_sig,
        fc_sig = fc_sig
    );

    let sse_turn2 = "data: {\"responseId\":\"gem_resp_002\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Workspace looks clean.\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":450,\"candidatesTokenCount\":12,\"thoughtsTokenCount\":0,\"cachedContentTokenCount\":120,\"totalTokenCount\":462}}\n\n";

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(&sse_turn1)),
        Ok(sse_ok(sse_turn2)),
    ]));
    let clock = Arc::new(FixedClock::new(1_700_000_500_000));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_clock(clock);

    assert_eq!(provider.provider_id(), PROVIDER_MODULE_ID);

    // Turn 1
    let plan1 = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Inspect Cargo.toml and src".to_owned(),
            }],
        )],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );

    let (tx1, rx1) = mpsc::channel(64);
    let res1 = provider.stream_turn(plan1, tx1).await.unwrap();
    let events1 = drain_events(rx1).await;

    assert_eq!(res1.response_id.as_deref(), Some("gem_resp_001"));
    assert_eq!(res1.finish_reason, ProviderFinishReason::ToolCalls);
    assert_eq!(res1.usage.input_tokens, 300);
    assert_eq!(res1.usage.cached_input_tokens, 120);
    assert_eq!(res1.usage.reasoning_tokens, 85);
    assert_eq!(res1.usage.output_tokens, 125); // 40 candidates + 85 thoughts
    assert_eq!(res1.tool_calls.len(), 2);
    assert_eq!(res1.tool_calls[0].tool_name, "read_file");
    assert_eq!(
        res1.tool_calls[0]
            .provider_call_id
            .as_ref()
            .unwrap()
            .as_str(),
        "fc_01"
    );
    assert_eq!(res1.tool_calls[1].tool_name, "list_dir");
    assert_eq!(
        res1.tool_calls[1]
            .provider_call_id
            .as_ref()
            .unwrap()
            .as_str(),
        "fc_02"
    );

    // Verify Thought + Text deltas & SignedBlock attachment were streamed.
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReasoningDelta { delta } if delta.contains("Checking workspace")
    )));
    assert!(events1.iter().any(|event| matches!(
        event,
        ProviderEvent::ReplayAttachmentProduced(attachment)
        if attachment.replay_mode == ReplayMode::SignedBlock
            && attachment.compatibility_key.api_family == GOOGLE_GEMINI_API_FAMILY
    )));

    // Turn 2: feed results in REVERSE order to verify canonical ordering restoration,
    // plus attach Turn 1's ReplayAttachments AND a foreign Anthropic SignedBlock attachment!
    let foreign_att = ReplayAttachment {
        owner: ModuleId::new("oms/provider-anthropic").unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:signed_blocks".to_owned(),
        covered_entries: vec![2],
        base_projection_digest: ContentDigest::sha256_of(b"foreign"),
        compatibility_key: ReplayCompatibilityKey {
            provider_impl: "oms/provider-anthropic".to_owned(),
            api_family: "anthropic_messages".to_owned(),
            endpoint: "https://api.anthropic.com/v1/messages".to_owned(),
            account_scope: ProviderAccountAffinity::new("acct-ant").unwrap(),
            model_compat_class: "anthropic-messages-v1".to_owned(),
            encoding_rev: "messages-v1".to_owned(),
        },
        payload_ref: BlobRef::new(
            "blob:sha256:0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap(),
        replay_mode: ReplayMode::SignedBlock,
    };

    let mut plan2 = base_plan(
        2,
        vec![
            msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Inspect Cargo.toml and src".to_owned(),
                }],
            ),
            msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                res1.assistant_content,
            ),
            // Tool results delivered out of order (call #2 first, call #1 second)!
            msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res1.tool_calls[1].logical_call_id,
                    provider_call_id: res1.tool_calls[1].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "list_dir".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput::text("lib.rs\nconfig.rs"),
                    },
                })],
            ),
            msg(
                4,
                Some(3),
                1,
                MessageRole::Tool,
                vec![ContentBlock::ToolResult(ToolResultBlock {
                    logical_call_id: res1.tool_calls[0].logical_call_id,
                    provider_call_id: res1.tool_calls[0].provider_call_id.clone(),
                    provider_item_id: None,
                    tool_name: "read_file".to_owned(),
                    outcome: ToolOutcome::Completed {
                        output: ToolOutput::text("[package]\nname = \"demo\""),
                    },
                })],
            ),
        ],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );
    plan2.replay_attachments = res1.replay_attachments.clone();
    plan2.replay_attachments.push(foreign_att);

    // Check ProjectionConstraints: atomic group [2, 3, 4] and protected thoughtSignature span!
    let constraints = provider.projection_constraints(&plan2).await.unwrap();
    assert!(
        constraints
            .atomic_exchange_groups
            .iter()
            .any(|group| group == &vec![2, 3, 4]),
        "expected atomic exchange group [2, 3, 4], got {:?}",
        constraints.atomic_exchange_groups
    );
    assert!(
        constraints
            .protected_spans
            .iter()
            .any(|span| span.start_entry <= 2 && span.end_entry >= 2)
    );

    // Verify foreign attachment stripped safely.
    let encoded_check = encode_generate_content_request_with_options(
        provider.config(),
        &plan2,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    assert_eq!(encoded_check.stripped_foreign_attachments, 1);

    let (tx2, _rx2) = mpsc::channel(32);
    let res2 = provider.stream_turn(plan2, tx2).await.unwrap();
    assert_eq!(res2.finish_reason, ProviderFinishReason::Stop);

    // Inspect Turn 2 outgoing JSON body!
    let captured = broker.captured();
    assert_eq!(captured.len(), 2);
    let body2: Value = serde_json::from_slice(&captured[1].body).unwrap();

    // Check systemInstruction, tools, generationConfig.thinkingConfig
    assert_eq!(
        body2["systemInstruction"]["parts"][0]["text"],
        "You are a rigorous OMS engineering assistant."
    );
    assert_eq!(
        body2["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        body2["generationConfig"]["thinkingConfig"]["thinkingLevel"],
        "HIGH"
    );
    assert_eq!(body2["generationConfig"]["maxOutputTokens"], 4096);

    // Check model turn parts: verbatim thoughtSignature preserved on BOTH thought AND functionCall
    // without merging unsigned thought chunks into signed ones!
    let model_parts = body2["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(body2["contents"][1]["role"], "model");
    assert_eq!(model_parts[0]["thought"], true);
    assert_eq!(model_parts[0]["text"], "Checking workspace ");
    assert!(model_parts[0].get("thoughtSignature").is_none());
    assert_eq!(model_parts[1]["thought"], true);
    assert_eq!(model_parts[1]["text"], "files first.");
    assert_eq!(model_parts[1]["thoughtSignature"], thought_sig);
    assert_eq!(model_parts[2]["text"], "Inspecting Cargo.toml and src.");
    assert_eq!(model_parts[3]["functionCall"]["name"], "read_file");
    assert_eq!(model_parts[3]["functionCall"]["id"], "fc_01");
    assert_eq!(model_parts[3]["thoughtSignature"], fc_sig);
    assert_eq!(model_parts[4]["functionCall"]["name"], "list_dir");
    assert_eq!(model_parts[4]["functionCall"]["id"], "fc_02");
    assert!(model_parts[4].get("thoughtSignature").is_none());

    // Check merged single user turn with functionResponse parts strictly in canonical call order!
    assert_eq!(body2["contents"].as_array().unwrap().len(), 3);
    assert_eq!(body2["contents"][2]["role"], "user");
    let resp_parts = body2["contents"][2]["parts"].as_array().unwrap();
    assert_eq!(resp_parts.len(), 2);
    assert_eq!(resp_parts[0]["functionResponse"]["name"], "read_file");
    assert_eq!(resp_parts[0]["functionResponse"]["id"], "fc_01");
    assert_eq!(
        resp_parts[0]["functionResponse"]["response"]["output"],
        "[package]\nname = \"demo\""
    );
    assert_eq!(resp_parts[1]["functionResponse"]["name"], "list_dir");
    assert_eq!(resp_parts[1]["functionResponse"]["id"], "fc_02");
    assert_eq!(
        resp_parts[1]["functionResponse"]["response"]["output"],
        "lib.rs\nconfig.rs"
    );
}

// ============================================================================
// TEST 2: Parallel Function Calls (Id-less Positional Correlation) &
//         RFC-0001 B4 Duplicate / Empty Explicit `id` & Empty `name` Rejections
// ============================================================================

#[tokio::test]
async fn test_2_parallel_positional_calls_and_b4_duplicate_id_and_empty_name_rejection() {
    // Part A: Id-less parallel Gemini calls (API version that omits `functionCall.id`)
    // MUST succeed with `provider_call_id: None`, distinct monotonic `LogicalCallId`s,
    // `CorrelationMetadata`, and canonical positional `functionResponse` ordering on Turn 2!
    let positional_sse = "data: {\"responseId\":\"gem_pos_01\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"read_file\",\"args\":{\"path\":\"a.rs\"}}},{\"functionCall\":{\"name\":\"list_dir\",\"args\":{\"path\":\"src\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";
    let positional_turn2 = "data: {\"responseId\":\"gem_pos_02\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Done\"}]},\"finishReason\":\"STOP\"}]}\n\n";

    // Part B: Colliding explicit `functionCall.id` -> B4 rejection BEFORE execution!
    let dup_id_sse = "data: {\"responseId\":\"gem_dup_01\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"call_SAME\",\"name\":\"read_file\",\"args\":{\"path\":\"a.rs\"}}},{\"functionCall\":{\"id\":\"call_SAME\",\"name\":\"list_dir\",\"args\":{\"path\":\".\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";

    // Part C: Explicit empty `functionCall.id: "  "` -> B4 rejection!
    let empty_id_sse = "data: {\"responseId\":\"gem_empty_id\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"id\":\"  \",\"name\":\"read_file\",\"args\":{\"path\":\"a.rs\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";

    // Part D: Missing/empty `functionCall.name` -> B4 rejection!
    let empty_name_sse = "data: {\"responseId\":\"gem_empty_name\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"functionCall\":{\"name\":\"   \",\"args\":{}}}]},\"finishReason\":\"STOP\"}]}\n\n";

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(positional_sse)),
        Ok(sse_ok(positional_turn2)),
        Ok(sse_ok(dup_id_sse)),
        Ok(sse_ok(empty_id_sse)),
        Ok(sse_ok(empty_name_sse)),
    ]));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone()).unwrap();

    let plan1 = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Read a.rs and list src".to_owned(),
            }],
        )],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );

    // Execute positional id-less Turn 1 -> Turn 2!
    let (tx1, _rx1) = mpsc::channel(32);
    let res1 = provider.stream_turn(plan1.clone(), tx1).await.unwrap();
    assert_eq!(res1.tool_calls.len(), 2);
    assert_eq!(res1.tool_calls[0].provider_call_id, None);
    assert_eq!(res1.tool_calls[1].provider_call_id, None);
    assert_ne!(
        res1.tool_calls[0].logical_call_id,
        res1.tool_calls[1].logical_call_id
    );
    assert!(
        res1.replay_attachments
            .iter()
            .any(|attachment| attachment.replay_mode == ReplayMode::CorrelationMetadata)
    );

    let mut plan2 = base_plan(
        2,
        vec![
            msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Read a.rs and list src".to_owned(),
                }],
            ),
            msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                res1.assistant_content,
            ),
            // Reverse order of positional results!
            msg(
                3,
                Some(2),
                1,
                MessageRole::Tool,
                vec![
                    ContentBlock::ToolResult(ToolResultBlock {
                        logical_call_id: res1.tool_calls[1].logical_call_id,
                        provider_call_id: None,
                        provider_item_id: None,
                        tool_name: "list_dir".to_owned(),
                        outcome: ToolOutcome::Completed {
                            output: ToolOutput::text("src entries"),
                        },
                    }),
                    ContentBlock::ToolResult(ToolResultBlock {
                        logical_call_id: res1.tool_calls[0].logical_call_id,
                        provider_call_id: None,
                        provider_item_id: None,
                        tool_name: "read_file".to_owned(),
                        outcome: ToolOutcome::Completed {
                            output: ToolOutput::text("a.rs content"),
                        },
                    }),
                ],
            ),
        ],
        vec![sample_tool("read_file"), sample_tool("list_dir")],
    );
    plan2.replay_attachments = res1.replay_attachments;

    let (tx2, _rx2) = mpsc::channel(32);
    provider.stream_turn(plan2, tx2).await.unwrap();
    let body2: Value = serde_json::from_slice(&broker.captured()[1].body).unwrap();
    let fr_parts = body2["contents"][2]["parts"].as_array().unwrap();
    // Restored to canonical positional order (`read_file` first, `list_dir` second), with NO fabricated `id`!
    assert_eq!(fr_parts[0]["functionResponse"]["name"], "read_file");
    assert!(fr_parts[0]["functionResponse"].get("id").is_none());
    assert_eq!(fr_parts[1]["functionResponse"]["name"], "list_dir");
    assert!(fr_parts[1]["functionResponse"].get("id").is_none());

    // Duplicate explicit `id` rejection BEFORE execution!
    let (tx_dup, rx_dup) = mpsc::channel(32);
    let err_dup = provider
        .stream_turn_typed(plan1.clone(), tx_dup)
        .await
        .expect_err("duplicate explicit functionCall.id MUST fail B4");
    let ev_dup = drain_events(rx_dup).await;
    assert!(err_dup.is_malformed_native_correlation());
    match err_dup {
        GoogleError::MalformedNativeCorrelation {
            kind,
            logical_call_ids,
            native_call_id,
            ..
        } => {
            assert_eq!(kind, MalformedCorrelationKind::DuplicateExplicitCallId);
            assert_eq!(logical_call_ids.len(), 2);
            assert_ne!(logical_call_ids[0], logical_call_ids[1]);
            assert_eq!(native_call_id.as_deref(), Some("call_SAME"));
        }
        other => panic!("expected MalformedNativeCorrelation, got {other:?}"),
    }
    assert!(!ev_dup.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Explicit empty `id` rejection!
    let (tx_empty_id, rx_empty_id) = mpsc::channel(32);
    let err_empty_id = provider
        .stream_turn_typed(plan1.clone(), tx_empty_id)
        .await
        .expect_err("empty explicit functionCall.id MUST fail B4");
    let ev_empty_id = drain_events(rx_empty_id).await;
    assert!(matches!(
        err_empty_id,
        GoogleError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::EmptyExplicitCallId,
            ..
        }
    ));
    assert!(!ev_empty_id.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));

    // Missing/empty `functionCall.name` rejection!
    let (tx_empty_name, rx_empty_name) = mpsc::channel(32);
    let err_empty_name = provider
        .stream_turn_typed(plan1, tx_empty_name)
        .await
        .expect_err("empty functionCall.name MUST fail B4");
    let ev_empty_name = drain_events(rx_empty_name).await;
    assert!(matches!(
        err_empty_name,
        GoogleError::MalformedNativeCorrelation {
            kind: MalformedCorrelationKind::MissingOrEmptyFunctionName,
            ..
        }
    ));
    assert!(!ev_empty_name.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

// ============================================================================
// TEST 3: Safety / Recitation / PromptFeedback Isolation + `usageMetadata`
//         Accounting + Non-Streaming JSON Body Fallback
// ============================================================================

#[tokio::test]
async fn test_3_safety_recitation_prompt_block_isolation_and_usage_accounting() {
    // 1. SAFETY finishReason isolates streamed partial content & tool calls from canonical replay.
    let safety_sse = "data: {\"responseId\":\"gem_safe_01\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Partial unsafe draft\"},{\"functionCall\":{\"id\":\"fc_blocked\",\"name\":\"read_file\",\"args\":{\"path\":\"x\"}}}]},\"finishReason\":\"SAFETY\"}],\"usageMetadata\":{\"promptTokenCount\":220,\"candidatesTokenCount\":14,\"thoughtsTokenCount\":30,\"cachedContentTokenCount\":50,\"totalTokenCount\":264}}\n\n";

    // 2. RECITATION finishReason (via JSON chunk array fallback!).
    let recitation_json_array = json!([
        {
            "responseId": "gem_rec_01",
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Copyrighted text..." }] },
                "finishReason": "RECITATION"
            }],
            "usageMetadata": {
                "promptTokenCount": 180,
                "candidatesTokenCount": 20,
                "totalTokenCount": 200
            }
        }
    ]);

    // 3. promptFeedback.blockReason (prompt-level safety block with zero candidates!).
    let prompt_blocked_json = json!({
        "responseId": "gem_pf_01",
        "promptFeedback": {
            "blockReason": "PROHIBITED_CONTENT",
            "blockReasonMessage": "Prompt violates safety policy"
        },
        "usageMetadata": {
            "promptTokenCount": 95,
            "totalTokenCount": 95
        }
    });

    // 4. MALFORMED_FUNCTION_CALL finishReason -> isolated with FinishReason::Error.
    let malformed_fc_json = json!({
        "responseId": "gem_mfc_01",
        "candidates": [{
            "content": { "role": "model", "parts": [] },
            "finishReason": "MALFORMED_FUNCTION_CALL"
        }],
        "usageMetadata": {
            "promptTokenCount": 110,
            "candidatesTokenCount": 5,
            "totalTokenCount": 115
        }
    });

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(safety_sse)),
        Ok(json_ok(&recitation_json_array)),
        Ok(json_ok(&prompt_blocked_json)),
        Ok(json_ok(&malformed_fc_json)),
    ]));
    let provider = GoogleGeminiProvider::new(default_config(), broker).unwrap();

    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "test prompt".to_owned(),
            }],
        )],
        vec![sample_tool("read_file")],
    );

    // 1. SAFETY
    let (tx1, rx1) = mpsc::channel(32);
    let r1 = provider.stream_turn(plan.clone(), tx1).await.unwrap();
    let e1 = drain_events(rx1).await;
    assert_eq!(r1.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(r1.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(r1.tool_calls, [] as [oms_contracts::ToolCallSpec; 0]);
    assert_eq!(r1.usage.input_tokens, 220);
    assert_eq!(r1.usage.cached_input_tokens, 50);
    assert_eq!(r1.usage.reasoning_tokens, 30);
    assert_eq!(r1.usage.output_tokens, 44);
    assert!(
        !e1.iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    );
    assert!(e1.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "SAFETY"
    )));

    // 2. RECITATION
    let (tx2, rx2) = mpsc::channel(32);
    let r2 = provider.stream_turn(plan.clone(), tx2).await.unwrap();
    let e2 = drain_events(rx2).await;
    assert_eq!(r2.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(r2.assistant_content, [] as [ContentBlock; 0]);
    assert!(e2.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. } if code == "RECITATION"
    )));

    // 3. promptFeedback.blockReason
    let (tx3, rx3) = mpsc::channel(32);
    let r3 = provider.stream_turn(plan.clone(), tx3).await.unwrap();
    let e3 = drain_events(rx3).await;
    assert_eq!(r3.finish_reason, ProviderFinishReason::ContentFilter);
    assert_eq!(r3.assistant_content, [] as [ContentBlock; 0]);
    assert_eq!(r3.usage.input_tokens, 95);
    assert!(e3.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic {
            message,
            provider_code: Some(code),
        } if code == "PROHIBITED_CONTENT" && message.contains("Prompt violates safety policy")
    )));

    // 4. MALFORMED_FUNCTION_CALL
    let (tx4, rx4) = mpsc::channel(32);
    let r4 = provider.stream_turn(plan, tx4).await.unwrap();
    let e4 = drain_events(rx4).await;
    assert_eq!(r4.finish_reason, ProviderFinishReason::Error);
    assert_eq!(r4.assistant_content, [] as [ContentBlock; 0]);
    assert!(e4.iter().any(|event| matches!(
        event,
        ProviderEvent::RefusalDiagnostic { provider_code: Some(code), .. }
        if code == "MALFORMED_FUNCTION_CALL"
    )));
}

#[tokio::test]
async fn untrusted_finish_and_prompt_diagnostics_are_scrubbed_bounded_and_control_safe() {
    let unknown_reason = format!("  Bearer tok_finish\r\n\u{1b}[31m{}", "x".repeat(256));
    let prompt_reason = "  x-api-key: tok_prompt\r\n\u{1b}[32mblocked  ";
    let prompt_message = format!("  AIzaSyPromptSecret\r\n{}", "y".repeat(5_000));
    let unknown_reply = json!({
        "responseId": "gem_unknown_finish",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "partial reply" }] },
            "finishReason": unknown_reason
        }]
    });
    let prompt_blocked = json!({
        "responseId": "gem_untrusted_prompt_block",
        "promptFeedback": {
            "blockReason": prompt_reason,
            "blockReasonMessage": prompt_message
        }
    });
    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(json_ok(&unknown_reply)),
        Ok(json_ok(&prompt_blocked)),
    ]));
    let provider = GoogleGeminiProvider::new(default_config(), broker).unwrap();
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "test diagnostics".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (unknown_tx, unknown_rx) = mpsc::channel(32);
    let unknown_result = provider
        .stream_turn(plan.clone(), unknown_tx)
        .await
        .unwrap();
    let unknown_events = drain_events(unknown_rx).await;
    assert_eq!(unknown_result.finish_reason, ProviderFinishReason::Error);
    let (unknown_message, unknown_code) = unknown_events
        .iter()
        .find_map(|event| match event {
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code: Some(code),
            } => Some((message, code)),
            _ => None,
        })
        .expect("unknown finish diagnostic");
    assert!(unknown_code.contains("[REDACTED]"));
    assert!(!unknown_code.contains("tok_finish"));
    assert!(!unknown_code.chars().any(char::is_control));
    assert!(unknown_code.len() <= 131);
    assert!(!unknown_message.contains("tok_finish"));
    assert!(!unknown_message.chars().any(char::is_control));

    let (prompt_tx, prompt_rx) = mpsc::channel(32);
    let prompt_result = provider.stream_turn(plan, prompt_tx).await.unwrap();
    let prompt_events = drain_events(prompt_rx).await;
    assert_eq!(
        prompt_result.finish_reason,
        ProviderFinishReason::ContentFilter
    );
    let (prompt_diagnostic, prompt_code) = prompt_events
        .iter()
        .find_map(|event| match event {
            ProviderEvent::RefusalDiagnostic {
                message,
                provider_code: Some(code),
            } => Some((message, code)),
            _ => None,
        })
        .expect("prompt block diagnostic");
    assert!(prompt_code.contains("[REDACTED]"));
    assert!(!prompt_code.contains("tok_prompt"));
    assert!(!prompt_code.chars().any(char::is_control));
    assert!(prompt_code.len() <= 131);
    assert!(prompt_diagnostic.contains("[REDACTED]"));
    assert!(!prompt_diagnostic.contains("AIzaSyPromptSecret"));
    assert!(!prompt_diagnostic.chars().any(char::is_control));
    assert!(prompt_diagnostic.len() <= 4_200);
}

#[tokio::test]
async fn escalation_and_pup_limited_replies_are_isolated() {
    for reason in ["ESCALATION", "PUP_LIMITED_DISABLED"] {
        let body = sse_body(&[json!({
            "responseId": "gem_filtered",
            "candidates": [{
                "content": { "parts": [
                    { "text": "must not escape" },
                    { "functionCall": { "name": "read_file", "args": { "path": "x" } } }
                ] },
                "finishReason": reason
            }]
        })]);
        let (result, events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]).await;
        let reply = result.unwrap();
        assert_eq!(reply.finish_reason, ProviderFinishReason::ContentFilter);
        assert_eq!(reply.assistant_content, Vec::new());
        assert_eq!(reply.tool_calls, Vec::new());
        assert!(events.iter().any(|event| matches!(
            event,
            ProviderEvent::RefusalDiagnostic {
                provider_code: Some(code),
                ..
            } if code == reason
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
        );
    }
}

// ============================================================================
// TEST 4: Brokered `x-goog-api-key` + OAuth Mode + `RedirectPolicy::DenyAll`
//         + `oms-module.toml` Manifest Validation
// ============================================================================

#[tokio::test]
async fn test_4_brokered_auth_redirect_policy_and_manifest_validation() {
    // 1. Validate `oms-module.toml` against `oms_contracts::ModuleManifest`.
    let manifest_toml = include_str!("../oms-module.toml");
    let manifest = ModuleManifest::from_toml_str(manifest_toml)
        .expect("oms-module.toml MUST parse and pass ModuleManifest::validate");
    assert_eq!(manifest.module_id.as_str(), "oms/provider-google");
    assert_eq!(
        manifest.module_package_version,
        semver::Version::new(0, 1, 0)
    );
    assert_eq!(manifest.trust_class, TrustClass::TrustedStatic);
    assert_eq!(manifest.interfaces.len(), 1);
    let iface = &manifest.interfaces[0];
    assert_eq!(iface.slot, ContractSlot::Provider);
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::NetworkConnect {
            origin,
            protocol: NetworkProtocol::Https,
            redirect_policy: RedirectPolicy::DenyAll,
        } if origin == "https://generativelanguage.googleapis.com"
    )));
    assert!(iface.capabilities.iter().any(|cap| matches!(
        cap,
        CapabilitySpec::SecretUse {
            secret_handle,
            destination_origin,
            ..
        } if secret_handle.as_str() == "google-api-key"
            && destination_origin == "https://generativelanguage.googleapis.com"
    )));

    // 2. Reject forbidden `RedirectPolicy::AllowListedOrigins` and query-string `?key=`.
    let bad_redirect_cfg =
        default_config().with_redirect_policy(RedirectPolicy::AllowListedOrigins {
            origins: vec!["https://attacker.example".to_owned()],
        });
    assert!(matches!(
        GoogleGeminiProvider::new(bad_redirect_cfg, Arc::new(MockHttpBroker::new(Vec::new()))),
        Err(GoogleError::InvalidConfig(_))
    ));

    let bad_url_cfg = GoogleGeminiConfig::new(
        "https://generativelanguage.googleapis.com/v1beta?key=RAW_SECRET",
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-g").unwrap(),
        SecretHandleId::new("google-api-key").unwrap(),
    );
    assert!(matches!(
        GoogleGeminiProvider::new(bad_url_cfg, Arc::new(MockHttpBroker::new(Vec::new()))),
        Err(GoogleError::InvalidConfig(_))
    ));

    // 3. Verify brokered `x-goog-api-key`, OAuth `authorization: Bearer `, `RedirectPolicy::DenyAll`,
    //    live fencing epochs, `:streamGenerateContent?alt=sse` URL, and ZERO raw key leakage!
    let ok_resp = json!({
        "responseId": "gem_auth_01",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "pong" }] },
            "finishReason": "STOP"
        }],
        "usageMetadata": { "promptTokenCount": 5, "candidatesTokenCount": 1, "totalTokenCount": 6 }
    });
    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(json_ok(&ok_resp)),
        Ok(json_ok(&ok_resp)),
    ]));
    let epochs = Arc::new(AtomicEpochProvider::new(EpochSnapshot {
        lease_epoch: LeaseEpoch::new(4),
        policy_epoch: PolicyEpoch::new(9),
        capability_epoch: CapabilityEpoch::new(2),
    }));

    let key_provider = GoogleGeminiProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_epoch_provider(epochs.clone());

    let oauth_provider = GoogleGeminiProvider::new(
        default_config()
            .with_auth_mode(GoogleAuthMode::OAuthBearer)
            .with_stream(false),
        broker.clone(),
    )
    .unwrap()
    .with_epoch_provider(epochs);

    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let (tx1, _rx1) = mpsc::channel(16);
    key_provider.stream_turn(plan.clone(), tx1).await.unwrap();

    let (tx2, _rx2) = mpsc::channel(16);
    oauth_provider.stream_turn(plan, tx2).await.unwrap();

    let captured = broker.captured();
    assert_eq!(captured.len(), 2);

    // Check API-key brokered streaming request
    let req_key = &captured[0];
    assert_eq!(req_key.method, "POST");
    assert_eq!(
        req_key.url,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert!(!req_key.url.contains("key="));
    assert_eq!(
        req_key.secret_handle.as_ref().unwrap().as_str(),
        "google-api-key"
    );
    assert_eq!(req_key.credential_header.as_deref(), Some("x-goog-api-key"));
    assert_eq!(req_key.credential_prefix, None);
    assert_eq!(req_key.redirect_policy, RedirectPolicy::DenyAll);
    assert!(!req_key.headers.contains_key("x-goog-api-key"));
    assert!(!req_key.headers.contains_key("authorization"));
    assert_eq!(req_key.lease_epoch, LeaseEpoch::new(4));
    assert_eq!(req_key.policy_epoch, PolicyEpoch::new(9));
    assert_eq!(req_key.capability_epoch, CapabilityEpoch::new(2));

    // Check OAuth non-streaming request
    let req_oauth = &captured[1];
    assert_eq!(
        req_oauth.url,
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    );
    assert_eq!(
        req_oauth.credential_header.as_deref(),
        Some("authorization")
    );
    assert_eq!(req_oauth.credential_prefix.as_deref(), Some("Bearer "));
    assert!(!req_oauth.headers.contains_key("authorization"));
}

// ============================================================================
// TEST 5: Non-Empty Error Function Responses & Replay Digest Tamper Detection
// ============================================================================

#[tokio::test]
async fn test_5_error_tool_outcomes_and_replay_digest_integrity() {
    let error_cases = vec![
        ToolOutcome::Failed {
            error_code: String::new(),
            message: "  ".to_owned(),
            retryable: false,
        },
        ToolOutcome::Denied {
            reason: String::new(),
            hard_denial: true,
        },
        ToolOutcome::Cancelled {
            reason: "\n\t".to_owned(),
            non_execution_proven: false,
        },
        ToolOutcome::OutcomeUnknown {
            reason: String::new(),
            last_observed_state: EffectLifecycleState::Dispatched,
        },
        ToolOutcome::Completed {
            output: ToolOutput {
                content_blocks: Vec::new(),
                details_json: Value::Null,
                is_error: true,
                artifacts: Vec::new(),
            },
        },
    ];

    for outcome in &error_cases {
        let encoded = encode_tool_outcome(outcome);
        let err_str = encoded
            .get("error")
            .and_then(Value::as_str)
            .expect("error outcome MUST populate `error` key");
        assert_ne!(err_str.trim(), "");
    }

    // Tampered SHA-256 blob in ReplayPayloadStore MUST fail with ReplayIntegrityError.
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let tampered_ref = BlobRef::new(
        "blob:sha256:2222222222222222222222222222222222222222222222222222222222222222",
    )
    .unwrap();
    store.store_bytes(tampered_ref.clone(), b"corrupted-signature-blob".to_vec());

    let cfg = default_config();
    let mut plan = base_plan(
        1,
        vec![msg(1, None, 1, MessageRole::Assistant, Vec::new())],
        Vec::new(),
    );
    plan.replay_attachments.push(ReplayAttachment {
        owner: ModuleId::new(PROVIDER_MODULE_ID).unwrap(),
        format_version: semver::Version::new(0, 1, 0),
        scope: "turn:1:thought_signatures".to_owned(),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"base"),
        compatibility_key: cfg.compatibility_key(),
        payload_ref: tampered_ref,
        replay_mode: ReplayMode::SignedBlock,
    });

    let err = encode_generate_content_request_with_options(
        &cfg,
        &plan,
        &EncodeOptions::new().with_replay_store(store.as_ref()),
    )
    .expect_err("tampered SHA-256 replay blob MUST fail integrity check");

    assert!(matches!(err, GoogleError::ReplayIntegrityError(_)));
}

// ============================================================================
// TEST 6: Signature-Only Empty Thought/Text Parts + In-Band Error + HTTP Status
// ============================================================================

#[tokio::test]
async fn test_6_signature_only_empty_parts_and_error_handling() {
    let empty_thought_sig = "CiQBAgME_EMPTY_THOUGHT_SIG==";
    let tail_text_sig = "CiQBAgME_EMPTY_TEXT_CARRIER_SIG==";

    let sig_only_sse = format!(
        concat!(
            "data: {{\"responseId\":\"gem_sig_only\",\"candidates\":[{{\"content\":{{\"role\":\"model\",\"parts\":[{{\"thought\":true,\"text\":\"\",\"thoughtSignature\":\"{empty_thought_sig}\"}},{{\"text\":\"Concise answer.\"}},{{\"text\":\"\",\"thoughtSignature\":\"{tail_text_sig}\"}}]}},\"finishReason\":\"STOP\"}}]}}\n\n"
        ),
        empty_thought_sig = empty_thought_sig,
        tail_text_sig = tail_text_sig
    );

    let turn2_ok = json!({
        "responseId": "gem_sig_only_2",
        "candidates": [{
            "content": { "role": "model", "parts": [{ "text": "Follow-up ok" }] },
            "finishReason": "STOP"
        }]
    });

    let inband_err_sse = "data: {\"error\":{\"code\":429,\"message\":\"Resource exhausted\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n";

    let http_503 = Ok(HttpBrokerResponse {
        status: 503,
        headers: BTreeMap::new(),
        body: br#"{"error":{"code":503,"message":"Backend unavailable","status":"UNAVAILABLE"}}"#
            .to_vec(),
        final_url: format!(
            "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
        ),
        redirect_count: 0,
    });

    let broker = Arc::new(MockHttpBroker::new(vec![
        Ok(sse_ok(&sig_only_sse)),
        Ok(json_ok(&turn2_ok)),
        Ok(sse_ok(inband_err_sse)),
        http_503,
    ]));
    let provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker.clone(),
    )
    .unwrap();

    // Turn 1: empty-text thoughtSignature parts captured
    let (tx1, _rx1) = mpsc::channel(32);
    let r1 = provider
        .stream_turn(
            base_plan(
                1,
                vec![msg(
                    1,
                    None,
                    1,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "Hello".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx1,
        )
        .await
        .unwrap();

    // Turn 2: both empty-text thoughtSignature carriers replayed verbatim!
    let mut plan2 = base_plan(
        2,
        vec![
            msg(
                1,
                None,
                1,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Hello".to_owned(),
                }],
            ),
            msg(2, Some(1), 1, MessageRole::Assistant, r1.assistant_content),
            msg(
                3,
                Some(2),
                2,
                MessageRole::User,
                vec![ContentBlock::Text {
                    text: "Continue".to_owned(),
                }],
            ),
        ],
        Vec::new(),
    );
    plan2.replay_attachments = r1.replay_attachments;

    let (tx2, _rx2) = mpsc::channel(32);
    provider.stream_turn(plan2, tx2).await.unwrap();

    let body2: Value = serde_json::from_slice(&broker.captured()[1].body).unwrap();
    let model_parts = body2["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(model_parts.len(), 3);
    assert_eq!(model_parts[0]["thought"], true);
    assert_eq!(model_parts[0]["text"], "");
    assert_eq!(model_parts[0]["thoughtSignature"], empty_thought_sig);
    assert_eq!(model_parts[1]["text"], "Concise answer.");
    assert_eq!(model_parts[2]["text"], "");
    assert_eq!(model_parts[2]["thoughtSignature"], tail_text_sig);

    // In-band SSE error -> GoogleError::ProviderResponseFailed
    let (tx3, _rx3) = mpsc::channel(16);
    let err_inband = provider
        .stream_turn_typed(
            base_plan(
                3,
                vec![msg(
                    1,
                    None,
                    3,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "retry".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx3,
        )
        .await
        .expect_err("in-band error must fail");
    assert!(matches!(
        err_inband,
        GoogleError::ProviderResponseFailed {
            code: Some(ref code),
            ..
        } if code == "RESOURCE_EXHAUSTED"
    ));

    // HTTP 503 -> GoogleError::HttpStatus
    let (tx4, _rx4) = mpsc::channel(16);
    let err_http = provider
        .stream_turn_typed(
            base_plan(
                4,
                vec![msg(
                    1,
                    None,
                    4,
                    MessageRole::User,
                    vec![ContentBlock::Text {
                        text: "retry".to_owned(),
                    }],
                )],
                Vec::new(),
            ),
            tx4,
        )
        .await
        .expect_err("HTTP 503 must fail");
    assert!(matches!(
        err_http,
        GoogleError::HttpStatus {
            status: 503,
            provider_code: Some(ref code),
            ..
        } if code == "UNAVAILABLE"
    ));
}

// ============================================================================
// TEST 7: HTTP Error-Body Credential Scrubbing & Bounded Lazy SSE Parsing
// ============================================================================

#[tokio::test]
async fn test_7_error_body_scrubbing_and_sse_line_body_bounds() {
    let plan = base_plan(
        1,
        vec![msg(
            1,
            None,
            1,
            MessageRole::User,
            vec![ContentBlock::Text {
                text: "Ping".to_owned(),
            }],
        )],
        Vec::new(),
    );

    let endpoint = format!(
        "{DEFAULT_GOOGLE_API_BASE_URL}/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );

    // In-band error.
    let chunk = json!({ "error": {
        "status": format!("sk-in-status {}", "c ".repeat(200)),
        "message": format!("bad ya29.in-message {}", "m ".repeat(600))
    }});
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(&format!(
        "data: {chunk}\n\n"
    )))]));
    let provider = GoogleGeminiProvider::new(default_config(), broker).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    match provider
        .stream_turn_typed(plan.clone(), tx)
        .await
        .expect_err("an in-band error must fail")
    {
        GoogleError::ProviderResponseFailed { code, message, .. } => {
            let code = code.unwrap();
            assert!(code.starts_with("[REDACTED] c"), "{code}");
            assert!(code.len() <= 131, "{}", code.len());
            assert!(message.starts_with("bad [REDACTED] m"), "{message}");
            assert!(message.len() <= 515, "{}", message.len());
        }
        other => panic!("expected ProviderResponseFailed, got {other:?}"),
    }

    // 7A: JSON HTTP 400/401 echoing `AIza...`, `Bearer ...`, and `?key=...`
    let http_401_json = Ok(HttpBrokerResponse {
        status: 401,
        headers: BTreeMap::new(),
        body: br#"{"error":{"code":401,"status":"UNAUTHENTICATED","message":"API key not valid: AIzaSyD_FakeSecretKey987654321. Request URL https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent?key=raw_query_secret_55&alt=sse with Bearer ya29.oauth_secret_token_99."}}"#
            .to_vec(),
        final_url: endpoint.clone(),
        redirect_count: 0,
    });

    // 7B: Raw HTTP 500 leaking `x-goog-api-key: ...` and `AIza...`
    let http_500_raw = Ok(HttpBrokerResponse {
        status: 500,
        headers: BTreeMap::new(),
        body:
            b"Gateway failure for x-goog-api-key: AIzaSyAnotherLeak12345 and Bearer oauth_raw_888"
                .to_vec(),
        final_url: endpoint,
        redirect_count: 0,
    });

    let broker = Arc::new(MockHttpBroker::new(vec![http_401_json, http_500_raw]));
    let provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        broker,
    )
    .unwrap();

    let (tx1, _rx1) = mpsc::channel(8);
    let err1 = provider
        .stream_turn_typed(plan.clone(), tx1)
        .await
        .expect_err("HTTP 401 must fail");
    match err1 {
        GoogleError::HttpStatus {
            status,
            provider_code,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 401);
            assert_eq!(provider_code.as_deref(), Some("UNAUTHENTICATED"));
            assert!(!body_excerpt.contains("AIzaSyD_FakeSecretKey987654321"));
            assert!(!body_excerpt.contains("raw_query_secret_55"));
            assert!(!body_excerpt.contains("ya29.oauth_secret_token_99"));
            assert!(body_excerpt.contains("API key not valid: [REDACTED]."));
            assert!(body_excerpt.contains("?key=[REDACTED]&alt=sse"));
            assert!(body_excerpt.contains("Bearer [REDACTED]."));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    let (tx2, _rx2) = mpsc::channel(8);
    let err2 = provider
        .stream_turn_typed(plan, tx2)
        .await
        .expect_err("HTTP 500 must fail");
    match err2 {
        GoogleError::HttpStatus {
            status,
            body_excerpt,
            ..
        } => {
            assert_eq!(status, 500);
            assert!(!body_excerpt.contains("AIzaSyAnotherLeak12345"));
            assert!(!body_excerpt.contains("oauth_raw_888"));
            assert!(body_excerpt.contains("x-goog-api-key: [REDACTED]"));
            assert!(body_excerpt.contains("Bearer [REDACTED]"));
        }
        other => panic!("expected HttpStatus, got {other:?}"),
    }

    // 7C: Oversize SSE line (> MAX_SSE_LINE_BYTES) and oversize SSE body (> MAX_SSE_BODY_BYTES)
    let ctx = ParseContext {
        turn_id: TurnId::new(1),
        covered_entries: vec![1],
        base_projection_digest: ContentDigest::sha256_of(b"google-bounds"),
        compatibility_key: default_config().compatibility_key(),
        now_unix_ms: 1_700_000_000_000,
    };
    let alloc = LogicalCallIdAllocator::default();

    let mut oversize_line = String::with_capacity(MAX_SSE_LINE_BYTES + 32);
    oversize_line.push_str("data: ");
    oversize_line.extend(std::iter::repeat_n('g', MAX_SSE_LINE_BYTES + 1));
    oversize_line.push_str("\n\n");
    let (tx3, _rx3) = mpsc::channel(8);
    let err_line =
        parse_generate_content_stream(oversize_line.as_bytes(), &ctx, &alloc, None, &tx3)
            .await
            .expect_err("oversize Gemini SSE line must be rejected");
    assert!(matches!(
        err_line,
        GoogleError::MalformedResponse(ref message) if message.contains("frame data length")
    ));

    let oversize_body = vec![b':'; MAX_SSE_BODY_BYTES + 1];
    let (tx4, _rx4) = mpsc::channel(8);
    let err_body = parse_generate_content_stream(&oversize_body, &ctx, &alloc, None, &tx4)
        .await
        .expect_err("oversize Gemini SSE body must be rejected");
    assert!(matches!(
        err_body,
        GoogleError::MalformedResponse(ref message) if message.contains("body length")
    ));

    // 7D: Mixed CRLF/LF/CR SSE stream parses cleanly without `.replace()` allocations.
    let mixed_eol_sse = concat!(
        "data: {\"responseId\":\"gem_eol\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hello \"}]}}]}\r\n\r\n",
        "data: {\"responseId\":\"gem_eol\",\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Gemini\"}]},\"finishReason\":\"STOP\"}]}\r\r"
    );
    let (tx5, _rx5) = mpsc::channel(16);
    let res = parse_generate_content_stream(mixed_eol_sse.as_bytes(), &ctx, &alloc, None, &tx5)
        .await
        .expect("mixed EOL Gemini SSE must succeed");
    assert_eq!(res.finish_reason, ProviderFinishReason::Stop);
    assert_eq!(
        res.assistant_content,
        vec![ContentBlock::Text {
            text: "Hello Gemini".to_owned(),
        }]
    );
}

// ============================================================================
// Replies in a Tool Loop & Streamed Responses
// ============================================================================

type Chunk = Result<Vec<u8>, SdkError>;

/// Broker that returns one response as a stream. A buffered request fails.
struct StreamingBroker {
    response: Mutex<Option<HttpBrokerStreamResponse>>,
}

#[async_trait]
impl HttpCredentialBroker for StreamingBroker {
    async fn execute_http(&self, _req: HttpBrokerRequest) -> Result<HttpBrokerResponse, SdkError> {
        Err(SdkError::Internal("the provider must stream".to_owned()))
    }

    async fn execute_http_stream(
        &self,
        _req: HttpBrokerRequest,
    ) -> Result<HttpBrokerStreamResponse, SdkError> {
        Ok(self.response.lock().unwrap().take().unwrap())
    }
}

/// Provider whose next response has `chunks`. The response stays open while the sender lives.
fn streaming_provider(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (GoogleGeminiProvider, mpsc::Sender<Chunk>) {
    let (sender, receiver) = mpsc::channel(chunks.len() + 1);
    for chunk in chunks {
        sender.try_send(chunk).unwrap();
    }
    let response = HttpBrokerStreamResponse {
        status,
        headers: content_type
            .map(|value| ("content-type".to_owned(), value.to_owned()))
            .into_iter()
            .collect(),
        final_url: "https://provider.example".to_owned(),
        redirect_count: 0,
        chunks: receiver,
    };
    let broker = StreamingBroker {
        response: Mutex::new(Some(response)),
    };
    let provider = GoogleGeminiProvider::new(
        default_config().with_retry_policy(RetryPolicy::no_retry()),
        Arc::new(broker),
    )
    .unwrap()
    .with_clock(Arc::new(FixedClock::new(1_700_000_000_000)));
    (provider, sender)
}

fn first_plan() -> ProviderRequestPlan {
    base_plan(1, vec![first_message()], vec![sample_tool("read_file")])
}

fn first_message() -> CanonicalMessage {
    msg(
        1,
        None,
        1,
        MessageRole::User,
        vec![ContentBlock::Text {
            text: "Read a.rs".to_owned(),
        }],
    )
}

async fn run_chunks(
    status: u16,
    content_type: Option<&str>,
    chunks: Vec<Chunk>,
) -> (Result<ProviderTurnResult, GoogleError>, Vec<ProviderEvent>) {
    let (provider, sender) = streaming_provider(status, content_type, chunks);
    drop(sender);
    let (tx, rx) = mpsc::channel(32);
    let result = provider.stream_turn_typed(first_plan(), tx).await;
    let mut events = drain_events(rx).await;
    for event in &mut events {
        // The time differs between runs.
        if let ProviderEvent::RequestAcknowledged {
            acknowledged_at_unix_ms,
            ..
        } = event
        {
            *acknowledged_at_unix_ms = 0;
        }
    }
    (result, events)
}

fn split_chunks(body: &str, split: usize) -> Vec<Chunk> {
    let (head, tail) = body.as_bytes().split_at(split);
    vec![Ok(head.to_vec()), Ok(tail.to_vec())]
}

fn sse_body(frames: &[Value]) -> String {
    let frames: Vec<String> = frames
        .iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect();
    frames.concat()
}

/// Reply with a signed thought and one signed `read_file` call.
fn signed_tool_reply(step: u64) -> String {
    sse_body(&[
        json!({ "responseId": format!("resp_{step}"), "candidates": [{ "content": { "parts": [{
            "thought": true,
            "text": format!("Step {step} 東🦀"),
            "thoughtSignature": format!("thought_sig_{step}")
        }]}}]}),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [{
            "functionCall": {
                "id": format!("call_{step}"), "name": "read_file", "args": { "path": "a.rs" }
            },
            "thoughtSignature": format!("call_sig_{step}")
        }]}}], "usageMetadata": { "promptTokenCount": 3, "candidatesTokenCount": 2 }}),
    ])
}

fn reply_signatures(step: u64) -> Vec<String> {
    vec![format!("thought_sig_{step}"), format!("call_sig_{step}")]
}

/// Thought signatures in each model message of a request.
fn signatures_by_reply(body: &Value) -> Vec<Vec<String>> {
    body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|message| message["role"] == "model")
        .map(|message| {
            message["parts"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|part| part["thoughtSignature"].as_str().map(ToOwned::to_owned))
                .collect()
        })
        .collect()
}

/// Messages of a tool loop with `steps` provider steps, and the attachments of the replies.
async fn run_tool_loop(
    steps: u64,
) -> (
    Vec<HttpBrokerRequest>,
    Vec<CanonicalMessage>,
    Vec<ReplayAttachment>,
    Arc<InMemoryReplayPayloadStore>,
) {
    let store = Arc::new(InMemoryReplayPayloadStore::new());
    let broker = Arc::new(MockHttpBroker::new(
        (1..=steps)
            .map(|step| Ok(sse_ok(&signed_tool_reply(step))))
            .collect(),
    ));
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone())
        .unwrap()
        .with_replay_store(store.clone());

    let mut messages = vec![first_message()];
    let mut attachments = Vec::new();
    for step in 1..=steps {
        // The runtime gives each provider step its own turn ID.
        let mut plan = base_plan(step, messages.clone(), vec![sample_tool("read_file")]);
        plan.replay_attachments.clone_from(&attachments);
        let (tx, _rx) = mpsc::channel(32);
        let reply = provider.stream_turn(plan, tx).await.unwrap();
        attachments.extend(reply.replay_attachments);

        let call = reply.tool_calls[0].clone();
        messages.push(msg(
            2 * step,
            Some(2 * step - 1),
            step,
            MessageRole::Assistant,
            reply.assistant_content,
        ));
        messages.push(msg(
            2 * step + 1,
            Some(2 * step),
            step,
            MessageRole::Tool,
            vec![ContentBlock::ToolResult(ToolResultBlock {
                logical_call_id: call.logical_call_id,
                provider_call_id: call.provider_call_id,
                provider_item_id: None,
                tool_name: call.tool_name,
                outcome: ToolOutcome::Completed {
                    output: ToolOutput::text("fn main() {}"),
                },
            })],
        ));
    }
    (broker.captured(), messages, attachments, store)
}

#[tokio::test]
async fn signed_blocks_stay_with_their_reply_in_a_tool_loop() {
    let (requests, ..) = run_tool_loop(4).await;
    assert_eq!(requests.len(), 4);
    for (replies, request) in (0u64..).zip(&requests) {
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        let expected: Vec<Vec<String>> = (1..=replies).map(reply_signatures).collect();
        assert_eq!(
            signatures_by_reply(&body),
            expected,
            "after {replies} replies"
        );
    }
}

#[tokio::test]
async fn a_signed_block_never_moves_to_another_reply() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    for (turn, parent, expected) in [
        // The turn ID is enough.
        (1, None, reply_signatures(1)),
        // Without it, the reply is the child of the last covered entry.
        (50, Some(1), reply_signatures(1)),
        // A compaction dropped the reply, and a later one now follows the covered entry.
        (50, Some(3), Vec::new()),
    ] {
        let mut reply = messages[1].clone();
        reply.turn_id = TurnId::new(turn);
        reply.parent_entry_id = parent;
        let mut plan = base_plan(60, vec![first_message(), reply], Vec::new());
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_generate_content_request_with_options(
            &default_config(),
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        assert_eq!(
            signatures_by_reply(&encoded.body),
            [expected],
            "turn {turn}, parent {parent:?}"
        );
    }
}

#[tokio::test]
async fn signed_blocks_are_only_replayed_to_their_account_and_model_family() {
    let (_, messages, attachments, store) = run_tool_loop(1).await;
    let mut other_account = default_config();
    other_account.account_affinity = ProviderAccountAffinity::new("another account").unwrap();
    for (config, model, is_replayed) in [
        (default_config(), "gemini-2.5-pro", true),
        (default_config(), "models/gemini-2.5-pro-001", true),
        (default_config(), "gemini-3-pro", false),
        (other_account, "gemini-2.5-pro", false),
    ] {
        let mut plan = base_plan(2, messages.clone(), Vec::new());
        model.clone_into(&mut plan.model);
        plan.replay_attachments.clone_from(&attachments);
        let encoded = encode_generate_content_request_with_options(
            &config,
            &plan,
            &EncodeOptions::new().with_replay_store(store.as_ref()),
        )
        .unwrap();
        let expected = if is_replayed {
            reply_signatures(1)
        } else {
            Vec::new()
        };
        assert_eq!(signatures_by_reply(&encoded.body), [expected], "{model}");
    }
}

#[tokio::test]
async fn a_reply_does_not_depend_on_where_the_stream_is_split() {
    let body = signed_tool_reply(1);
    let sse = Some("text/event-stream");
    let (whole, whole_events) = run_chunks(200, sse, vec![Ok(body.clone().into_bytes())]).await;
    let whole = whole.unwrap();
    assert_eq!(
        whole.tool_calls[0].arguments_json,
        json!({ "path": "a.rs" })
    );
    assert!(whole.assistant_content.contains(&ContentBlock::Reasoning {
        text: "Step 1 東🦀".to_owned(),
        signature: Some(reply_signatures(1)[0].clone()),
    }));

    for content_type in [sse, None] {
        for split in 0..=body.len() {
            let (result, events) = run_chunks(200, content_type, split_chunks(&body, split)).await;
            assert_eq!(result.unwrap(), whole, "split at {split}, {content_type:?}");
            assert_eq!(events, whole_events, "split at {split}, {content_type:?}");
        }
    }
}

#[tokio::test]
async fn json_and_error_bodies_are_read_to_the_end() {
    let json_body = json!({ "candidates": [{
        "content": { "parts": [{ "text": "Done 東🦀" }] },
        "finishReason": "STOP"
    }]})
    .to_string();
    for content_type in [Some("application/json"), None] {
        for split in 0..=json_body.len() {
            let (result, _) = run_chunks(200, content_type, split_chunks(&json_body, split)).await;
            assert_eq!(
                result.unwrap().assistant_content,
                [ContentBlock::Text {
                    text: "Done 東🦀".to_owned()
                }],
                "split at {split}, {content_type:?}"
            );
        }
    }

    let error_body =
        json!({ "error": { "status": "UNAVAILABLE", "message": "Try again" } }).to_string();
    for split in 0..=error_body.len() {
        // The content type does not matter for an error.
        let chunks = split_chunks(&error_body, split);
        let (result, events) = run_chunks(503, Some("text/event-stream"), chunks).await;
        assert_eq!(
            result,
            Err(GoogleError::HttpStatus {
                status: 503,
                provider_code: Some("UNAVAILABLE".to_owned()),
                body_excerpt: "Try again".to_owned(),
                retryable: true,
                retry_after: None,
            }),
            "split at {split}"
        );
        assert_eq!(events, []);
    }
}

#[tokio::test]
async fn events_arrive_before_the_response_ends() {
    let body = signed_tool_reply(1);
    let (head, tail) = body.split_at(body.rfind("data: ").unwrap());
    let open_turn = || {
        let chunks = vec![Ok(head.as_bytes().to_vec())];
        let (provider, sender) = streaming_provider(200, Some("text/event-stream"), chunks);
        let (tx, rx) = mpsc::channel(32);
        let turn = tokio::spawn(async move { provider.stream_turn(first_plan(), tx).await });
        (turn, sender, rx)
    };

    // The first events are there while the rest of the response is still missing.
    let (turn, sender, mut events) = open_turn();
    assert!(matches!(
        events.recv().await,
        Some(ProviderEvent::RequestAcknowledged { .. })
    ));
    assert_eq!(
        events.recv().await,
        Some(ProviderEvent::ReasoningDelta {
            delta: "Step 1 東🦀".to_owned()
        })
    );
    sender.send(Ok(tail.as_bytes().to_vec())).await.unwrap();
    drop(sender);
    let result = turn.await.unwrap().unwrap();
    assert_eq!(result.finish_reason, ProviderFinishReason::ToolCalls);

    // A cancelled turn stops the transfer.
    let (turn, sender, mut events) = open_turn();
    assert!(events.recv().await.is_some());
    turn.abort();
    sender.closed().await;

    // A turn whose events nobody reads stops too.
    let (turn, sender, events) = open_turn();
    drop(events);
    sender.closed().await;
    assert!(matches!(turn.await.unwrap(), Err(SdkError::Cancelled(_))));
}

#[tokio::test]
async fn a_broken_or_oversized_stream_fails_after_its_first_events() {
    let body = signed_tool_reply(1);
    let (head, _) = body.split_at(body.rfind("data: ").unwrap());
    let reset = SdkError::Internal("connection reset".to_owned());
    let chunks = vec![Ok(head.as_bytes().to_vec()), Err(reset.clone())];
    let (result, events) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert_eq!(result, Err(GoogleError::Broker(reset)));
    assert!(events.contains(&ProviderEvent::ReasoningDelta {
        delta: "Step 1 東🦀".to_owned()
    }));

    let part = vec![b'z'; MAX_SSE_BODY_BYTES / 2];
    let chunks = vec![Ok(b"data: ".to_vec()), Ok(part.clone()), Ok(part)];
    let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert!(matches!(
        result,
        Err(GoogleError::Broker(SdkError::Internal(_)))
    ));

    let part = vec![b'z'; MAX_SSE_LINE_BYTES / 2 + 1];
    let chunks = vec![
        Ok(b"data: ".to_vec()),
        Ok(part.clone()),
        Ok(part),
        Ok(b"\n\n".to_vec()),
    ];
    let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
    assert!(matches!(
        result,
        Err(GoogleError::MalformedResponse(ref message)) if message.contains("frame data length")
    ));
}

#[tokio::test]
async fn a_call_signature_stays_with_its_call_when_the_runtime_renumbers_the_calls() {
    let reply = sse_body(&[
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "functionCall": { "name": "read_file", "args": { "path": "a.rs" } } },
            {
                "functionCall": { "name": "read_file", "args": { "path": "b.rs" } },
                "thoughtSignature": "sig_b"
            },
            { "functionCall": { "name": "read_file", "args": { "path": "c.rs" } } }
        ]}}]}),
    ]);
    let broker = Arc::new(MockHttpBroker::new(vec![Ok(sse_ok(&reply))]));
    let provider = GoogleGeminiProvider::new(default_config(), broker).unwrap();
    let (tx, _rx) = mpsc::channel(32);
    let mut reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    for (number, block) in (2u64..).zip(&mut reply.assistant_content) {
        if let ContentBlock::ToolCall(call) = block {
            call.logical_call_id = LogicalCallId::new(number);
        }
    }

    let assistant = msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        reply.assistant_content,
    );
    let mut plan = base_plan(2, vec![first_message(), assistant], Vec::new());
    plan.replay_attachments = reply.replay_attachments;
    let encoded = encode_generate_content_request_with_options(
        provider.config(),
        &plan,
        &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
    )
    .unwrap();
    let signatures: Vec<Option<&str>> = encoded.body["contents"][1]["parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|part| part["thoughtSignature"].as_str())
        .collect();
    assert_eq!(signatures, [None, Some("sig_b"), None]);
}

#[tokio::test]
async fn signed_text_and_thoughts_keep_their_position() {
    let parts = json!([
        { "text": "First a.rs." },
        { "thought": true, "text": "Hm", "thoughtSignature": "sig_thought" },
        { "text": "Then b.rs.", "thoughtSignature": "sig_text" },
        { "functionCall": { "id": "call_1", "name": "read_file", "args": {} } },
        { "text": "", "thoughtSignature": "sig_end" }
    ]);
    let reply = json!({ "candidates": [{
        "content": { "parts": parts }, "finishReason": "STOP"
    }]});
    let (provider, sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(reply.to_string().into_bytes())],
    );
    drop(sender);
    let (tx, _rx) = mpsc::channel(32);
    let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
    let encode = |content: Vec<ContentBlock>| {
        let assistant = msg(2, Some(1), 1, MessageRole::Assistant, content);
        let mut plan = base_plan(2, vec![first_message(), assistant], Vec::new());
        plan.replay_attachments
            .clone_from(&reply.replay_attachments);
        encode_generate_content_request_with_options(
            provider.config(),
            &plan,
            &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
        )
        .unwrap()
        .body["contents"][1]["parts"]
            .clone()
    };
    assert_eq!(encode(reply.assistant_content.clone()), parts);

    // A compaction drops the reasoning text, and redaction changes the signed text.
    let mut content = reply.assistant_content.clone();
    content.retain(|block| !matches!(block, ContentBlock::Reasoning { .. }));
    content[1] = ContentBlock::Text {
        text: "Then [REDACTED].".to_owned(),
    };
    let mut expected = parts;
    expected[2] = json!({ "text": "Then [REDACTED]." });
    assert_eq!(encode(content), expected);
}

#[tokio::test]
async fn a_stream_without_a_finish_reason_is_an_error() {
    let body = signed_tool_reply(1).replace("\"finishReason\":\"STOP\"", "\"index\":0");
    let (result, events) =
        run_chunks(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]).await;
    let error = result.unwrap_err();
    assert!(
        matches!(
            &error,
            GoogleError::IncompleteStream(message)
                if message.contains("ended before `finishReason`")
        ),
        "{error}"
    );
    assert!(!events.iter().any(|event| matches!(
        event,
        ProviderEvent::ToolCallProposed(_) | ProviderEvent::Completed(_)
    )));
}

#[test]
fn turn_local_recall_goes_next_to_the_last_user_message() {
    let text = |text: &str| {
        vec![ContentBlock::Text {
            text: text.to_owned(),
        }]
    };
    let mut resolver = InMemoryContributionResolver::new();
    let messages = vec![
        first_message(),
        msg(2, Some(1), 1, MessageRole::Assistant, text("Done.")),
        msg(3, Some(2), 2, MessageRole::User, text("And b.rs?")),
    ];
    let mut plan = base_plan(2, messages, Vec::new());
    for (id, placement) in [
        ("memory", PromptRegion::SessionStartMemory),
        ("recall", PromptRegion::TurnLocalRecall),
    ] {
        let content_ref = BlobRef::new(format!("blob:{id}")).unwrap();
        resolver.insert(content_ref.clone(), id);
        plan.rendered_contributions.push(InjectionReceipt {
            injection_id: id.to_owned(),
            module_digest: ArtifactDigest::sha256_of(b"module"),
            config_digest: ContentDigest::sha256_of(b"config"),
            renderer_version: semver::Version::new(1, 0, 0),
            placement,
            ordering_key: "a".to_owned(),
            rendered_content_ref: content_ref,
            rendered_content_digest: ContentDigest::sha256_of(id.as_bytes()),
            visibility_scope: ExecutionContextScope::UserGlobal,
            delivery_state: DeliveryState::Submitted,
            delivered_at_unix_ms: None,
        });
    }
    let body = encode_generate_content_request_with_options(
        &default_config(),
        &plan,
        &EncodeOptions::new().with_contribution_resolver(&resolver),
    )
    .unwrap()
    .body;
    let texts: Vec<Option<&str>> = body["contents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|turn| turn["parts"][0]["text"].as_str())
        .collect();
    assert_eq!(
        texts,
        ["memory", "Read a.rs", "Done.", "recall", "And b.rs?"].map(Some)
    );
}

#[tokio::test]
async fn a_reply_that_was_broken_off_is_not_reported_as_complete() {
    for (reason, expected, keeps_text) in [
        ("STOP", ProviderFinishReason::Stop, true),
        ("MAX_TOKENS", ProviderFinishReason::Length, true),
        ("OTHER", ProviderFinishReason::Error, true),
        ("LANGUAGE", ProviderFinishReason::Error, true),
    ] {
        let body = sse_body(&[json!({ "candidates": [{
            "content": { "parts": [{ "text": "Half of" }] }, "finishReason": reason
        }]})]);
        let chunks = vec![Ok(body.into_bytes())];
        let (result, _) = run_chunks(200, Some("text/event-stream"), chunks).await;
        let reply = result.unwrap();
        assert_eq!(reply.finish_reason, expected, "{reason}");
        assert_eq!(!reply.assistant_content.is_empty(), keeps_text, "{reason}");
    }
}

#[test]
fn a_base_url_error_does_not_show_the_url() {
    let mut config = default_config();
    config.api_base_url = "user:hunter2@llm.example.com".to_owned();
    let message = config.validate().unwrap_err().to_string();
    assert!(message.contains("must start with https://"), "{message}");
    assert!(!message.contains("hunter2"), "{message}");
}

#[tokio::test]
async fn malicious_model_ids_cannot_inject_rpc_actions_paths_queries_or_fragments() {
    let config = default_config();
    let base_messages = vec![first_message()];

    // First prove valid bare, `models/`-prefixed, and fallback empty plan models succeed (CS-53).
    for (model, expected_suffix) in [
        (
            "gemini-2.5-pro",
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
        (
            "models/gemini-2.5-pro-001",
            "/v1beta/models/gemini-2.5-pro-001:streamGenerateContent?alt=sse",
        ),
        (
            "",
            "/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
    ] {
        let mut plan = base_plan(1, base_messages.clone(), Vec::new());
        model.clone_into(&mut plan.model);
        let encoded =
            encode_generate_content_request_with_options(&config, &plan, &EncodeOptions::new())
                .unwrap_or_else(|err| panic!("valid model `{model}` must encode: {err}"));
        assert!(
            encoded.endpoint_url().ends_with(expected_suffix),
            "unexpected endpoint URL for `{model}`: {}",
            encoded.endpoint_url()
        );
    }

    assert_eq!(validate_model_id("gemini-2.5-pro"), Ok("gemini-2.5-pro"));
    assert_eq!(
        validate_model_id("models/gemini-2.5-pro-001"),
        Ok("gemini-2.5-pro-001")
    );
    assert_eq!(
        resolve_google_endpoint(&config, None).unwrap(),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        resolve_google_endpoint(&config, Some("")).unwrap(),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
    );
    assert_eq!(
        resolve_google_endpoint(&config, Some("models/gemini-2.5-pro-001")).unwrap(),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro-001:streamGenerateContent?alt=sse"
    );

    let overlong = "g".repeat(MAX_MODEL_ID_LEN + 1);
    let malicious_models: Vec<(&str, Option<&str>)> = vec![
        ("gemini-2.5-pro:batchGenerateContent#", None),
        ("gemini-2.5-pro?uploadType=media#", None),
        (
            "gemini-2.5-pro?KEY=AIzaModelSecretValue#",
            Some("AIzaModelSecretValue"),
        ),
        ("models/", None),
        ("models/models/gemini-2.5-pro", None),
        ("../files", None),
        ("models/../files", None),
        ("gemini-2.5-pro\\..\\files", None),
        ("gemini-2.5-pro%3abatchGenerateContent", None),
        ("gemini-2.5-pro&alt=json", None),
        ("gemini-2.5-pro#frag", None),
        ("gemini 2.5 pro", None),
        (" gemini-2.5-pro", None),
        ("gemini-2.5-pro ", None),
        ("gemini-2.5-pro\r", None),
        ("gemini-2.5-pro\n", None),
        ("gemini-2.5-pro\t", None),
        ("gemini-2.5-pro\r\n", None),
        ("\r\n", None),
        ("\t", None),
        ("gemini-2.5-pro\0", None),
        (".gemini-2.5-pro", None),
        ("gemini-2.5-pro.", None),
        ("gemini..pro", None),
        (overlong.as_str(), None),
    ];

    let broker = Arc::new(MockHttpBroker::new(Vec::new()));
    let provider = GoogleGeminiProvider::new(config.clone(), broker.clone()).unwrap();

    for (bad_model, secret_marker) in malicious_models {
        assert!(
            matches!(
                validate_model_id(bad_model),
                Err(GoogleError::InvalidConfig(_))
            ),
            "validate_model_id `{bad_model:?}` MUST fail"
        );
        assert!(
            matches!(
                config.try_endpoint_url_for_model(bad_model),
                Err(GoogleError::InvalidConfig(_))
            ),
            "try_endpoint_url_for_model `{bad_model:?}` MUST fail"
        );
        assert!(
            matches!(
                resolve_google_endpoint(&config, Some(bad_model)),
                Err(GoogleError::InvalidConfig(_))
            ),
            "resolve_google_endpoint `{bad_model:?}` MUST fail"
        );
        assert_eq!(
            config.endpoint_url_for_model(bad_model),
            "",
            "legacy endpoint_url_for_model `{bad_model:?}` MUST fail closed to empty string"
        );

        // 1. Config-level validation rejects the malicious model.
        let mut bad_cfg = config.clone();
        bad_model.clone_into(&mut bad_cfg.model);
        let cfg_err = bad_cfg
            .validate()
            .expect_err(&format!("config.model `{bad_model:?}` MUST be rejected"));
        assert!(
            matches!(
                resolve_google_endpoint(&bad_cfg, None),
                Err(GoogleError::InvalidConfig(_))
            ),
            "resolve_google_endpoint must reject untrimmed config.model `{bad_model:?}`"
        );
        assert!(
            matches!(cfg_err, GoogleError::InvalidConfig(_)),
            "expected InvalidConfig for config.model `{bad_model:?}`, got {cfg_err:?}"
        );
        if let Some(secret) = secret_marker {
            assert!(
                !cfg_err.to_string().contains(secret),
                "config error leaked secret marker: {cfg_err}"
            );
        }

        // 2. Per-request plan.model override is also rejected before encoding or hitting broker.
        let mut plan = base_plan(1, base_messages.clone(), Vec::new());
        bad_model.clone_into(&mut plan.model);
        let enc_err =
            encode_generate_content_request_with_options(&config, &plan, &EncodeOptions::new())
                .expect_err(&format!("plan.model `{bad_model:?}` MUST be rejected"));
        assert!(
            matches!(enc_err, GoogleError::InvalidConfig(_)),
            "expected InvalidConfig for plan.model `{bad_model:?}`, got {enc_err:?}"
        );
        if let Some(secret) = secret_marker {
            assert!(
                !enc_err.to_string().contains(secret),
                "encode error leaked secret marker: {enc_err}"
            );
        }

        // 3. End-to-end provider call fails closed BEFORE calling HttpCredentialBroker.
        let (tx, _rx) = mpsc::channel(4);
        let turn_err = provider
            .stream_turn_typed(plan, tx)
            .await
            .expect_err(&format!(
                "stream_turn_typed with plan.model `{bad_model:?}` MUST fail closed"
            ));
        assert!(
            matches!(turn_err, GoogleError::InvalidConfig(_)),
            "expected InvalidConfig from stream_turn_typed for `{bad_model:?}`, got {turn_err:?}"
        );
    }

    assert!(
        broker.captured().is_empty(),
        "broker MUST NOT receive any request when model validation fails"
    );

    // Encoded endpoints are read-only outside the crate and transport uses that validated URL.
    let encoded = encode_generate_content_request_with_options(
        &config,
        &base_plan(1, base_messages, Vec::new()),
        &EncodeOptions::new(),
    )
    .unwrap();
    let request = provider.build_http_request(&encoded).unwrap();
    assert_eq!(request.url, encoded.endpoint_url());
}

#[test]
fn base_url_validation_rejects_credential_query_params_userinfo_fragments_and_traversal() {
    let plan = base_plan(1, vec![first_message()], Vec::new());

    // First prove valid base URLs and complete GenerateContent endpoints succeed (CS-53).
    for (valid_url, expected_endpoint) in [
        (
            "https://generativelanguage.googleapis.com/v1beta",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
        (
            "https://gateway.example/gemini/v1beta/",
            "https://gateway.example/gemini/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
        (
            "https://gateway.example",
            "https://gateway.example/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent",
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:streamGenerateContent/",
            "https://gateway.example/v1/models/gemini-3-pro:streamGenerateContent",
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:generateContent/",
            "https://gateway.example/v1/models/gemini-3-pro:generateContent",
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:streamGenerateContent/?alt=sse",
            "https://gateway.example/v1/models/gemini-3-pro:streamGenerateContent?alt=sse",
        ),
    ] {
        let mut cfg = default_config();
        valid_url.clone_into(&mut cfg.api_base_url);
        cfg.validate()
            .unwrap_or_else(|err| panic!("valid api_base_url `{valid_url}` must validate: {err}"));
        let encoded =
            encode_generate_content_request_with_options(&cfg, &plan, &EncodeOptions::new())
                .unwrap_or_else(|err| {
                    panic!("valid api_base_url `{valid_url}` must encode: {err}")
                });
        assert_eq!(encoded.endpoint_url(), expected_endpoint);
    }

    let overlong_url = format!(
        "https://generativelanguage.googleapis.com/{}",
        "a".repeat(MAX_API_BASE_URL_LEN)
    );
    let invalid_urls: Vec<(&str, Option<&str>)> = vec![
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?KEY=AIzaSecretUpper",
            Some("AIzaSecretUpper"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&Key=AIzaSecretMixed",
            Some("AIzaSecretMixed"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?access_token=ya29.secret_tok",
            Some("ya29.secret_tok"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?ACCESS_TOKEN=ya29.secret_upper",
            Some("ya29.secret_upper"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?token=secret_tok_value",
            Some("secret_tok_value"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?api_key=secret_apikey_1",
            Some("secret_apikey_1"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?api-key=secret_apikey_2",
            Some("secret_apikey_2"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?apikey=secret_apikey_3",
            Some("secret_apikey_3"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?%6b%65%79=AIzaPercentEncoded",
            Some("AIzaPercentEncoded"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse;KEY=AIzaSemicolonSecret",
            Some("AIzaSemicolonSecret"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?%20key=AIzaSpaceSecret",
            Some("AIzaSpaceSecret"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta?KEY=AIzaBaseSecret",
            Some("AIzaBaseSecret"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta?alt=sse",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=json",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?foo=bar",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse&foo=bar",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/files?x=:generateContent",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta#frag",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse#frag",
            None,
        ),
        (
            "https://user:hunter2secret@generativelanguage.googleapis.com/v1beta",
            Some("hunter2secret"),
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:streamGenerateContent?x-goog-api-key=AIzaHeaderNameSecret",
            Some("AIzaHeaderNameSecret"),
        ),
        (
            "https://gateway.example/v1/models/gemini-2.5-pro:streamGenerateContent?Subscription-Key=GatewaySecret",
            Some("GatewaySecret"),
        ),
        (
            "https://gateway.example/v1/models/gemini-2.5-pro:streamGenerateContent?x-goog-api-%6bey=EncodedNameSecret",
            Some("EncodedNameSecret"),
        ),
        (
            "https://gateway.example/v1/models/gemini-2.5-pro:streamGenerateContent?oauth_token=OauthSecret",
            Some("OauthSecret"),
        ),
        (
            "https://gateway.example/key=PathSecret/v1beta",
            Some("PathSecret"),
        ),
        ("https://@generativelanguage.googleapis.com/v1beta", None),
        (
            "https://generativelanguage.googleapis.com/v1beta/../v1",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/%2e%2e/v1",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/%2fadmin",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/%5cadmin",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta\\..\\v1",
            None,
        ),
        (
            "https://evil.example\\@generativelanguage.googleapis.com/v1beta",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/:streamGenerateContent",
            None,
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:batchGenerateContent:streamGenerateContent",
            None,
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:streamGenerateContent/extra",
            None,
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:generateContent/extra",
            None,
        ),
        (
            "https://gateway.example/v1/models/gemini-3-pro:generateContent/models/gemini-3-pro:streamGenerateContent",
            None,
        ),
        ("https://", None),
        ("https://generativelanguage.googleapis.com/v1beta\r\n", None),
        (overlong_url.as_str(), None),
    ];

    for (bad_url, secret_marker) in invalid_urls {
        let mut cfg = default_config();
        bad_url.clone_into(&mut cfg.api_base_url);
        let err = cfg
            .validate()
            .expect_err(&format!("api_base_url `{bad_url}` MUST be rejected"));
        assert!(
            matches!(err, GoogleError::InvalidConfig(_)),
            "expected InvalidConfig for api_base_url `{bad_url}`, got {err:?}"
        );
        if let Some(secret) = secret_marker {
            assert!(
                !err.to_string().contains(secret),
                "api_base_url error leaked secret marker: {err}"
            );
        }
    }
}

#[tokio::test]
async fn unsigned_chunks_do_not_merge_into_already_signed_parts() {
    let run_and_replay = |sse_frames: &[Value]| {
        let body = sse_body(sse_frames);
        async move {
            let (provider, sender) =
                streaming_provider(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]);
            drop(sender);
            let (tx, _rx) = mpsc::channel(32);
            let reply = provider.stream_turn(first_plan(), tx).await.unwrap();
            let assistant = msg(
                2,
                Some(1),
                1,
                MessageRole::Assistant,
                reply.assistant_content.clone(),
            );
            let mut plan = base_plan(2, vec![first_message(), assistant], Vec::new());
            plan.replay_attachments
                .clone_from(&reply.replay_attachments);
            let replayed_parts = encode_generate_content_request_with_options(
                provider.config(),
                &plan,
                &EncodeOptions::new().with_replay_store(provider.replay_store().as_ref()),
            )
            .unwrap()
            .body["contents"][1]["parts"]
                .clone();
            (reply, replayed_parts)
        }
    };

    // Case 1: Streamed thought chunks with distinct signatures stay in one Reasoning block in
    // `assistant_content` while replaying every signed and unsigned piece verbatim without merging.
    let thought_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "First thought.", "thoughtSignature": "sig_thought_first" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "Second thought " }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "thought": true, "text": "done.", "thoughtSignature": "sig_thought_second" }
        ] } }] }),
    ];
    let (thought_reply, thought_replayed) = run_and_replay(&thought_frames).await;
    assert_eq!(
        thought_reply.assistant_content,
        vec![ContentBlock::Reasoning {
            text: "First thought.Second thought done.".to_owned(),
            signature: Some("sig_thought_first".to_owned()),
        }]
    );
    let expected_thought_parts = json!([
        { "thought": true, "text": "First thought.", "thoughtSignature": "sig_thought_first" },
        { "thought": true, "text": "Second thought " },
        { "thought": true, "text": "done.", "thoughtSignature": "sig_thought_second" }
    ]);
    assert_eq!(thought_replayed, expected_thought_parts);

    // Case 2: An empty signed text carrier followed by unsigned visible text stays in one Text
    // block and replays identically to single-chunk JSON.
    let carrier_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "", "thoughtSignature": "sig_carrier" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Visible " }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "answer." }
        ] } }] }),
    ];
    let (carrier_reply, carrier_replayed) = run_and_replay(&carrier_frames).await;
    assert_eq!(
        carrier_reply.assistant_content,
        vec![ContentBlock::Text {
            text: "Visible answer.".to_owned(),
        }]
    );
    let expected_carrier_parts = json!([
        { "text": "", "thoughtSignature": "sig_carrier" },
        { "text": "Visible answer." }
    ]);
    assert_eq!(carrier_replayed, expected_carrier_parts);

    // Compare directly against single-chunk JSON body parsing for chunk-boundary invariance.
    let single_chunk_json = json!({ "candidates": [{
        "content": { "parts": expected_carrier_parts },
        "finishReason": "STOP"
    }] });
    let (json_provider, json_sender) = streaming_provider(
        200,
        Some("application/json"),
        vec![Ok(single_chunk_json.to_string().into_bytes())],
    );
    drop(json_sender);
    let (json_tx, _json_rx) = mpsc::channel(32);
    let json_reply = json_provider
        .stream_turn(first_plan(), json_tx)
        .await
        .unwrap();
    let json_assistant = msg(
        2,
        Some(1),
        1,
        MessageRole::Assistant,
        json_reply.assistant_content.clone(),
    );
    let mut json_plan = base_plan(2, vec![first_message(), json_assistant], Vec::new());
    json_plan
        .replay_attachments
        .clone_from(&json_reply.replay_attachments);
    let json_replayed = encode_generate_content_request_with_options(
        json_provider.config(),
        &json_plan,
        &EncodeOptions::new().with_replay_store(json_provider.replay_store().as_ref()),
    )
    .unwrap()
    .body["contents"][1]["parts"]
        .clone();
    assert_eq!(
        carrier_reply.assistant_content,
        json_reply.assistant_content
    );
    assert_eq!(carrier_replayed, json_replayed);

    // Case 3: Two signed text parts with an unsigned delta in between stay in one Text block
    // while replaying all three wire pieces with their exact optional signatures.
    let text_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Part one.", "thoughtSignature": "sig_text_first" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Part " }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "two.", "thoughtSignature": "sig_text_second" }
        ] } }] }),
    ];
    let (text_reply, text_replayed) = run_and_replay(&text_frames).await;
    assert_eq!(
        text_reply.assistant_content,
        vec![ContentBlock::Text {
            text: "Part one.Part two.".to_owned(),
        }]
    );
    assert_eq!(
        text_replayed,
        json!([
            { "text": "Part one.", "thoughtSignature": "sig_text_first" },
            { "text": "Part " },
            { "text": "two.", "thoughtSignature": "sig_text_second" }
        ])
    );

    // Case 4: Unsigned chunks before a signed chunk never merge into the signed piece, repeated
    // signatures stay separate wire parts while retaining trailing held-back lookahead bytes on
    // their own signed piece, and trailing empty unsigned text chunks are ignored.
    let control_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "Open " }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "thought.", "thoughtSignature": "sig_open_thought" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "Same ", "thoughtSignature": "sig_same_text" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "sig <", "thoughtSignature": "sig_same_text" }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "" }
        ] } }] }),
    ];
    let (control_reply, control_replayed) = run_and_replay(&control_frames).await;
    assert_eq!(
        control_reply.assistant_content,
        vec![
            ContentBlock::Reasoning {
                text: "Open thought.".to_owned(),
                signature: Some("sig_open_thought".to_owned()),
            },
            ContentBlock::Text {
                text: "Same sig <".to_owned(),
            },
        ]
    );
    assert_eq!(
        control_replayed,
        json!([
            { "thought": true, "text": "Open " },
            { "thought": true, "text": "thought.", "thoughtSignature": "sig_open_thought" },
            { "text": "Same ", "thoughtSignature": "sig_same_text" },
            { "text": "sig <", "thoughtSignature": "sig_same_text" }
        ])
    );

    // Case 5 (Gemini 3): Streamed text ending with an empty signed carrier chunk stays in one
    // Text block and replays the trailing signed carrier without attaching it to earlier text.
    let gemini3_frames = [
        json!({ "candidates": [{ "content": { "parts": [{ "text": "The answer " }] } }] }),
        json!({ "candidates": [{ "content": { "parts": [{ "text": "is 4." }] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "text": "", "thoughtSignature": "sig_gemini3_tail" }
        ] } }] }),
    ];
    let (g3_reply, g3_replayed) = run_and_replay(&gemini3_frames).await;
    assert_eq!(
        g3_reply.assistant_content,
        vec![ContentBlock::Text {
            text: "The answer is 4.".to_owned(),
        }]
    );
    assert_eq!(
        g3_replayed,
        json!([
            { "text": "The answer is 4." },
            { "text": "", "thoughtSignature": "sig_gemini3_tail" }
        ])
    );

    // Case 6 (Gemini 2.5): First chunk signed (text or thought) followed by unsigned chunks and
    // a signed function call keeps one Text/Reasoning block while replaying every piece verbatim.
    let gemini25_text_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "I'll ", "thoughtSignature": "sig_g25_text" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "text": "read the file." }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            {
                "functionCall": { "id": "call_g25", "name": "read_file", "args": { "path": "a.rs" } },
                "thoughtSignature": "sig_g25_call"
            }
        ] } }] }),
    ];
    let (g25_reply, g25_replayed) = run_and_replay(&gemini25_text_frames).await;
    assert_eq!(g25_reply.assistant_content.len(), 2);
    assert_eq!(
        g25_reply.assistant_content[0],
        ContentBlock::Text {
            text: "I'll read the file.".to_owned(),
        }
    );
    assert_eq!(
        g25_replayed,
        json!([
            { "text": "I'll ", "thoughtSignature": "sig_g25_text" },
            { "text": "read the file." },
            {
                "functionCall": { "id": "call_g25", "name": "read_file", "args": { "path": "a.rs" } },
                "thoughtSignature": "sig_g25_call"
            }
        ])
    );

    // Gemini 2.5 first-chunk-signed thought retains the trailing unsigned thought on replay.
    let gemini25_thought_frames = [
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "I should ", "thoughtSignature": "sig_g25_thought" }
        ] } }] }),
        json!({ "candidates": [{ "content": { "parts": [
            { "thought": true, "text": "read the file." }
        ] } }] }),
        json!({ "candidates": [{ "finishReason": "STOP", "content": { "parts": [
            { "functionCall": { "id": "call_g25_t", "name": "read_file", "args": { "path": "a.rs" } } }
        ] } }] }),
    ];
    let (g25_thought_reply, g25_thought_replayed) = run_and_replay(&gemini25_thought_frames).await;
    assert_eq!(g25_thought_reply.assistant_content.len(), 2);
    assert_eq!(
        g25_thought_reply.assistant_content[0],
        ContentBlock::Reasoning {
            text: "I should read the file.".to_owned(),
            signature: Some("sig_g25_thought".to_owned()),
        }
    );
    assert_eq!(
        g25_thought_replayed,
        json!([
            { "thought": true, "text": "I should ", "thoughtSignature": "sig_g25_thought" },
            { "thought": true, "text": "read the file." },
            { "functionCall": { "id": "call_g25_t", "name": "read_file", "args": { "path": "a.rs" } } }
        ])
    );
}

#[tokio::test]
async fn broken_off_finish_reasons_suppress_tool_calls_and_report_error() {
    let has_proposed_tool = |events: &[ProviderEvent]| {
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ToolCallProposed(_)))
    };
    let has_replay_attachment = |events: &[ProviderEvent]| {
        events
            .iter()
            .any(|event| matches!(event, ProviderEvent::ReplayAttachmentProduced(_)))
    };

    let tool_call_part = json!({
        "functionCall": {
            "id": "fc_aborted_1",
            "name": "read_file",
            "args": { "path": "a.rs" }
        },
        "thoughtSignature": "sig_call"
    });

    // Positive controls: STOP, MAX_TOKENS, and CONTINUATION allow host tool calls to be
    // proposed and executed.
    for reason in ["STOP", "MAX_TOKENS", "CONTINUATION"] {
        let body = sse_body(&[json!({
            "responseId": "gem_allowed",
            "candidates": [{
                "content": { "parts": [tool_call_part.clone()] },
                "finishReason": reason
            }]
        })]);
        let (result, events) =
            run_chunks(200, Some("text/event-stream"), vec![Ok(body.into_bytes())]).await;
        let reply = result.unwrap();
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::ToolCalls,
            "{reason}"
        );
        assert_eq!(reply.tool_calls.len(), 1, "{reason}");
        assert!(has_proposed_tool(&events), "{reason}");
    }

    // Missing finishReason is incomplete: JSON and `[DONE]`-terminated SSE suppress tool calls.
    let missing_reason_json = json!({
        "responseId": "gem_missing_json",
        "candidates": [{
            "content": { "parts": [tool_call_part.clone()] }
        }]
    });
    let (json_res, json_events) = run_chunks(
        200,
        Some("application/json"),
        vec![Ok(missing_reason_json.to_string().into_bytes())],
    )
    .await;
    assert!(matches!(json_res, Err(GoogleError::MalformedResponse(_))));
    assert!(!has_proposed_tool(&json_events));
    assert!(
        !json_events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    let missing_reason_sse = format!("data: {missing_reason_json}\n\ndata: [DONE]\n\n");
    let (sse_res, sse_events) = run_chunks(
        200,
        Some("text/event-stream"),
        vec![Ok(missing_reason_sse.into_bytes())],
    )
    .await;
    assert!(matches!(sse_res, Err(GoogleError::IncompleteStream(_))));
    assert!(!has_proposed_tool(&sse_events));
    assert!(
        !sse_events
            .iter()
            .any(|event| matches!(event, ProviderEvent::Completed(_)))
    );

    // Broken-off replies suppress all tool calls and replay attachments while keeping arrived
    // text and unsigned reasoning and reporting ProviderFinishReason::Error.
    for reason in [
        "OTHER",
        "LANGUAGE",
        "TOO_MANY_TOOL_CALLS",
        "UNEXPECTED_ABORT",
    ] {
        let sse_frames = [
            json!({
                "responseId": "gem_broken_sse",
                "candidates": [{
                    "content": { "parts": [
                        { "thought": true, "text": "Checking file", "thoughtSignature": "sig_thought" },
                        { "text": "Partial reply" }
                    ] }
                }]
            }),
            json!({
                "responseId": "gem_broken_sse",
                "candidates": [{
                    "content": { "parts": [tool_call_part.clone()] },
                    "finishReason": reason
                }],
                "usageMetadata": {
                    "promptTokenCount": 50,
                    "candidatesTokenCount": 12,
                    "thoughtsTokenCount": 8,
                    "totalTokenCount": 70
                }
            }),
        ];
        let (result, events) = run_chunks(
            200,
            Some("text/event-stream"),
            vec![Ok(sse_body(&sse_frames).into_bytes())],
        )
        .await;
        let reply = result.unwrap();
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::Error,
            "sse {reason}"
        );
        assert!(reply.tool_calls.is_empty(), "sse {reason}");
        assert!(reply.replay_attachments.is_empty(), "sse {reason}");
        assert_eq!(
            reply.assistant_content,
            vec![
                ContentBlock::Reasoning {
                    text: "Checking file".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Partial reply".to_owned(),
                },
            ],
            "sse {reason}"
        );
        assert!(!has_proposed_tool(&events), "sse {reason}");
        assert!(!has_replay_attachment(&events), "sse {reason}");
        assert!(
            events.iter().any(|event| matches!(
                event,
                ProviderEvent::RefusalDiagnostic {
                    provider_code: Some(code),
                    ..
                } if code == reason
            )),
            "sse {reason} must carry the finish reason diagnostic"
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, ProviderEvent::UsageUpdate(_))),
            "sse {reason}"
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event, ProviderEvent::Completed(_))),
            "sse {reason}"
        );

        // Non-streaming JSON body with the same broken-off finishReason also suppresses tool calls.
        let json_payload = json!({
            "responseId": "gem_broken_json",
            "candidates": [{
                "content": { "parts": [
                    { "thought": true, "text": "Checking file", "thoughtSignature": "sig_thought" },
                    { "text": "Partial reply" },
                    tool_call_part.clone()
                ] },
                "finishReason": reason
            }]
        });
        let (result, events) = run_chunks(
            200,
            Some("application/json"),
            vec![Ok(json_payload.to_string().into_bytes())],
        )
        .await;
        let reply = result.unwrap();
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::Error,
            "json {reason}"
        );
        assert!(reply.tool_calls.is_empty(), "json {reason}");
        assert!(reply.replay_attachments.is_empty(), "json {reason}");
        assert_eq!(
            reply.assistant_content,
            vec![
                ContentBlock::Reasoning {
                    text: "Checking file".to_owned(),
                    signature: None,
                },
                ContentBlock::Text {
                    text: "Partial reply".to_owned(),
                },
            ],
            "json {reason}"
        );
        assert!(!has_proposed_tool(&events), "json {reason}");
        assert!(!has_replay_attachment(&events), "json {reason}");

        // A malformed or empty-name function call on a broken-off reply is also suppressed
        // cleanly without failing batch correlation validation.
        let broken_malformed = sse_body(&[json!({
            "responseId": "gem_broken_bad_call",
            "candidates": [{
                "content": { "parts": [
                    { "text": "Halfway" },
                    { "functionCall": { "id": "", "name": "", "args": {} } }
                ] },
                "finishReason": reason
            }]
        })]);
        let (result, events) = run_chunks(
            200,
            Some("text/event-stream"),
            vec![Ok(broken_malformed.into_bytes())],
        )
        .await;
        let reply = result.unwrap();
        assert_eq!(
            reply.finish_reason,
            ProviderFinishReason::Error,
            "malformed call {reason}"
        );
        assert!(reply.tool_calls.is_empty(), "malformed call {reason}");
        assert_eq!(
            reply.assistant_content,
            vec![ContentBlock::Text {
                text: "Halfway".to_owned(),
            }],
            "malformed call {reason}"
        );
        assert!(!has_proposed_tool(&events), "malformed call {reason}");
    }
}
