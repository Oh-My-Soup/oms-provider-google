//! Comprehensive test suite for `oms-provider-google`
//! (RFC-0001 v5 §§4.4 Slot 1, 5.2, 7 Phase 2, R9–R11, R19, B4).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    ApprovalSeverity, AttemptId, AuthorizationDomain, BlobRef, BranchId, CanonicalMessage,
    CapabilityEpoch, CapabilitySpec, ContentBlock, ContentDigest, ContractSlot,
    EffectLifecycleState, HttpBrokerRequest, HttpBrokerResponse, LeaseEpoch, MessageRole, ModuleId,
    ModuleManifest, MountMode, NetworkProtocol, PolicyEpoch, ProviderAccountAffinity,
    ProviderEvent, ProviderFinishReason, ProviderRequestPlan, RedirectPolicy, ReplayAttachment,
    ReplayCompatibilityKey, ReplayMode, RunId, SchedulingClass, SecretHandleId, SessionId,
    SpeculationClass, ToolDescriptor, ToolOutcome, ToolOutput, ToolResultBlock, TrustClass, TurnId,
};
use oms_provider_google::{
    AtomicEpochProvider, DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, EpochSnapshot, FixedClock,
    GOOGLE_GEMINI_API_FAMILY, GoogleAuthMode, GoogleError, GoogleGeminiConfig,
    GoogleGeminiProvider, GoogleThinkingConfig, GoogleThinkingLevel, InMemoryReplayPayloadStore,
    LogicalCallIdAllocator, MAX_SSE_BODY_BYTES, MAX_SSE_LINE_BYTES, MalformedCorrelationKind,
    PROVIDER_MODULE_ID, ParseContext, ReplayPayloadStore,
    encode_generate_content_request_with_options, encode_tool_outcome,
    parse_generate_content_stream,
};
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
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

    // Check model turn parts: verbatim thoughtSignature preserved on BOTH thought AND functionCall!
    let model_parts = body2["contents"][1]["parts"].as_array().unwrap();
    assert_eq!(body2["contents"][1]["role"], "model");
    assert_eq!(model_parts[0]["thought"], true);
    assert_eq!(model_parts[0]["text"], "Checking workspace files first.");
    assert_eq!(model_parts[0]["thoughtSignature"], thought_sig);
    assert_eq!(model_parts[1]["text"], "Inspecting Cargo.toml and src.");
    assert_eq!(model_parts[2]["functionCall"]["name"], "read_file");
    assert_eq!(model_parts[2]["functionCall"]["id"], "fc_01");
    assert_eq!(model_parts[2]["thoughtSignature"], fc_sig);
    assert_eq!(model_parts[3]["functionCall"]["name"], "list_dir");
    assert_eq!(model_parts[3]["functionCall"]["id"], "fc_02");
    assert!(model_parts[3].get("thoughtSignature").is_none());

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
    let provider = GoogleGeminiProvider::new(default_config(), broker.clone()).unwrap();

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
// TEST 7 (M4): HTTP Error-Body Credential Scrubbing & Bounded Lazy SSE Parsing
// ============================================================================

#[tokio::test]
async fn test_7_m4_error_body_scrubbing_and_sse_line_body_bounds() {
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
        GoogleError::ProviderResponseFailed { code, message } => {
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
    let provider = GoogleGeminiProvider::new(default_config(), broker).unwrap();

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
        GoogleError::MalformedResponse(ref message) if message.contains("line length")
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
