//! Regression tests for `oms-provider-google` multimodal `ImageRef` encoding and per-request
//! `ModelRequestOptions` (`SamplingParams`, 5-stop-sequence cap, `ServiceTier`, `CacheRetention`).

#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use oms_contracts::{
    AttemptId, AuthorizationDomain, BlobRef, BranchId, CacheRetention, CanonicalMessage,
    ContentBlock, ContentDigest, ExecutionOwner, HttpBrokerRequest, HttpBrokerResponse,
    LogicalCallId, MessageRole, ModelRequestOptions, ModelRole, ProviderAccountAffinity,
    ProviderCallId, ProviderFinishReason, ProviderRequestEnvelope, ProviderRequestPlan, RunId,
    SamplingParams, SecretHandleId, ServiceTier, SessionId, ToolCallSpec, ToolOutcome, ToolOutput,
    ToolResultBlock, TurnId,
};
use oms_provider_google::{
    DEFAULT_GOOGLE_API_BASE_URL, EncodeOptions, GoogleError, GoogleGeminiConfig,
    GoogleGeminiProvider, GoogleThinkingConfig, GoogleThinkingLevel, ImageEncodeError,
    ImagePayloadLookup, ImagePayloadResolver, InMemoryImagePayloadResolver,
    MAX_GOOGLE_STOP_SEQUENCES, MAX_TOTAL_INLINE_IMAGE_BYTES,
    encode_generate_content_request_with_options, encode_tool_outcome,
    model_supports_function_response_parts,
};
use oms_provider_support::media::encode_base64;
use oms_sdk::{HttpCredentialBroker, Provider, SdkError};
use serde_json::{Value, json};
use tokio::sync::mpsc;

fn sha256_blob_ref(bytes: &[u8]) -> BlobRef {
    BlobRef::new(format!(
        "blob:sha256:{}",
        ContentDigest::sha256_of(bytes).as_hex()
    ))
    .unwrap()
}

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

fn default_config() -> GoogleGeminiConfig {
    GoogleGeminiConfig::new(
        DEFAULT_GOOGLE_API_BASE_URL,
        "gemini-2.5-pro",
        ProviderAccountAffinity::new("acct-google-options").unwrap(),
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

    // 1. Disallowed, legacy (`application/octet-stream`), or injected MIME types and empty
    //    payloads degrade cleanly to `[image_ref: ...]` placeholder text so imported sessions
    //    never brick subsequent turns.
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
        let degraded = encode_generate_content_request_with_options(
            &config,
            &bad_plan,
            &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
        )
        .unwrap_or_else(|err| {
            panic!("MIME `{bad_mime}` must degrade to placeholder text: {err:?}")
        });
        assert_eq!(
            degraded.body["contents"][0]["parts"][0],
            json!({ "text": format!("[image_ref: {bad_mime} {valid_ref}]") })
        );
    }

    // 2. Empty image payload also degrades to placeholder text.
    let empty_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: empty_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    let empty_degraded = encode_generate_content_request_with_options(
        &config,
        &empty_plan,
        &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
    )
    .expect("empty image payload must degrade to placeholder text");
    assert_eq!(
        empty_degraded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {empty_ref}]") })
    );

    // 3. A BlobRef that is not content-addressed degrades to placeholder text.
    let non_hashed_plan = sample_plan(vec![user_message(
        1,
        vec![ContentBlock::ImageRef {
            blob_ref: non_hashed_ref.clone(),
            media_type: "image/png".to_owned(),
        }],
    )]);
    let non_hashed_degraded = encode_generate_content_request_with_options(
        &config,
        &non_hashed_plan,
        &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
    )
    .expect("a blob ref without a digest must degrade to placeholder text");
    assert_eq!(
        non_hashed_degraded.body["contents"][0]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {non_hashed_ref}]") })
    );

    // 4. SHA-256 digest mismatch fails closed before touching the broker.
    let broker = Arc::new(QueuedHttpBroker::new(Vec::new()));
    let provider = GoogleGeminiProvider::new(config.clone(), broker.clone())
        .unwrap()
        .with_image_resolver(resolver.clone());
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
    assert!(model_supports_function_response_parts("gemini-helium"));
    assert!(model_supports_function_response_parts("gemini-pro-latest"));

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
        // 1. Unsupported/legacy MIME types and empty payloads degrade cleanly to placeholder text.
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
            let degraded = encode_generate_content_request_with_options(
                &config,
                &plan,
                &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
            )
            .unwrap_or_else(|err| {
                panic!(
                    "role={role:?} MIME `{bad_mime}` is_error={is_error} must degrade to placeholder: {err:?}"
                )
            });
            let expected_key = if is_error { "error" } else { "output" };
            assert_eq!(
                degraded.body["contents"][1]["parts"][0]["functionResponse"]["response"],
                json!({ expected_key: format!("[image_ref: {bad_mime} {valid_ref}]") })
            );
        }

        // 2. Empty image payload degrades to placeholder text.
        let empty_plan = make_tool_image_plan(role, empty_ref.clone(), "image/png", false);
        let empty_degraded = encode_generate_content_request_with_options(
            &config,
            &empty_plan,
            &EncodeOptions::new().with_image_resolver(resolver.as_ref()),
        )
        .expect("empty tool-result image must degrade to placeholder text");
        assert_eq!(
            empty_degraded.body["contents"][1]["parts"][0]["functionResponse"]["response"],
            json!({ "output": format!("[image_ref: image/png {empty_ref}]") })
        );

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
    // Two 10 MiB raw images expand to ~13.3 MiB base64 each (~26.6 MiB total > 16 MiB base64 cap),
    // verifying the budget counts wire-encoded base64 bytes and stays well beneath Google's 20 MB
    // inline request ceiling.
    let ten_mib = 10 * 1024 * 1024;
    let old_bytes = vec![0x11u8; ten_mib];
    let new_bytes = vec![0x22u8; ten_mib];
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
    .expect("two 10 MiB images exceeding 16 MiB base64 budget must keep newest and degrade oldest");

    assert!(
        encoded.body_bytes.len() < 20_000_000,
        "serialized request body ({} bytes) must remain under Google's 20 MB inline ceiling",
        encoded.body_bytes.len()
    );
    const {
        assert!(MAX_TOTAL_INLINE_IMAGE_BYTES <= 16 * 1024 * 1024);
    }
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

#[test]
fn an_image_above_the_request_budget_does_not_displace_older_images() {
    let small = b"\x89PNG\r\n\x1a\nsmall".to_vec();
    let large = vec![0x33u8; 13 * 1024 * 1024];
    let small_ref = sha256_blob_ref(&small);
    let large_ref = sha256_blob_ref(&large);

    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(small_ref.clone(), small.clone());
    resolver.insert(large_ref.clone(), large);

    let image_message = |entry_id: u64, blob_ref: &BlobRef| {
        user_message(
            entry_id,
            vec![ContentBlock::ImageRef {
                blob_ref: blob_ref.clone(),
                media_type: "image/png".to_owned(),
            }],
        )
    };
    let plan = sample_plan(vec![
        image_message(1, &small_ref),
        image_message(2, &large_ref),
    ]);
    let encoded = encode_generate_content_request_with_options(
        &default_config(),
        &plan,
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    assert_eq!(
        encoded.body["contents"][0]["parts"][0]["inlineData"]["data"],
        json!(encode_base64(&small))
    );
    assert_eq!(
        encoded.body["contents"][1]["parts"][0],
        json!({ "text": format!("[image_ref: image/png {large_ref}]") })
    );
}

#[test]
fn one_request_has_at_most_3600_images_and_the_newest_are_sent() {
    let bytes = b"\x89PNG\r\n\x1a\ncount".to_vec();
    let blob_ref = sha256_blob_ref(&bytes);
    let mut resolver = InMemoryImagePayloadResolver::new();
    resolver.insert(blob_ref.clone(), bytes);

    let image = ContentBlock::ImageRef {
        blob_ref: blob_ref.clone(),
        media_type: "image/png".to_owned(),
    };
    let encoded = encode_generate_content_request_with_options(
        &default_config(),
        &sample_plan(vec![user_message(1, vec![image; 3_601])]),
        &EncodeOptions::new().with_image_resolver(&resolver),
    )
    .unwrap();

    let parts = encoded.body["contents"][0]["parts"].as_array().unwrap();
    assert_eq!(parts.len(), 3_601);
    assert_eq!(
        parts[0],
        json!({ "text": format!("[image_ref: image/png {blob_ref}]") })
    );
    assert!(
        parts[1..]
            .iter()
            .all(|part| part.get("inlineData").is_some())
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
