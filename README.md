# oms-provider-google

Google Gemini provider for [OMS](https://github.com/Oh-My-Soup/oms-next). It uses the GenerateContent API with streaming, function calls and thought signature replay.

## Use

```bash
oms-next module enable google --apply
```

`gemini` also works as the module name. Select it with `--provider google`. The default model is `gemini-2.5-pro`.

Set one key or token. The first one set wins, in this order.

| Variable | Purpose |
| --- | --- |
| `GEMINI_API_KEY` | API key |
| `GOOGLE_API_KEY` | API key |
| `GOOGLE_OAUTH_ACCESS_TOKEN` | OAuth bearer token |
| `GEMINI_API_BASE_URL` or `GOOGLE_GEMINI_BASE_URL` | Optional. Replaces `https://generativelanguage.googleapis.com/v1beta` |

Thought signatures are sent back only to the same endpoint, account and model family. After a switch to another model, older signatures are left out.

## Behavior

- **Pre-delta retries**: Transient HTTP failures (`408`, `424`, `429`, `500`, `502`, `503`, `504`, `529`), pre-delta connection losses, transient in-band stream errors, premature stream EOF before `finishReason`, and benign empty `STOP` completions retry automatically within `GoogleGeminiConfig::retry_policy` strictly before any observable output delta is emitted. Retry delays honor `Retry-After` / `retry-after-ms` headers and `google.rpc.RetryInfo` `retryDelay` fields from both HTTP and in-stream JSON error objects; request timeouts (`TimedOut`) fail immediately without retrying. With retries enabled, a turn can wait across multiple backoff intervals up to `retry_policy.max_total_wait()` (default 120 s) in addition to `timeout_ms`.
- **Inline images**: When an `ImagePayloadResolver` is attached, `image/png`, `image/jpeg`, and `image/webp` blocks are validated against `blob:sha256:` digests and encoded as Gemini `inlineData` parts, at most 3,600 of them and 16 MiB of base64 per request (newest images first, leaving > 3.2 MB of text/JSON headroom beneath Google's 20 MB inline `generateContent` request limit). When no resolver is configured, or when an image has an unsupported media type (such as `image/gif` or legacy `application/octet-stream`), is empty, missing, not content-addressed, or does not fit into the rest of the per-request limits, it falls back to `[image_ref: ...]` placeholder text; SHA-256 digest mismatches fail closed. Gemini 3+ models attach tool-result images in `functionResponse.parts`; older models deliver labeled tool-result images in a separate follow-up `user` turn.
- **Request options**: `SamplingParams` map to `generationConfig` (rejecting more than 5 stop sequences fail-closed), `ServiceTier` maps `Fast`/`UltraFast` to `"priority"` and `Slow` to `"flex"`, and `cachedContent` is preserved as configured.

## Permissions

- Network: `https://generativelanguage.googleapis.com`
- Secret: `google-api-key`, for `https://generativelanguage.googleapis.com`

These are the manifest defaults. `oms-next` connects to the configured endpoint, including a custom one, and sends the credential there.

## Development

Requires Rust 1.100.1. Clone `oms-contracts` next to this repo.

```bash
cargo test
```

## License

[MIT](LICENSE)
