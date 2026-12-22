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
