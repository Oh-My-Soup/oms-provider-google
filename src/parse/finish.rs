//! Finish reason classification and `usageMetadata` extraction for Gemini responses.

use oms_contracts::{ProviderFinishReason, TokenUsage};
use serde_json::Value;

use super::sanitize_diagnostic_label;

/// A Gemini finish reason parsed exactly once at the JSON boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GeminiFinishReason {
    Stop,
    MaxTokens,
    Continuation,
    Filtered(String),
    Malformed(String),
    Aborted(String),
}

impl GeminiFinishReason {
    pub(super) fn parse(raw: &str) -> Option<Self> {
        let reason = raw.trim();
        if reason.is_empty() || reason == "FINISH_REASON_UNSPECIFIED" {
            return None;
        }
        Some(match reason {
            "STOP" => Self::Stop,
            "MAX_TOKENS" => Self::MaxTokens,
            "CONTINUATION" => Self::Continuation,
            "MALFORMED_FUNCTION_CALL" | "MALFORMED_RESPONSE" | "UNEXPECTED_TOOL_CALL" => {
                Self::Malformed(reason.to_owned())
            }
            "SAFETY"
            | "RECITATION"
            | "PROHIBITED_CONTENT"
            | "BLOCKLIST"
            | "SPII"
            | "IMAGE_SAFETY"
            | "IMAGE_RECITATION"
            | "IMAGE_PROHIBITED_CONTENT"
            | "ESCALATION"
            | "PUP_LIMITED_DISABLED" => Self::Filtered(reason.to_owned()),
            _ => Self::Aborted(sanitize_diagnostic_label(reason)),
        })
    }

    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Stop => "STOP",
            Self::MaxTokens => "MAX_TOKENS",
            Self::Continuation => "CONTINUATION",
            Self::Filtered(reason) | Self::Malformed(reason) | Self::Aborted(reason) => reason,
        }
    }

    pub(super) const fn is_isolated(&self) -> bool {
        matches!(self, Self::Filtered(_) | Self::Malformed(_))
    }

    pub(super) const fn is_aborted(&self) -> bool {
        matches!(self, Self::Aborted(_))
    }

    pub(super) const fn provider_finish_reason(
        &self,
        has_host_tool_calls: bool,
    ) -> ProviderFinishReason {
        match self {
            Self::Malformed(_) | Self::Aborted(_) => ProviderFinishReason::Error,
            Self::Filtered(_) => ProviderFinishReason::ContentFilter,
            Self::Stop | Self::MaxTokens | Self::Continuation if has_host_tool_calls => {
                ProviderFinishReason::ToolCalls
            }
            Self::MaxTokens | Self::Continuation => ProviderFinishReason::Length,
            Self::Stop => ProviderFinishReason::Stop,
        }
    }
}

pub(super) fn parse_usage_metadata(val: &Value) -> Option<TokenUsage> {
    if !val.is_object() {
        return None;
    }
    let candidates = val
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = val
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = val
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let prompt = val
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| total.saturating_sub(candidates.saturating_add(thoughts)));
    let cached = val
        .get("cachedContentTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(prompt);

    Some(TokenUsage {
        input_tokens: prompt,
        output_tokens: candidates.saturating_add(thoughts),
        cached_input_tokens: cached,
        reasoning_tokens: thoughts,
    })
}

#[cfg(test)]
mod tests {
    use oms_contracts::ProviderFinishReason::{ContentFilter, Error, Length, Stop, ToolCalls};

    use super::GeminiFinishReason;

    #[test]
    fn finish_reason_is_parsed_and_classified_once() {
        let cases = [
            ("STOP", ToolCalls, Stop),
            ("MAX_TOKENS", ToolCalls, Length),
            ("CONTINUATION", ToolCalls, Length),
            ("OTHER", Error, Error),
            ("LANGUAGE", Error, Error),
            ("TOO_MANY_TOOL_CALLS", Error, Error),
            ("SAFETY", ContentFilter, ContentFilter),
            ("RECITATION", ContentFilter, ContentFilter),
            ("ESCALATION", ContentFilter, ContentFilter),
            ("PUP_LIMITED_DISABLED", ContentFilter, ContentFilter),
            ("MALFORMED_FUNCTION_CALL", Error, Error),
            ("UNEXPECTED_TOOL_CALL", Error, Error),
        ];
        for (raw, expected_with_tools, expected_without_tools) in cases {
            let reason = GeminiFinishReason::parse(raw).expect("specified finish reason");
            assert_eq!(
                reason.provider_finish_reason(true),
                expected_with_tools,
                "{raw}"
            );
            assert_eq!(
                reason.provider_finish_reason(false),
                expected_without_tools,
                "{raw}"
            );
        }
        assert!(GeminiFinishReason::parse("").is_none());
        assert!(GeminiFinishReason::parse(" FINISH_REASON_UNSPECIFIED ").is_none());
        assert_eq!(
            GeminiFinishReason::parse(" STOP "),
            Some(GeminiFinishReason::Stop)
        );
    }

    #[test]
    fn unknown_finish_reason_is_scrubbed_bounded_and_control_safe() {
        let raw = format!("  Bearer tok_123\r\n\u{1b}[31m{}", "x".repeat(256));
        let reason = GeminiFinishReason::parse(&raw).expect("unknown reason");
        let GeminiFinishReason::Aborted(clean) = reason else {
            panic!("unknown finish reason must be aborted");
        };
        assert!(clean.contains("[REDACTED]"));
        assert!(!clean.contains("tok_123"));
        assert!(!clean.chars().any(char::is_control));
        assert!(clean.len() <= 131);
        assert_eq!(clean, clean.trim());
    }
}
