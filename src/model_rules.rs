//! Capability rules for Google Gemini models (`CS-85`).

use oms_provider_support::{ModelRule, find_model_rule};

/// Per-model request capabilities for Google Gemini `GenerateContent`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoogleModelCapabilities {
    /// Whether the model accepts nested `functionResponse.parts` for multimodal tool outputs.
    pub supports_function_response_parts: bool,
}

const GEMINI_3_PLUS: GoogleModelCapabilities = GoogleModelCapabilities {
    supports_function_response_parts: true,
};

const GEMINI_LEGACY: GoogleModelCapabilities = GoogleModelCapabilities {
    supports_function_response_parts: false,
};

/// Ordered capability rules matched against normalized Gemini model identifiers.
pub const MODEL_RULES: &[ModelRule<GoogleModelCapabilities>] = &[
    ModelRule {
        pattern: "gemini-4*",
        capabilities: GEMINI_3_PLUS,
    },
    ModelRule {
        pattern: "gemini-3*",
        capabilities: GEMINI_3_PLUS,
    },
    ModelRule {
        pattern: "gemini-2*",
        capabilities: GEMINI_LEGACY,
    },
    ModelRule {
        pattern: "gemini-1*",
        capabilities: GEMINI_LEGACY,
    },
];

/// Resolve [`GoogleModelCapabilities`] for `model` (stripping any leading `"models/"` prefix).
pub fn model_capabilities(model: &str) -> GoogleModelCapabilities {
    let normalized = model.trim();
    let bare = normalized.strip_prefix("models/").unwrap_or(normalized);
    find_model_rule(MODEL_RULES, bare)
        .copied()
        .unwrap_or(GEMINI_LEGACY)
}

/// Returns `true` when `model` supports nested `functionResponse.parts` for tool-result images.
pub fn model_supports_function_response_parts(model: &str) -> bool {
    model_capabilities(model).supports_function_response_parts
}
