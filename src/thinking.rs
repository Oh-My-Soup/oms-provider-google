//! Model-aware Google Gemini thinking configuration resolution (`thinkingBudget`, `off: 0`,
//! `thinkingLevel`, and effort clamping) from [`EffortPolicy`] and [`ThinkingEffort`] (`P1-04`).
//!
//! # Model-Family Rules
//! - **Gemini 2.5 Flash** (`gemini-2.5-flash*`, excluding Flash-Lite): budget mode
//!   (`128..=24_576`), supports clean disabling via `thinkingBudget: 0` with
//!   `includeThoughts: false`, defaults to `High`.
//! - **Gemini 2.5 Flash-Lite** (`gemini-2.5-flash-lite*`): budget mode (`512..=24_576`),
//!   thinking disabled by default (`default_effort: Off`, `thinkingBudget: 0`, aligning with both
//!   Google's Gemini API and `oms-model-catalog`); positive budgets `< 512` clamp up to `512` so
//!   upstream never rejects `1..=511` with `HTTP 400 INVALID_ARGUMENT`.
//! - **Gemini 2.5 Pro** (`gemini-2.5-pro*`): budget mode (`128..=32_768`), mandatory reasoning
//!   (requesting `Off` clamps up to `min_budget = 128` with `includeThoughts: false` so upstream
//!   never rejects `thinkingBudget: 0`).
//! - **Gemini 3.x / 4.x**: level mode (`thinkingLevel` exclusively; `thinkingBudget` is never
//!   emitted). Gemini 3.x Pro supports `Low` / `High`; Gemini 3.0–3.6 Flash/Lite supports
//!   `Minimal` / `Low` / `Medium` / `High`; Gemini 3.7+ Flash and Gemini 4 Argon/Carbon support
//!   `Low` / `Medium` / `High`; Gemini 4 Hydrogen/Neon add `xhigh`.
//! - **Non-reasoning models** (`gemini-2.0-flash`, `gemini-1.5-*`, `gemini-decision-1`, image
//!   and embedding models): returns `thinking_config: None`.

use oms_contracts::{EffortPolicy, ThinkingEffort};
use serde::{Deserialize, Serialize};

use crate::config::{GoogleThinkingConfig, GoogleThinkingLevel};

/// Documented minimum positive `thinkingBudget` for Gemini 2.5 Flash and Pro reasoning models.
pub const GEMINI_25_MIN_THINKING_BUDGET: u32 = 128;

/// Documented minimum positive `thinkingBudget` for Gemini 2.5 Flash-Lite models (`0` disables
/// thinking by default; positive budgets must be `512..=24_576`).
pub const GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET: u32 = 512;

/// Default `Low` effort `thinkingBudget` for Gemini 2.5 reasoning models.
pub const GEMINI_25_LOW_THINKING_BUDGET: u32 = 2_048;

/// Default `Medium` effort `thinkingBudget` for Gemini 2.5 reasoning models.
pub const GEMINI_25_MEDIUM_THINKING_BUDGET: u32 = 8_192;

/// Documented maximum `thinkingBudget` for Gemini 2.5 Flash and Flash-Lite models.
pub const GEMINI_25_FLASH_MAX_THINKING_BUDGET: u32 = 24_576;

/// Documented maximum `thinkingBudget` for Gemini 2.5 Pro models.
pub const GEMINI_25_PRO_MAX_THINKING_BUDGET: u32 = 32_768;

const EFFORTS_NONE: &[ThinkingEffort] = &[ThinkingEffort::Off];
const EFFORTS_GEMINI_25_FLASH: &[ThinkingEffort] = &[
    ThinkingEffort::Off,
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];
const EFFORTS_GEMINI_25_PRO: &[ThinkingEffort] = &[
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];
const EFFORTS_GEMINI_3_PRO: &[ThinkingEffort] = &[ThinkingEffort::Low, ThinkingEffort::High];
const EFFORTS_GEMINI_3_FLASH: &[ThinkingEffort] = &[
    ThinkingEffort::Minimal,
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];
const EFFORTS_LOW_MED_HIGH: &[ThinkingEffort] = &[
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
];
const EFFORTS_GEMINI_4_EXTENDED: &[ThinkingEffort] = &[
    ThinkingEffort::Low,
    ThinkingEffort::Medium,
    ThinkingEffort::High,
    ThinkingEffort::Xhigh,
];

/// Wire thinking control surface supported by a Gemini model family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoogleThinkingMode {
    /// Gemini 2.5 reasoning family: integer `thinkingBudget` tokens (`0` disables when supported).
    Budget,
    /// Gemini 3.x / 4.x reasoning family: discrete `thinkingLevel` wire token.
    Level,
    /// Model does not expose Gemini thinking controls (`thinkingConfig` omitted).
    Unsupported,
}

/// Model-aware thinking capability specification derived from a Gemini model identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoogleThinkingSpec {
    /// Wire control surface (`Budget`, `Level`, or `Unsupported`).
    pub mode: GoogleThinkingMode,
    /// Whether thinking can be disabled cleanly (`thinkingBudget: 0` on Gemini 2.5 Flash/Lite).
    pub supports_off: bool,
    /// Minimum positive token budget for [`GoogleThinkingMode::Budget`] models (`0` otherwise).
    pub min_budget: u32,
    /// Maximum positive token budget for [`GoogleThinkingMode::Budget`] models (`0` otherwise).
    pub max_budget: u32,
    /// Default effort chosen for [`EffortPolicy::Auto`] (or [`EffortPolicy::Inherit`] without parent).
    pub default_effort: ThinkingEffort,
    /// Ordered effort ladder supported natively by this model without clamping.
    pub supported_efforts: &'static [ThinkingEffort],
}

/// Result of resolving an [`EffortPolicy`] for a specific Gemini model identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedGoogleThinking {
    /// Thinking wire mode for the target model.
    pub mode: GoogleThinkingMode,
    /// Original [`EffortPolicy`] requested by the caller or configuration.
    pub requested_policy: EffortPolicy,
    /// Effective [`ThinkingEffort`] after model-aware clamping.
    pub effective_effort: ThinkingEffort,
    /// `true` when the desired effort had to be clamped to fit the model's supported bounds.
    pub was_clamped: bool,
    /// Concrete `generationConfig.thinkingConfig` payload to serialize, or `None` for
    /// non-reasoning models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_config: Option<GoogleThinkingConfig>,
}

/// Derive the model-aware [`GoogleThinkingSpec`] for `model`.
///
/// Accepts either bare model IDs (`"gemini-2.5-flash"`) or `"models/"`-prefixed resource names
/// (`"models/gemini-2.5-pro-001"`).
pub fn google_thinking_spec(model: &str) -> GoogleThinkingSpec {
    let normalized = normalize_model_name(model);

    if is_non_reasoning_model(&normalized) {
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Unsupported,
            supports_off: true,
            min_budget: 0,
            max_budget: 0,
            default_effort: ThinkingEffort::Off,
            supported_efforts: EFFORTS_NONE,
        };
    }

    if let Some(rest) = normalized.strip_prefix("gemini-4") {
        let extended = rest.contains("hydrogen") || rest.contains("neon");
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Level,
            supports_off: false,
            min_budget: 0,
            max_budget: 0,
            default_effort: ThinkingEffort::High,
            supported_efforts: if extended {
                EFFORTS_GEMINI_4_EXTENDED
            } else {
                EFFORTS_LOW_MED_HIGH
            },
        };
    }

    if let Some(rest) = normalized.strip_prefix("gemini-3") {
        return gemini_3_spec(rest);
    }

    if let Some(rest) = normalized.strip_prefix("gemini-2.5") {
        if rest.contains("pro") {
            return GoogleThinkingSpec {
                mode: GoogleThinkingMode::Budget,
                supports_off: false,
                min_budget: GEMINI_25_MIN_THINKING_BUDGET,
                max_budget: GEMINI_25_PRO_MAX_THINKING_BUDGET,
                default_effort: ThinkingEffort::High,
                supported_efforts: EFFORTS_GEMINI_25_PRO,
            };
        }
        if rest.contains("flash-lite") || rest.contains("-lite") {
            return GoogleThinkingSpec {
                mode: GoogleThinkingMode::Budget,
                supports_off: true,
                min_budget: GEMINI_25_FLASH_LITE_MIN_THINKING_BUDGET,
                max_budget: GEMINI_25_FLASH_MAX_THINKING_BUDGET,
                default_effort: ThinkingEffort::Off,
                supported_efforts: EFFORTS_GEMINI_25_FLASH,
            };
        }
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Budget,
            supports_off: true,
            min_budget: GEMINI_25_MIN_THINKING_BUDGET,
            max_budget: GEMINI_25_FLASH_MAX_THINKING_BUDGET,
            default_effort: ThinkingEffort::High,
            supported_efforts: EFFORTS_GEMINI_25_FLASH,
        };
    }

    if normalized.starts_with("gemini-2.0-flash-thinking") {
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Budget,
            supports_off: true,
            min_budget: GEMINI_25_MIN_THINKING_BUDGET,
            max_budget: GEMINI_25_FLASH_MAX_THINKING_BUDGET,
            default_effort: ThinkingEffort::High,
            supported_efforts: EFFORTS_GEMINI_25_FLASH,
        };
    }

    if normalized.starts_with("gemini-2.") || normalized.starts_with("gemini-1.") {
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Unsupported,
            supports_off: true,
            min_budget: 0,
            max_budget: 0,
            default_effort: ThinkingEffort::Off,
            supported_efforts: EFFORTS_NONE,
        };
    }

    // Fallback for future/custom Gemini aliases (e.g., `gemini-latest` or robotics previews):
    // conservative budget mode matching Google's catalog unknown-model rule.
    if normalized.starts_with("gemini-") {
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Budget,
            supports_off: true,
            min_budget: GEMINI_25_MIN_THINKING_BUDGET,
            max_budget: GEMINI_25_FLASH_MAX_THINKING_BUDGET,
            default_effort: ThinkingEffort::High,
            supported_efforts: EFFORTS_GEMINI_25_FLASH,
        };
    }

    GoogleThinkingSpec {
        mode: GoogleThinkingMode::Unsupported,
        supports_off: true,
        min_budget: 0,
        max_budget: 0,
        default_effort: ThinkingEffort::Off,
        supported_efforts: EFFORTS_NONE,
    }
}

/// Resolve an [`EffortPolicy`] into a model-aware [`ResolvedGoogleThinking`] payload.
///
/// - [`EffortPolicy::Auto`] selects the model's `default_effort`.
/// - [`EffortPolicy::Inherit`] uses `parent_effort` when provided, otherwise the model default.
/// - [`EffortPolicy::Persistent`] targets the requested [`ThinkingEffort`] and clamps it to the
///   model's supported ladder and budget bounds.
/// - For Gemini 2.5 Flash/Lite models, [`ThinkingEffort::Off`] maps cleanly to
///   `thinkingBudget: 0` and `includeThoughts: false`.
/// - For mandatory-reasoning models (Gemini 2.5 Pro, Gemini 3.x/4.x), requesting
///   [`ThinkingEffort::Off`] clamps to the model's minimum supported effort with
///   `includeThoughts: false` so upstream never rejects the request.
pub fn resolve_google_thinking(
    model: &str,
    policy: EffortPolicy,
    parent_effort: Option<ThinkingEffort>,
    hide_thinking_summary: bool,
) -> ResolvedGoogleThinking {
    let spec = google_thinking_spec(model);
    let desired = match policy {
        EffortPolicy::Auto => spec.default_effort,
        EffortPolicy::Persistent(effort) => effort,
        EffortPolicy::Inherit => parent_effort.unwrap_or(spec.default_effort),
    };

    if spec.mode == GoogleThinkingMode::Unsupported {
        return ResolvedGoogleThinking {
            mode: GoogleThinkingMode::Unsupported,
            requested_policy: policy,
            effective_effort: ThinkingEffort::Off,
            was_clamped: desired != ThinkingEffort::Off,
            thinking_config: None,
        };
    }

    let effective_effort = clamp_effort_to_ladder(spec.supported_efforts, desired);
    let was_clamped = effective_effort != desired;
    let include_thoughts = !hide_thinking_summary
        && desired != ThinkingEffort::Off
        && effective_effort != ThinkingEffort::Off;

    let thinking_config = match spec.mode {
        GoogleThinkingMode::Budget => {
            let budget = budget_for_clamped_effort(&spec, effective_effort);
            Some(GoogleThinkingConfig {
                include_thoughts: budget > 0 && include_thoughts,
                thinking_budget: Some(budget),
                thinking_level: None,
            })
        }
        GoogleThinkingMode::Level => {
            let level = effort_to_wire_level(effective_effort);
            Some(GoogleThinkingConfig {
                include_thoughts,
                thinking_budget: None,
                thinking_level: Some(level),
            })
        }
        GoogleThinkingMode::Unsupported => None,
    };

    ResolvedGoogleThinking {
        mode: spec.mode,
        requested_policy: policy,
        effective_effort,
        was_clamped,
        thinking_config,
    }
}

/// Convenience wrapper resolving a concrete [`ThinkingEffort`] for `model` with thought summaries
/// enabled whenever thinking is active.
pub fn resolve_google_thinking_effort(
    model: &str,
    effort: ThinkingEffort,
) -> ResolvedGoogleThinking {
    resolve_google_thinking(model, EffortPolicy::Persistent(effort), None, false)
}

/// Clamp an explicit caller-supplied `thinkingBudget` token count to `model`'s legal Gemini
/// `thinkingBudget` range.
///
/// Returns `None` for non-budget models (Gemini 3.x/4.x level models and non-reasoning models).
/// For budget models:
/// - `budget == 0` returns `Some(0)` when the model permits disabling thinking (e.g. Gemini 2.5
///   Flash / Flash-Lite), or clamps up to `min_budget` (`128`) on mandatory-reasoning models
///   (Gemini 2.5 Pro).
/// - `budget > 0` clamps strictly to `min_budget..=max_budget` (`128..=24_576` on Gemini 2.5
///   Flash, `512..=24_576` on Gemini 2.5 Flash-Lite, `128..=32_768` on Gemini 2.5 Pro).
pub fn clamp_gemini_thinking_budget(model: &str, budget: u32) -> Option<u32> {
    let spec = google_thinking_spec(model);
    if spec.mode != GoogleThinkingMode::Budget {
        return None;
    }
    if budget == 0 {
        return Some(if spec.supports_off {
            0
        } else {
            spec.min_budget
        });
    }
    Some(budget.clamp(spec.min_budget, spec.max_budget))
}

/// Map a [`ThinkingEffort`] onto the clamped [`GoogleThinkingLevel`] for Gemini 3.x / 4.x models.
///
/// Returns `None` for Gemini 2.5 budget models and non-reasoning models.
pub fn map_effort_to_google_thinking_level(
    model: &str,
    effort: ThinkingEffort,
) -> Option<GoogleThinkingLevel> {
    let resolved = resolve_google_thinking_effort(model, effort);
    if resolved.mode != GoogleThinkingMode::Level {
        return None;
    }
    resolved.thinking_config.and_then(|cfg| cfg.thinking_level)
}

fn normalize_model_name(model: &str) -> String {
    let trimmed = model.trim().to_ascii_lowercase();
    trimmed
        .strip_prefix("models/")
        .unwrap_or(&trimmed)
        .to_owned()
}

fn is_non_reasoning_model(normalized: &str) -> bool {
    normalized.is_empty()
        || normalized.contains("embedding")
        || normalized.contains("imagen")
        || normalized.contains("nano-banana")
        || normalized.contains("-image")
        || normalized.contains("-tts")
        || normalized.contains("-audio")
        || normalized.starts_with("gemini-decision")
        || normalized.starts_with("veo-")
}

fn gemini_3_spec(rest_after_3: &str) -> GoogleThinkingSpec {
    if rest_after_3.contains("pro") {
        return GoogleThinkingSpec {
            mode: GoogleThinkingMode::Level,
            supports_off: false,
            min_budget: 0,
            max_budget: 0,
            default_effort: ThinkingEffort::High,
            supported_efforts: EFFORTS_GEMINI_3_PRO,
        };
    }

    let minor_version = parse_minor_version(rest_after_3);
    let drops_minimal = rest_after_3.contains("flash")
        && !rest_after_3.contains("lite")
        && minor_version.is_some_and(|minor| minor >= 7);

    GoogleThinkingSpec {
        mode: GoogleThinkingMode::Level,
        supports_off: false,
        min_budget: 0,
        max_budget: 0,
        default_effort: ThinkingEffort::High,
        supported_efforts: if drops_minimal {
            EFFORTS_LOW_MED_HIGH
        } else {
            EFFORTS_GEMINI_3_FLASH
        },
    }
}

fn parse_minor_version(rest_after_major: &str) -> Option<u32> {
    let after_dot = rest_after_major.strip_prefix('.')?;
    let digits_len = after_dot.bytes().take_while(u8::is_ascii_digit).count();
    if digits_len == 0 {
        return None;
    }
    after_dot.get(..digits_len)?.parse::<u32>().ok()
}

fn clamp_effort_to_ladder(ladder: &[ThinkingEffort], desired: ThinkingEffort) -> ThinkingEffort {
    if ladder.contains(&desired) {
        return desired;
    }
    if let Some(lower) = ladder
        .iter()
        .copied()
        .rev()
        .find(|&candidate| candidate <= desired)
    {
        return lower;
    }
    ladder.first().copied().unwrap_or(ThinkingEffort::Off)
}

fn budget_for_clamped_effort(spec: &GoogleThinkingSpec, effort: ThinkingEffort) -> u32 {
    let raw = match effort {
        ThinkingEffort::Off => {
            return if spec.supports_off {
                0
            } else {
                spec.min_budget
            };
        }
        ThinkingEffort::Minimal => spec.min_budget,
        ThinkingEffort::Low => GEMINI_25_LOW_THINKING_BUDGET,
        ThinkingEffort::Medium => GEMINI_25_MEDIUM_THINKING_BUDGET,
        ThinkingEffort::High | ThinkingEffort::Xhigh | ThinkingEffort::Max => spec.max_budget,
    };
    raw.clamp(spec.min_budget, spec.max_budget)
}

const fn effort_to_wire_level(effort: ThinkingEffort) -> GoogleThinkingLevel {
    match effort {
        ThinkingEffort::Off | ThinkingEffort::Minimal => GoogleThinkingLevel::Minimal,
        ThinkingEffort::Low => GoogleThinkingLevel::Low,
        ThinkingEffort::Medium => GoogleThinkingLevel::Medium,
        ThinkingEffort::High => GoogleThinkingLevel::High,
        ThinkingEffort::Xhigh | ThinkingEffort::Max => GoogleThinkingLevel::Xhigh,
    }
}
