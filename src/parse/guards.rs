//! Streaming thinking-loop detection and markup healing hooks for `oms-provider-google`
//! (RFC-0002 `CS-35`, `CS-37`).
//!
//! Optionally wires [`oms_provider_support::thinking_loop::ThinkingLoopDetector`] and
//! [`oms_provider_support::stream_heal::StreamMarkupHealer`] into Gemini SSE and JSON response
//! parsing so leaked reasoning tags (`<think>`, `<thinking>`, `<scratchpad>`,
//! ```` ```thinking ````), Harmony control tokens (`<|channel|>analysis<|message|>`, `<|end|>`,
//! `<|start|>assistant`), and `DeepSeek` `DSML` markup are healed incrementally across arbitrary
//! chunk boundaries while degenerate thinking loops are interrupted fail-closed. Both are off by
//! default, because an answer may be about these markers.

use std::{fmt, sync::Arc};

use oms_provider_support::{
    stream_heal::{
        DsmlHealMode, HarmonyLeakDetection, HarmonySurface, StreamHealChunk, StreamHealConfig,
        StreamMarkupHealer, detect_harmony_leak, strip_dsml_argument_leak,
    },
    thinking_loop::{
        ThinkingLoopConfig, ThinkingLoopDetection, ThinkingLoopDetector, ThinkingLoopKind,
    },
};
use serde_json::Value;

use crate::error::GoogleError;

/// Maximum JSON nesting depth traversed when sanitizing `DSML` argument leaks (`CS-37`).
const MAX_TOOL_ARG_SANITIZE_DEPTH: usize = 32;

/// Structured event emitted to [`GoogleStreamHooks::on_thinking_loop`] when
/// [`ThinkingLoopDetector`] recognizes a degenerate reasoning loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkingLoopEvent {
    /// Quantitative detection metrics (excerpt length, repeat count, total reasoning bytes).
    pub detection: ThinkingLoopDetection,
    /// Heuristic category that triggered (`ExactCycle`, `NearDuplicateParagraph`, or
    /// `ProgressLexiconStall`).
    pub kind: Option<ThinkingLoopKind>,
    /// UTF-8 byte offset where the earliest evidence of the loop begins.
    pub loop_start_byte: usize,
}

/// Structured event emitted to [`GoogleStreamHooks::on_stream_healed`] when
/// [`StreamMarkupHealer`] strips leaked internal markup or routes leaked reasoning out of visible
/// assistant text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamHealEvent {
    /// Number of leaked Harmony / `DSML` / template tokens or envelopes stripped in this step.
    pub stripped_tokens: usize,
    /// Number of reasoning bytes routed out of leaked thinking markup in this step.
    pub routed_thinking_bytes: usize,
    /// Whether a stray closing thinking tag appeared outside an open thinking block.
    pub saw_stray_thinking_close: bool,
}

/// Callback invoked when [`ThinkingLoopDetector`] triggers during a Gemini stream.
pub type ThinkingLoopHook = Arc<dyn Fn(&ThinkingLoopEvent) + Send + Sync>;

/// Callback invoked when [`StreamMarkupHealer`] strips markup or heals leaked thinking blocks.
pub type StreamHealHook = Arc<dyn Fn(&StreamHealEvent) + Send + Sync>;

/// Callback invoked when [`detect_harmony_leak`] identifies raw Harmony protocol leakage.
pub type HarmonyLeakHook = Arc<dyn Fn(&HarmonyLeakDetection) + Send + Sync>;

/// Stream guard configuration controlling [`StreamMarkupHealer`] and [`ThinkingLoopDetector`]
/// inside Gemini response parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GoogleStreamGuardsConfig {
    /// Optional [`StreamHealConfig`] for healing leaked thinking, Harmony, and `DSML` markup.
    /// `None` by default, which leaves visible text and tool arguments unchanged.
    pub stream_heal: Option<StreamHealConfig>,
    /// Optional [`ThinkingLoopConfig`] for detecting degenerate reasoning loops.
    /// `None` by default.
    pub thinking_loop: Option<ThinkingLoopConfig>,
    /// When `true` (default), a detected thinking loop aborts the stream immediately with
    /// [`GoogleError::ThinkingLoopDetected`]. When `false`, hooks are notified without aborting.
    pub abort_on_thinking_loop: bool,
    /// When `true` (default), scans incoming visible text and reasoning deltas with
    /// [`detect_harmony_leak`] and notifies [`GoogleStreamHooks::on_harmony_leak`].
    ///
    /// Tool-call arguments arrive from Gemini as parsed JSON values and are sanitized for `DSML`
    /// argument leaks under [`Self::stream_heal`] rather than scanned with
    /// [`detect_harmony_leak`].
    pub detect_harmony_leaks: bool,
}

impl Default for GoogleStreamGuardsConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl GoogleStreamGuardsConfig {
    /// Default guards, which pass all model output through unchanged. Only the Harmony leak scan,
    /// which notifies a registered hook, is on.
    pub const fn new() -> Self {
        Self {
            stream_heal: None,
            thinking_loop: None,
            abort_on_thinking_loop: true,
            detect_harmony_leaks: true,
        }
    }

    /// Disable all stream guards (verbatim pass-through mode).
    pub const fn disabled() -> Self {
        Self {
            stream_heal: None,
            thinking_loop: None,
            abort_on_thinking_loop: false,
            detect_harmony_leaks: false,
        }
    }

    /// Configure or disable [`StreamMarkupHealer`].
    pub const fn with_stream_heal(mut self, config: Option<StreamHealConfig>) -> Self {
        self.stream_heal = config;
        self
    }

    /// Configure or disable [`ThinkingLoopDetector`].
    pub const fn with_thinking_loop(mut self, config: Option<ThinkingLoopConfig>) -> Self {
        self.thinking_loop = config;
        self
    }

    /// Control whether thinking-loop detections abort the stream (`true`) or only notify hooks
    /// (`false`).
    pub const fn with_abort_on_thinking_loop(mut self, abort: bool) -> Self {
        self.abort_on_thinking_loop = abort;
        self
    }

    /// Enable or disable Harmony leak diagnostic scanning.
    pub const fn with_detect_harmony_leaks(mut self, enabled: bool) -> Self {
        self.detect_harmony_leaks = enabled;
        self
    }
}

/// Optional diagnostic observer callbacks wired into Gemini stream parsing.
#[derive(Clone, Default)]
pub struct GoogleStreamHooks {
    pub on_thinking_loop: Option<ThinkingLoopHook>,
    pub on_stream_healed: Option<StreamHealHook>,
    pub on_harmony_leak: Option<HarmonyLeakHook>,
}

impl fmt::Debug for GoogleStreamHooks {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleStreamHooks")
            .field("has_on_thinking_loop", &self.on_thinking_loop.is_some())
            .field("has_on_stream_healed", &self.on_stream_healed.is_some())
            .field("has_on_harmony_leak", &self.on_harmony_leak.is_some())
            .finish()
    }
}

impl GoogleStreamHooks {
    /// Create an empty hook set with no callbacks registered.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a callback invoked when [`ThinkingLoopDetector`] trips.
    pub fn with_on_thinking_loop(mut self, hook: ThinkingLoopHook) -> Self {
        self.on_thinking_loop = Some(hook);
        self
    }

    /// Register a callback invoked when [`StreamMarkupHealer`] heals leaked markup or thinking.
    pub fn with_on_stream_healed(mut self, hook: StreamHealHook) -> Self {
        self.on_stream_healed = Some(hook);
        self
    }

    /// Register a callback invoked when [`detect_harmony_leak`] detects raw Harmony leakage.
    pub fn with_on_harmony_leak(mut self, hook: HarmonyLeakHook) -> Self {
        self.on_harmony_leak = Some(hook);
        self
    }
}

/// Order in which a healed chunk's thinking and visible text segments should be applied.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum HealedEmitOrder {
    #[default]
    ThinkingThenText,
    TextThenThinking,
}

/// Processed output of feeding a raw Gemini text delta through [`StreamGuardState`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(super) struct GuardedTextOutput {
    pub(super) chunk: StreamHealChunk,
    pub(super) order: HealedEmitOrder,
    pub(super) exited_thinking: bool,
}

/// Maximum bytes retained in the rolling Harmony overlap buffer across chunks (`CS-37`).
const HARMONY_TAIL_OVERLAP_BYTES: usize = 64;

/// Maximum single scan window size for rolling Harmony detection (`CS-37`).
const HARMONY_SCAN_MAX_BYTES: usize = 512;

/// Bounded rolling scanner for [`detect_harmony_leak`] across arbitrarily split stream chunks
/// while suppressing false positives inside Markdown fenced code blocks (`CS-35`, `CS-37`).
#[derive(Debug, Default)]
struct RollingHarmonyScanner {
    tail: String,
    active_fence: Option<(u8, usize)>,
    line_prefix: String,
    line_prefix_full: bool,
    line_overflow_non_ws: bool,
    line_overflow_backtick: bool,
}

impl RollingHarmonyScanner {
    const fn new() -> Self {
        Self {
            tail: String::new(),
            active_fence: None,
            line_prefix: String::new(),
            line_prefix_full: false,
            line_overflow_non_ws: false,
            line_overflow_backtick: false,
        }
    }

    fn reset(&mut self) {
        self.tail.clear();
        self.active_fence = None;
        self.line_prefix.clear();
        self.line_prefix_full = false;
        self.line_overflow_non_ws = false;
        self.line_overflow_backtick = false;
    }

    fn scan(&mut self, delta: &str, surface: HarmonySurface, hook: &HarmonyLeakHook) {
        if delta.is_empty() {
            return;
        }
        // Process line-by-line so Markdown fenced code blocks spanning chunks toggle accurately.
        for segment in delta.split_inclusive('\n') {
            let was_in_fence = self.active_fence.is_some();
            self.update_fence_state(segment);
            if was_in_fence || self.active_fence.is_some() {
                self.tail.clear();
                continue;
            }
            let prev_len = self.tail.len();
            let mut offset = 0;
            while offset < segment.len() {
                let Some(remaining) = segment.get(offset..) else {
                    break;
                };
                let step_cap = HARMONY_SCAN_MAX_BYTES
                    .saturating_sub(self.tail.len())
                    .max(64);
                let take = if remaining.len() <= step_cap {
                    remaining.len()
                } else {
                    let cut = floor_char_boundary(remaining, step_cap);
                    if cut > 0 {
                        cut
                    } else {
                        remaining.chars().next().map_or(0, char::len_utf8)
                    }
                };
                let Some(piece) = remaining.get(..take) else {
                    break;
                };
                let boundary = if offset == 0 {
                    prev_len
                } else {
                    self.tail.len()
                };
                self.tail.push_str(piece);
                if let Some(mut leak) = detect_harmony_leak(&self.tail, surface, None) {
                    leak.signals.retain(|sig| sig.end > boundary);
                    if !leak.signals.is_empty() {
                        hook(&leak);
                    }
                }
                trim_to_tail(&mut self.tail, HARMONY_TAIL_OVERLAP_BYTES);
                offset = offset.saturating_add(take);
            }
        }
    }

    fn update_fence_state(&mut self, segment: &str) {
        let without_lf = segment.strip_suffix('\n').unwrap_or(segment);
        let line_part = if segment.ends_with('\n') {
            without_lf.strip_suffix('\r').unwrap_or(without_lf)
        } else {
            without_lf
        };
        let overflow = if self.line_prefix_full {
            line_part
        } else {
            let room = 64usize.saturating_sub(self.line_prefix.len());
            let take = floor_char_boundary(line_part, room);
            if let Some(prefix_part) = line_part.get(..take) {
                self.line_prefix.push_str(prefix_part);
            }
            if take < line_part.len() || self.line_prefix.len() >= 64 {
                self.line_prefix_full = true;
            }
            line_part.get(take..).unwrap_or_default()
        };
        if !overflow.is_empty() {
            if overflow.bytes().any(|byte| !matches!(byte, b' ' | b'\t')) {
                self.line_overflow_non_ws = true;
            }
            if overflow.as_bytes().contains(&b'`') {
                self.line_overflow_backtick = true;
            }
        }
        if segment.ends_with('\n') {
            self.evaluate_fence_line();
            self.line_prefix.clear();
            self.line_prefix_full = false;
            self.line_overflow_non_ws = false;
            self.line_overflow_backtick = false;
        }
    }

    fn evaluate_fence_line(&mut self) {
        // CommonMark §4.5: fenced code blocks permit at most 3 leading ASCII spaces (never tabs
        // or 4+ spaces, which start an indented code block), matching `StreamMarkupHealer`.
        let line = self
            .line_prefix
            .strip_suffix('\r')
            .unwrap_or(&self.line_prefix);
        let bytes = line.as_bytes();
        let spaces = bytes
            .iter()
            .take(4)
            .take_while(|&&byte| byte == b' ')
            .count();
        if spaces > 3 {
            return;
        }
        let Some(&first) = bytes.get(spaces) else {
            return;
        };
        if !matches!(first, b'`' | b'~') {
            return;
        }
        let after_spaces = bytes.get(spaces..).unwrap_or_default();
        let count = after_spaces
            .iter()
            .take_while(|&&byte| byte == first)
            .count();
        if count < 3 {
            return;
        }
        let rest = line.get(spaces.saturating_add(count)..).unwrap_or_default();
        match self.active_fence {
            None => {
                // Opening backtick fence must not contain backticks in its info string.
                if first == b'~' || (!rest.contains('`') && !self.line_overflow_backtick) {
                    self.active_fence = Some((first, count));
                }
            }
            Some((open_char, open_count)) => {
                let trailing_ws_only = !self.line_overflow_non_ws
                    && rest.bytes().all(|byte| matches!(byte, b' ' | b'\t'));
                if first == open_char && count >= open_count && trailing_ws_only {
                    self.active_fence = None;
                }
            }
        }
    }
}

fn floor_char_boundary(text: &str, max_bytes: usize) -> usize {
    let mut cut = max_bytes.min(text.len());
    while cut > 0 && !text.is_char_boundary(cut) {
        cut = cut.saturating_sub(1);
    }
    cut
}

fn trim_to_tail(buf: &mut String, max_tail_bytes: usize) {
    if buf.len() <= max_tail_bytes {
        return;
    }
    let mut start = buf.len().saturating_sub(max_tail_bytes);
    while start < buf.len() && !buf.is_char_boundary(start) {
        start = start.saturating_add(1);
    }
    let kept = buf.get(start..).unwrap_or_default().to_owned();
    *buf = kept;
}

/// Stateful per-stream guard engine owned by [`super::StreamAccumulator`].
#[derive(Debug)]
pub(super) struct StreamGuardState {
    config: GoogleStreamGuardsConfig,
    hooks: GoogleStreamHooks,
    healer: Option<StreamMarkupHealer>,
    loop_detector: Option<ThinkingLoopDetector>,
    text_harmony_scanner: RollingHarmonyScanner,
    thinking_harmony_scanner: RollingHarmonyScanner,
}

impl Default for StreamGuardState {
    fn default() -> Self {
        Self::new(
            GoogleStreamGuardsConfig::default(),
            GoogleStreamHooks::default(),
        )
    }
}

impl StreamGuardState {
    pub(super) fn new(config: GoogleStreamGuardsConfig, hooks: GoogleStreamHooks) -> Self {
        let healer = config.stream_heal.map(StreamMarkupHealer::with_config);
        let loop_detector = config.thinking_loop.map(ThinkingLoopDetector::new);
        Self {
            config,
            hooks,
            healer,
            loop_detector,
            text_harmony_scanner: RollingHarmonyScanner::new(),
            thinking_harmony_scanner: RollingHarmonyScanner::new(),
        }
    }

    /// Feed a streamed reasoning delta into [`ThinkingLoopDetector`] and optional Harmony leak
    /// scanning.
    pub(super) fn observe_reasoning(&mut self, delta: &str) -> Result<(), GoogleError> {
        if delta.is_empty() {
            return Ok(());
        }
        if self.config.detect_harmony_leaks {
            if let Some(ref hook) = self.hooks.on_harmony_leak {
                self.thinking_harmony_scanner
                    .scan(delta, HarmonySurface::AssistantThinking, hook);
            }
        }
        let hit = if let Some(ref mut detector) = self.loop_detector {
            detector.push(delta).map(|detection| {
                (
                    detection,
                    detector.detection_kind(),
                    detector.loop_start_byte(),
                )
            })
        } else {
            None
        };
        if let Some((detection, kind, loop_start_byte)) = hit {
            return self.handle_loop_detection(detection, kind, loop_start_byte);
        }
        Ok(())
    }

    /// Feed a streamed visible text delta through [`StreamMarkupHealer`], Harmony leak detection,
    /// and (for any routed thinking delta) [`ThinkingLoopDetector`].
    pub(super) fn push_text(&mut self, piece: &str) -> Result<GuardedTextOutput, GoogleError> {
        if self.config.detect_harmony_leaks && !piece.is_empty() {
            if let Some(ref hook) = self.hooks.on_harmony_leak {
                self.text_harmony_scanner
                    .scan(piece, HarmonySurface::AssistantText, hook);
            }
        }

        let Some(ref mut healer) = self.healer else {
            return Ok(GuardedTextOutput {
                chunk: StreamHealChunk {
                    thinking_delta: String::new(),
                    text_delta: piece.to_owned(),
                    stripped_tokens: 0,
                    saw_stray_thinking_close: false,
                },
                order: HealedEmitOrder::TextThenThinking,
                exited_thinking: false,
            });
        };

        let was_in_thinking = healer.in_thinking();
        let chunk = healer.push(piece);
        let now_in_thinking = healer.in_thinking();
        let order = if !was_in_thinking && now_in_thinking {
            HealedEmitOrder::TextThenThinking
        } else {
            HealedEmitOrder::ThinkingThenText
        };
        let exited_thinking = was_in_thinking && !now_in_thinking;

        self.notify_healed(&chunk);
        if !was_in_thinking && (now_in_thinking || !chunk.thinking_delta.is_empty()) {
            self.thinking_harmony_scanner.reset();
        }
        if !chunk.thinking_delta.is_empty() {
            self.observe_reasoning(&chunk.thinking_delta)?;
        }

        Ok(GuardedTextOutput {
            chunk,
            order,
            exited_thinking,
        })
    }

    /// Whether the active [`StreamMarkupHealer`] holds back lookahead bytes or remains in a
    /// pending non-prose state (leaked thinking block, Harmony prefix/header/tool body, or `DSML`
    /// envelope) where an unattached `thoughtSignature` must be deferred until visible text is
    /// emitted or [`Self::flush_text`] runs.
    pub(super) fn has_pending_healer_state(&self) -> bool {
        self.healer.as_ref().is_some_and(healer_has_pending_state)
    }

    /// Whether the active [`StreamMarkupHealer`] holds buffered lookahead bytes outside suppressed
    /// non-prose states that would flush as visible `text_delta`.
    pub(super) fn has_visible_holdback(&self) -> bool {
        self.healer
            .as_ref()
            .is_some_and(healer_has_visible_holdback)
    }

    /// Reset the rolling Harmony scanner for reasoning deltas at non-coalescing thought part
    /// boundaries so unclosed fences or partial token prefixes do not cross distinct parts.
    pub(super) fn reset_thinking_harmony_scanner(&mut self) {
        self.thinking_harmony_scanner.reset();
    }

    /// Flush held-back bytes, close any open [`StreamMarkupHealer`] states, and reset the healer
    /// back to initial prose state (`VisibleProse`, column-0 line indent, unescaped) at a part
    /// boundary or stream EOF. Unconditionally resets the rolling visible text Harmony scanner so
    /// unclosed fences, inline code spans, line-indent/escape state, or partial token tails cannot
    /// cross part boundaries.
    pub(super) fn flush_text(&mut self) -> Result<StreamHealChunk, GoogleError> {
        self.text_harmony_scanner.reset();
        let Some(ref mut healer) = self.healer else {
            return Ok(StreamHealChunk::default());
        };
        let tail = healer.flush();
        healer.reset();
        self.notify_healed(&tail);
        if !tail.thinking_delta.is_empty() {
            self.observe_reasoning(&tail.thinking_delta)?;
        }
        Ok(tail)
    }

    /// Run final EOF scan on [`ThinkingLoopDetector`] after all text and reasoning parts finished.
    pub(super) fn finish_loop_detector(&mut self) -> Result<(), GoogleError> {
        let hit = if let Some(ref mut detector) = self.loop_detector {
            detector.flush().map(|detection| {
                (
                    detection,
                    detector.detection_kind(),
                    detector.loop_start_byte(),
                )
            })
        } else {
            None
        };
        if let Some((detection, kind, loop_start_byte)) = hit {
            return self.handle_loop_detection(detection, kind, loop_start_byte);
        }
        Ok(())
    }

    /// Sanitize `DeepSeek` `DSML` trailing argument leaks inside `functionCall.args` when `DSML`
    /// healing is enabled.
    pub(super) fn sanitize_tool_arguments(&self, args: &mut Value) {
        let strip_dsml = self
            .config
            .stream_heal
            .is_some_and(|cfg| cfg.dsml_mode != DsmlHealMode::Disabled);
        let mut stripped_count: usize = 0;

        if strip_dsml {
            sanitize_json_strings_recursive(args, 0, &mut stripped_count);
        }

        if stripped_count > 0 {
            if let Some(ref hook) = self.hooks.on_stream_healed {
                hook(&StreamHealEvent {
                    stripped_tokens: stripped_count,
                    routed_thinking_bytes: 0,
                    saw_stray_thinking_close: false,
                });
            }
        }
    }

    fn notify_healed(&self, chunk: &StreamHealChunk) {
        if chunk.stripped_tokens == 0
            && chunk.thinking_delta.is_empty()
            && !chunk.saw_stray_thinking_close
        {
            return;
        }
        if let Some(ref hook) = self.hooks.on_stream_healed {
            hook(&StreamHealEvent {
                stripped_tokens: chunk.stripped_tokens,
                routed_thinking_bytes: chunk.thinking_delta.len(),
                saw_stray_thinking_close: chunk.saw_stray_thinking_close,
            });
        }
    }

    fn handle_loop_detection(
        &self,
        detection: ThinkingLoopDetection,
        kind: Option<ThinkingLoopKind>,
        loop_start_byte: usize,
    ) -> Result<(), GoogleError> {
        let event = ThinkingLoopEvent {
            detection,
            kind,
            loop_start_byte,
        };
        if let Some(ref hook) = self.hooks.on_thinking_loop {
            hook(&event);
        }
        if self.config.abort_on_thinking_loop {
            return Err(GoogleError::ThinkingLoopDetected {
                detection,
                kind,
                loop_start_byte,
            });
        }
        Ok(())
    }
}

fn healer_has_pending_state(healer: &StreamMarkupHealer) -> bool {
    if healer.buffered_len() > 0 || healer.in_thinking() {
        return true;
    }
    // `StreamMarkupHealer` can also hold pending non-prose prefix or suppression states with an
    // empty lookahead buffer (such as Harmony header/tool-body states or `DSML` envelopes).
    // Probing a clone with a single ordinary prose byte distinguishes all visible states (which
    // pass `"x"` through verbatim with zero stripped tokens and zero holdback) from pending
    // non-prose states.
    let mut probe = healer.clone();
    let probed = probe.push("x");
    probed.text_delta != "x"
        || probed.stripped_tokens > 0
        || !probed.thinking_delta.is_empty()
        || probe.buffered_len() > 0
}

fn healer_has_visible_holdback(healer: &StreamMarkupHealer) -> bool {
    if healer.in_thinking() {
        return false;
    }
    if healer.buffered_len() == 0 && !healer_has_pending_state(healer) {
        return false;
    }
    let mut probe = healer.clone();
    !probe.flush().text_delta.is_empty()
}

fn sanitize_json_strings_recursive(value: &mut Value, depth: usize, stripped_count: &mut usize) {
    if depth >= MAX_TOOL_ARG_SANITIZE_DEPTH {
        return;
    }
    match value {
        Value::String(text) => {
            if let Some(cleaned) = strip_dsml_argument_leak(text) {
                *text = cleaned.to_owned();
                *stripped_count = stripped_count.saturating_add(1);
            }
        }
        Value::Array(items) => {
            for item in items {
                sanitize_json_strings_recursive(item, depth.saturating_add(1), stripped_count);
            }
        }
        Value::Object(map) => {
            for entry in map.values_mut() {
                sanitize_json_strings_recursive(entry, depth.saturating_add(1), stripped_count);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}
