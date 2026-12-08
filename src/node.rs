use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Unix-ms now (for the inference-progress watchdog).
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Empty-completion self-heal state (the one zombie mode the /health + wedge watchdogs miss:
/// a llama-server that stays up and answers /health but returns a FAST 0-token reply, so it
/// keeps advertising and serving empties). The two chat job-outcome sites advance `consecutive`
/// on an empty reply to a request that SHOULD have produced output; any real (or legitimately
/// empty/exempt) reply clears it. The heartbeat loop reads `consecutive`, and past a threshold
/// CANARY-CONFIRMS with its own probe before restarting — so crafted empties from one client
/// can't be weaponized into a node kill switch. `restarts`/`last_restart_ms` cap + cooldown the
/// self-heal independently of the crash/wedge restart budgets (which reset on /health OK and so
/// give this mode zero protection). All engine-agnostic: recorded at the node.rs layer, so it
/// covers the in-process (Mac) engine and the subprocess (Linux/Windows) engine alike.
struct EmptyHealth {
    consecutive: AtomicU32,
    restarts: AtomicU32,
    last_restart_ms: AtomicU64,
    /// Sticky "empty-suspect" flag. Set when a streak trips, held while we canary-probe and while a
    /// canary-confirmed-dead engine is parked, cleared only when a canary produces real output.
    /// Consulted by both the advertise decision AND `maybe_spawn_job` (refuse new work while set),
    /// so a suspect engine is truly taken out of rotation — not just left off the next heartbeat.
    quarantined: std::sync::atomic::AtomicBool,
    /// Unix-ms of the first entry into the current quarantine (0 when not quarantined). Bounds the
    /// park: if only INCONCLUSIVE probes come back for too long (an alive-but-canary-slow engine
    /// that /health can't restart), release quarantine so real traffic re-tests it instead of the
    /// node going dark forever.
    quarantined_since_ms: AtomicU64,
    /// On-disk mirror of `restarts`/`last_restart_ms`. The in-process (Mac) restart is a whole
    /// `std::process::abort()`, which would wipe an in-memory budget and let a broken model
    /// abort-loop forever; persisting makes the cap + cooldown bind across relaunches.
    state_path: PathBuf,
}

impl EmptyHealth {
    /// Load the persisted restart budget from disk (so it survives the in-process abort recovery).
    fn load(config_dir: &Path) -> Self {
        let state_path = config_dir.join("empty_restart_state.json");
        let (restarts, last_restart_ms) = std::fs::read_to_string(&state_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .map(|v| {
                (
                    v.get("restarts").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    v.get("last_restart_ms")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0),
                )
            })
            .unwrap_or((0, 0));
        Self {
            consecutive: AtomicU32::new(0),
            restarts: AtomicU32::new(restarts),
            last_restart_ms: AtomicU64::new(last_restart_ms),
            quarantined: std::sync::atomic::AtomicBool::new(false),
            quarantined_since_ms: AtomicU64::new(0),
            state_path,
        }
    }
    /// A chat completion produced output — or was a legitimate/exempt empty. Clears the streak.
    fn record_ok(&self) {
        self.consecutive.store(0, Ordering::Relaxed);
    }
    /// A chat completion returned empty content when it should have produced output. Advances the streak.
    fn record_empty(&self) {
        let n = self.consecutive.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::warn!("empty chat completion ({n} consecutive) — engine may be producing nothing");
    }
    #[cfg(test)]
    fn consecutive(&self) -> u32 {
        self.consecutive.load(Ordering::Relaxed)
    }
    /// Atomically consume a trip: reset the streak to 0 ONLY if it's still exactly the observed
    /// value, so an increment that lands between the read and the reset is preserved (a concurrent
    /// job's empty is not silently lost — it re-accumulates and re-trips next cycle).
    fn take_trip(&self, threshold: u32) -> bool {
        let v = self.consecutive.load(Ordering::Relaxed);
        if v < threshold {
            return false;
        }
        self.consecutive
            .compare_exchange(v, 0, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
    }
    fn is_quarantined(&self) -> bool {
        self.quarantined.load(Ordering::Relaxed)
    }
    /// Enter (or stay in) quarantine, stamping the entry time only on the first transition so the
    /// max-age escape measures from when parking actually began — not from each re-probe cycle.
    fn enter_quarantine(&self, now: u64) {
        let was = self.quarantined.swap(true, Ordering::Relaxed);
        if !was {
            self.quarantined_since_ms.store(now, Ordering::Relaxed);
        }
    }
    fn clear_quarantine(&self) {
        self.quarantined.store(false, Ordering::Relaxed);
        self.quarantined_since_ms.store(0, Ordering::Relaxed);
    }
    fn quarantined_since(&self) -> u64 {
        self.quarantined_since_ms.load(Ordering::Relaxed)
    }
    /// Empty-triggered restarts within `window_ms`. Older restarts don't count (a node that was
    /// flaky an hour ago isn't capped forever); when the window lapses the persisted count is
    /// decayed to 0 so the budget genuinely resets.
    fn effective_restarts(&self, now: u64, window_ms: u64) -> u32 {
        let last = self.last_restart_ms.load(Ordering::Relaxed);
        if last != 0 && now.saturating_sub(last) > window_ms {
            self.restarts.store(0, Ordering::Relaxed);
            self.persist();
            0
        } else {
            self.restarts.load(Ordering::Relaxed)
        }
    }
    fn last_restart_ms(&self) -> u64 {
        self.last_restart_ms.load(Ordering::Relaxed)
    }
    /// Record an empty-triggered restart and persist BEFORE the caller restarts — so the budget
    /// survives an in-process abort() that never returns.
    fn note_restart(&self, now: u64) {
        self.restarts.fetch_add(1, Ordering::Relaxed);
        self.last_restart_ms.store(now, Ordering::Relaxed);
        self.persist();
    }
    #[cfg(test)]
    fn restarts(&self) -> u32 {
        self.restarts.load(Ordering::Relaxed)
    }
    fn persist(&self) {
        let body = serde_json::json!({
            "restarts": self.restarts.load(Ordering::Relaxed),
            "last_restart_ms": self.last_restart_ms.load(Ordering::Relaxed),
        })
        .to_string();
        // Atomic write (tmp + rename) so a torn/partial file can never be read back as (0,0),
        // which would silently reset BOTH the cap and the cooldown.
        let tmp = self.state_path.with_extension("json.tmp");
        if std::fs::write(&tmp, &body).is_ok() {
            let _ = std::fs::rename(&tmp, &self.state_path);
        }
    }
    #[cfg(test)]
    fn new_for_test() -> Self {
        Self {
            consecutive: AtomicU32::new(0),
            restarts: AtomicU32::new(0),
            last_restart_ms: AtomicU64::new(0),
            quarantined: std::sync::atomic::AtomicBool::new(false),
            quarantined_since_ms: AtomicU64::new(0),
            state_path: std::env::temp_dir().join("sgl_empty_health_test_state.json"),
        }
    }
}

// Fatal backend relaunch budget (see FatalBackendBudget). Max relaunches inside the window,
// with a minimum gap between them, so a box whose GPU fails on every job cannot relaunch-loop.
const FATAL_BACKEND_MAX_RESTARTS: u32 = 3;
const FATAL_BACKEND_MIN_INTERVAL_MS: u64 = 600_000; // >=10 min between fatal-backend relaunches
const FATAL_BACKEND_WINDOW_MS: u64 = 3_600_000; // relaunches older than 1h don't count
/// Unhealthy heartbeats to wait before relaunching, so the job that hit the error finishes
/// reporting its failure to the orchestrator before the process goes away. Past the minimum we
/// keep waiting while jobs are still in flight (their failure reports are still being sent), up
/// to the maximum, so a stuck report can't hold the node down.
const FATAL_BACKEND_SETTLE_CHECKS: u32 = 2;
const FATAL_BACKEND_MAX_SETTLE_CHECKS: u32 = 12;

/// Relaunch budget for a fatal in-process backend error (llama.cpp decode -3, ggml-metal's sticky
/// error state; see `inprocess::is_fatal_backend_error`). The only recovery is a process relaunch,
/// which is `abort()`, so the generic in-memory `restart_attempts` cap resets on every relaunch and
/// cannot stop a relaunch loop. This mirrors `EmptyHealth`'s persisted cap + cooldown instead.
/// Owned by the heartbeat loop alone, so no atomics.
struct FatalBackendBudget {
    restarts: u32,
    last_restart_ms: u64,
    state_path: PathBuf,
}

impl FatalBackendBudget {
    fn load(config_dir: &Path) -> Self {
        Self::load_from(config_dir.join("fatal_backend_restart_state.json"))
    }
    fn load_from(state_path: PathBuf) -> Self {
        let (restarts, last_restart_ms) = std::fs::read_to_string(&state_path)
            .ok()
            .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .map(|v| {
                (
                    v.get("restarts").and_then(|x| x.as_u64()).unwrap_or(0) as u32,
                    v.get("last_restart_ms")
                        .and_then(|x| x.as_u64())
                        .unwrap_or(0),
                )
            })
            .unwrap_or((0, 0));
        Self {
            restarts,
            last_restart_ms,
            state_path,
        }
    }
    /// Relaunches within `window_ms` of the last one; decays to 0 (and persists) once it lapses.
    fn effective_restarts(&mut self, now: u64, window_ms: u64) -> u32 {
        if self.last_restart_ms != 0 && now.saturating_sub(self.last_restart_ms) > window_ms {
            self.restarts = 0;
            self.persist();
        }
        self.restarts
    }
    /// Record a relaunch and persist it BEFORE the caller aborts, which never returns.
    fn note_restart(&mut self, now: u64) {
        self.restarts = self.restarts.saturating_add(1);
        self.last_restart_ms = now;
        self.persist();
    }
    fn persist(&self) {
        let body = serde_json::json!({
            "restarts": self.restarts,
            "last_restart_ms": self.last_restart_ms,
        })
        .to_string();
        // Atomic write (tmp + rename), as EmptyHealth: a torn file must never read back as (0,0).
        let tmp = self.state_path.with_extension("json.tmp");
        if std::fs::write(&tmp, &body).is_ok() {
            let _ = std::fs::rename(&tmp, &self.state_path);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FatalBackendAction {
    /// Just flagged: stay de-advertised and let the failing job report before relaunching.
    Settle,
    /// Relaunched recently: stay de-advertised until the minimum interval passes.
    Cooldown,
    /// Budget used up for this window: stay de-advertised, alive, and do not relaunch.
    Parked,
    /// Relaunch now (persist the budget first).
    Relaunch,
}

fn fatal_backend_action(
    unhealthy_streak: u32,
    jobs_in_flight: bool,
    prior_restarts: u32,
    since_last_restart_ms: u64,
) -> FatalBackendAction {
    if unhealthy_streak < FATAL_BACKEND_SETTLE_CHECKS
        || (jobs_in_flight && unhealthy_streak < FATAL_BACKEND_MAX_SETTLE_CHECKS)
    {
        FatalBackendAction::Settle
    } else if prior_restarts >= FATAL_BACKEND_MAX_RESTARTS {
        FatalBackendAction::Parked
    } else if prior_restarts > 0 && since_last_restart_ms < FATAL_BACKEND_MIN_INTERVAL_MS {
        FatalBackendAction::Cooldown
    } else {
        FatalBackendAction::Relaunch
    }
}

/// True iff a message's `content` carries non-whitespace text. Handles both the string form and
/// OpenAI's array-of-parts form (`[{"type":"text","text":"..."}]`); anything else (null, tool
/// scaffolding) is treated as no-text.
fn message_has_text(content: Option<&serde_json::Value>) -> bool {
    match content {
        Some(serde_json::Value::String(s)) => !s.trim().is_empty(),
        Some(serde_json::Value::Array(parts)) => parts.iter().any(|p| {
            p.get("text")
                .and_then(|t| t.as_str())
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false)
        }),
        _ => false,
    }
}

/// A request "should produce output" iff it allows more than one token AND at least one message
/// carries non-whitespace text. A whitespace/empty prompt or `max_tokens<=1` can legitimately
/// yield an empty reply, so those are exempt from the empty-completion signal (no false trip).
fn request_expects_output(messages: &serde_json::Value, max_tokens: i32) -> bool {
    if max_tokens <= 1 {
        return false;
    }
    messages
        .as_array()
        .map(|arr| arr.iter().any(|m| message_has_text(m.get("content"))))
        .unwrap_or(false)
}

fn is_homura_model(job: &PendingJob) -> bool {
    job.model
        .as_deref()
        .map(|m| {
            let id = m.to_ascii_lowercase();
            id == "homura-30b" || id.contains("homura")
        })
        .unwrap_or(false)
}

fn homura_envelope_prefix_is_valid(prefix: &str) -> bool {
    let lower = prefix.to_ascii_lowercase();
    let mut s = lower.trim();
    if let Some(rest) = s.strip_prefix("<|start|>") {
        s = rest.trim_start();
    }
    if let Some(rest) = s.strip_prefix("assistant") {
        s = rest.trim_start();
    }
    let Some(rest) = s.strip_prefix("to=") else {
        return false;
    };
    let role_len = rest
        .char_indices()
        .find_map(|(i, ch)| {
            if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
                None
            } else {
                Some(i)
            }
        })
        .unwrap_or(rest.len());
    if role_len == 0 {
        return false;
    }
    let tail = rest[role_len..].trim();
    tail.is_empty()
        || tail.starts_with("<|channel|>")
        || tail.split_whitespace().all(|part| {
            part.starts_with("<|channel|>")
                || part.chars().all(|c| c.is_ascii_alphabetic() || c == '_')
        })
}

fn homura_prefix_might_be_envelope(s: &str) -> bool {
    let lower = s.trim_start().to_ascii_lowercase();
    if lower.is_empty() {
        return true;
    }
    ["to=", "<|start|>", "assistant to="]
        .iter()
        .any(|start| start.starts_with(&lower) || lower.starts_with(start))
}

fn find_homura_terminal(s: &str) -> Option<usize> {
    ["<|eot|>", "<|end|>"]
        .iter()
        .filter_map(|marker| s.find(marker))
        .min()
}

fn strip_homura_message_envelope(content: &str) -> String {
    let trimmed = content.trim();
    let Some(message_pos) = trimmed.find("<|message|>") else {
        return content.to_string();
    };
    if !homura_envelope_prefix_is_valid(&trimmed[..message_pos]) {
        return content.to_string();
    }
    let mut body = &trimmed[message_pos + "<|message|>".len()..];
    if let Some(end) = find_homura_terminal(body) {
        body = &body[..end];
    }
    body.trim().to_string()
}

enum HomuraStreamMode {
    Prefix,
    Body,
    Passthrough,
    Done,
}

struct HomuraStreamCleaner {
    mode: HomuraStreamMode,
    buf: String,
}

impl HomuraStreamCleaner {
    fn new() -> Self {
        Self {
            mode: HomuraStreamMode::Prefix,
            buf: String::new(),
        }
    }

    fn push(&mut self, text: &str) -> String {
        if matches!(self.mode, HomuraStreamMode::Done) {
            return String::new();
        }
        self.buf.push_str(text);
        match self.mode {
            HomuraStreamMode::Prefix => self.drain_prefix(),
            HomuraStreamMode::Body => self.drain_body(false),
            HomuraStreamMode::Passthrough => std::mem::take(&mut self.buf),
            HomuraStreamMode::Done => String::new(),
        }
    }

    fn finish(&mut self) -> String {
        match self.mode {
            HomuraStreamMode::Done => String::new(),
            HomuraStreamMode::Prefix => {
                let out = self.drain_prefix();
                if out.is_empty() {
                    std::mem::take(&mut self.buf)
                } else {
                    out + &self.drain_body(true)
                }
            }
            HomuraStreamMode::Body => self.drain_body(true),
            HomuraStreamMode::Passthrough => std::mem::take(&mut self.buf),
        }
    }

    fn drain_prefix(&mut self) -> String {
        let trim_bytes = self.buf.len() - self.buf.trim_start().len();
        let visible = &self.buf[trim_bytes..];
        if let Some(message_pos) = visible.find("<|message|>") {
            if homura_envelope_prefix_is_valid(&visible[..message_pos]) {
                let body_start = trim_bytes + message_pos + "<|message|>".len();
                self.buf = self.buf[body_start..].trim_start().to_string();
                self.mode = HomuraStreamMode::Body;
                return self.drain_body(false);
            }
        }
        if homura_prefix_might_be_envelope(visible) && visible.len() <= 512 {
            return String::new();
        }
        self.mode = HomuraStreamMode::Passthrough;
        std::mem::take(&mut self.buf)
    }

    fn drain_body(&mut self, flush_tail: bool) -> String {
        if let Some(end) = find_homura_terminal(&self.buf) {
            let out = self.buf[..end].trim_end().to_string();
            self.buf.clear();
            self.mode = HomuraStreamMode::Done;
            return out;
        }
        if flush_tail {
            return drain_body_flush_tail(&mut self.buf);
        }
        drain_all_but_marker_tail(&mut self.buf)
    }
}

fn homura_terminal_prefix_tail_len(buf: &str) -> usize {
    ["<|eot|>", "<|end|>"]
        .iter()
        .flat_map(|marker| (1..marker.len()).map(move |n| &marker[..n]))
        .filter(|prefix| buf.ends_with(*prefix))
        .map(str::len)
        .max()
        .unwrap_or(0)
}

fn drain_body_flush_tail(buf: &mut String) -> String {
    let hold = homura_terminal_prefix_tail_len(buf);
    let split_at = buf.len().saturating_sub(hold);
    let out = buf[..split_at].to_string();
    buf.clear();
    out
}

fn drain_all_but_marker_tail(buf: &mut String) -> String {
    let hold = homura_terminal_prefix_tail_len(buf);
    if hold == buf.len() {
        return String::new();
    }
    let split_at = buf.len() - hold;
    let tail = buf[split_at..].to_string();
    let out = buf[..split_at].to_string();
    *buf = tail;
    out
}

/// Outcome of a canary probe. Tri-state on purpose: "inconclusive" (busy/hung/transient) must be
/// distinguished from "recovered", because only a proven `NonEmpty` may clear quarantine — an
/// inconclusive probe leaves a parked engine parked (it never proves recovery), and never restarts.
enum CanaryOutcome {
    /// Engine answered fast with EMPTY content — the zombie signature. Restart-eligible.
    Empty,
    /// Engine answered with real output — proven healthy. Clears quarantine.
    NonEmpty,
    /// Timeout or transport error — busy/hung/dead regime owned by the wedge + /health watchdogs.
    /// A canary queued behind full `--parallel` slots lands here, so it can NOT be read as "dead"
    /// (else an attacker could fill slots with long jobs + a few empties to force a restart) NOR as
    /// "recovered" (else a still-dead engine could un-park on a single slow probe). Do nothing.
    Inconclusive,
}

/// Canary probe: ask our OWN engine one fixed question with a short cap. A user cannot forge the
/// engine's own answer, which is what makes this the ground truth that gates restart/un-park.
async fn run_canary(engine: &InferenceEngine) -> CanaryOutcome {
    let messages = serde_json::json!([
        { "role": "user", "content": "Reply with the single word: ok" }
    ]);
    let probe = engine.chat_completion(messages, 0.0, 8, None, None);
    match tokio::time::timeout(std::time::Duration::from_secs(20), probe).await {
        Ok(Ok(r)) => {
            if r.content.trim().is_empty() {
                CanaryOutcome::Empty
            } else {
                CanaryOutcome::NonEmpty
            }
        }
        Ok(Err(e)) => {
            tracing::warn!("empty-completion canary errored — inconclusive (health/wedge watchdogs own this): {e}");
            CanaryOutcome::Inconclusive
        }
        Err(_) => {
            tracing::warn!("empty-completion canary timed out — inconclusive (engine busy/hung; wedge/health watchdogs own this)");
            CanaryOutcome::Inconclusive
        }
    }
}

use crate::config::{self, NodeConfig};
use crate::crypto::NodeKeypair;
use crate::inference::{ChatMessage, InferenceEngine, InferenceEngineConfig};
use crate::orchestrator::{OrchestratorClient, PendingJob};
use crate::stream_relay::seal_post_chunk;
use crate::tee;

pub struct ResourceConfig {
    pub threads: u32,
    pub gpu_layers: u32,
    pub context_size: u32,
    pub max_jobs: u32,
    pub batch_size: u32,
    pub heartbeat_interval: u64,
    pub resource_percent: u8,
    /// Confidential token streaming. ALWAYS enabled: the node always advertises
    /// the `streaming` capability and serves stream jobs. Whether a given request
    /// streams is the CALLER's choice (`stream: true`), not the operator's — a
    /// provider can't silently disable it. The legacy `--enable-streaming` flag is
    /// now a deprecated no-op kept only so old service definitions still parse.
    pub streaming_enabled: bool,
}

impl ResourceConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn from_args(
        resource_percent: u8,
        threads: Option<u32>,
        gpu_layers: Option<u32>,
        context_size: u32,
        max_jobs: u32,
        batch_size: u32,
        heartbeat_interval: u64,
        _streaming_enabled: bool, // deprecated no-op: streaming is always on (see below)
    ) -> Self {
        let total_cpus = std::thread::available_parallelism()
            .map(|p| p.get() as u32)
            .unwrap_or(4);

        let computed_threads =
            ((total_cpus as f64 * resource_percent as f64 / 100.0).ceil() as u32).max(1);
        let computed_gpu_layers = if resource_percent >= 50 {
            99
        } else {
            (99.0 * resource_percent as f64 / 100.0).round() as u32
        };
        // Windows default: AUTO (omit -ngl, llama.cpp fits offload itself) instead of
        // pinning 99 layers — consumer GPU drivers there are too variable to force max
        // offload (a pinned -ngl 99 fed the first tester's Vulkan crash loop). Explicit
        // --gpu-layers still wins on every platform.
        let default_gpu_layers = if cfg!(windows) {
            crate::inference::GPU_LAYERS_AUTO
        } else {
            computed_gpu_layers
        };

        Self {
            threads: threads.unwrap_or(computed_threads),
            gpu_layers: gpu_layers.unwrap_or(default_gpu_layers),
            context_size,
            max_jobs,
            batch_size,
            heartbeat_interval,
            resource_percent,
            // Always on — providers always stream; the caller opts in per request.
            streaming_enabled: true,
        }
    }

    pub fn load_factor(&self) -> f64 {
        1.0 - (self.resource_percent as f64 / 100.0)
    }
}

/// Bounded de-dup set of job ids the node has already handled. A job can arrive
/// via WS push AND a REST heartbeat poll during transitions — this ensures each
/// runs exactly once. Capped so it can't grow without bound.
struct SeenJobs {
    set: HashSet<String>,
    order: VecDeque<String>,
    cap: usize,
}

impl SeenJobs {
    fn new() -> Self {
        Self {
            set: HashSet::new(),
            order: VecDeque::new(),
            cap: 1024,
        }
    }

    /// Returns true if the id is new (caller should handle it); false if a duplicate.
    fn check_and_insert(&mut self, id: &str) -> bool {
        if self.set.contains(id) {
            return false;
        }
        if self.order.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.set.remove(&old);
            }
        }
        self.set.insert(id.to_string());
        self.order.push_back(id.to_string());
        true
    }
}

/// De-dup + capacity check, then spawn job processing. Shared by the REST poll
/// loop and the WS push callback so both transports are equivalent and safe.
#[allow(clippy::too_many_arguments)]
fn maybe_spawn_job(
    job: PendingJob,
    client: Arc<OrchestratorClient>,
    engine: Option<Arc<InferenceEngine>>,
    systemone_sidecar_url: Option<Arc<String>>,
    node_secret: [u8; 32],
    streaming_enabled: bool,
    active_jobs: Arc<AtomicU32>,
    inflight: Arc<Mutex<HashSet<String>>>,
    seen: Arc<Mutex<SeenJobs>>,
    max_jobs: u32,
    last_activity: Arc<AtomicU64>,
    completions: Arc<AtomicU64>,
    empty_health: Arc<EmptyHealth>,
    telemetry: Arc<crate::telemetry::Telemetry>,
) {
    // Empty-suspect quarantine: while the heartbeat loop is canary-probing (or a
    // canary-confirmed-dead engine is parked), refuse new work so no request hits a suspect
    // engine during the probe/restart window. Not marked seen → the orchestrator re-routes it.
    // This closes the gap where the prior heartbeat's advertisement is still live at the
    // orchestrator during the ≤20s canary (de-advertising alone only takes effect next heartbeat).
    if empty_health.is_quarantined() {
        tracing::debug!(
            "node quarantined (empty-suspect) — deferring job {}",
            job.id
        );
        return;
    }
    // Atomically reserve a slot (capacity check + increment in one CAS) so
    // concurrent WS-push + REST-poll arrivals can't exceed max_jobs.
    if active_jobs
        .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
            if c < max_jobs {
                Some(c + 1)
            } else {
                None
            }
        })
        .is_err()
    {
        // At capacity. Not marked seen, so the next REST poll retries it.
        telemetry.note_deferred_at_capacity();
        tracing::warn!(
            "At max concurrent jobs ({max_jobs}), deferring job {}",
            job.id
        );
        return;
    }
    // De-dup; roll back the reserved slot if this id was already handled.
    {
        let mut s = seen.lock().unwrap();
        if !s.check_and_insert(&job.id) {
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            tracing::debug!("Duplicate job {} ignored", job.id);
            return;
        }
    }
    // Record the REAL in-flight job id so the heartbeat can report exactly what we're
    // running (#119). The orchestrator uses this to clear ghost slots — dispatched jobs
    // we are NOT processing — without ever killing a job we ARE processing.
    inflight.lock().unwrap().insert(job.id.clone());
    // Stamp activity on accept AND completion — the watchdog treats "busy but no
    // activity for too long" as a wedged engine (jobs hang while /health still passes).
    last_activity.store(now_ms(), Ordering::Relaxed);
    tracing::info!("Accepted job {} (type: {})", job.id, job.job_type);
    let job_id = job.id.clone();
    tokio::spawn(async move {
        process_job(
            &client,
            &engine,
            systemone_sidecar_url.clone(),
            &job,
            &node_secret,
            streaming_enabled,
            &empty_health,
            &telemetry,
        )
        .await;
        // Release the slot ONLY if this job is still tracked. The watchdog may have already
        // abandoned it (removed it from inflight + released its slot) when the engine wedged.
        // Gating decrement + completion on inflight membership makes slot-release idempotent,
        // preventing an active_jobs underflow (u32 wrap) and a false progress signal.
        let still_tracked = inflight.lock().unwrap().remove(&job_id);
        if still_tracked {
            active_jobs.fetch_sub(1, Ordering::Relaxed);
            // Genuine progress (the engine responded) — resets the watchdog's abort backstop.
            completions.fetch_add(1, Ordering::Relaxed);
        }
        last_activity.store(now_ms(), Ordering::Relaxed);
    });
}

pub async fn init(
    config_dir: &Path,
    orchestrator_url: &str,
    wallet: &str,
    tee_type: &str,
    models: &[String],
) -> Result<(), String> {
    let cfg_path = config::config_path(config_dir);
    if cfg_path.exists() {
        return Err(format!(
            "Node already initialized. Config at: {}\nTo reinitialize, delete the config directory first.",
            cfg_path.display()
        ));
    }

    let caps = tee::detect();
    tee::print_capabilities(&caps);
    println!();

    tracing::info!("Generating ed25519 keypair...");
    let keypair = NodeKeypair::generate();
    let kp_path = config::keypair_path(config_dir);
    keypair.save(&kp_path)?;
    tracing::info!("Keypair saved to {}", kp_path.display());

    let public_key = keypair.public_key_bs58();
    tracing::info!("Public key: {public_key}");

    tracing::info!("Registering with orchestrator at {orchestrator_url}...");
    let client = OrchestratorClient::new(orchestrator_url, None);
    let registration = client
        .register(wallet, None, tee_type, models, &public_key, &caps)
        .await?;

    tracing::info!("Registered! Node ID: {}", registration.node_id);

    let node_config = NodeConfig {
        node_id: registration.node_id,
        auth_token: registration.auth_token,
        wallet_address: wallet.to_string(),
        tee_type: tee_type.to_string(),
        orchestrator_url: orchestrator_url.to_string(),
        keypair_path: kp_path.to_string_lossy().to_string(),
    };

    config::save_config(config_dir, &node_config)?;
    tracing::info!("Config saved to {}", cfg_path.display());
    tracing::info!("Node initialized. Run `sgl start` to begin processing jobs.");
    tracing::info!("Run `sgl attest` to verify identity before receiving jobs.");

    Ok(())
}

/// `sgl login` — browser device-authorization flow.
/// A login in progress holds this lock (a file in the config dir). Before it existed, a second
/// `sgl login` overwrote the key file the first was about to register: the first login, approved in the
/// browser, then registered its own (older) key while the file held the newer one, and the node could
/// never sign anything the Grid accepted. A lock older than the device-auth session is a crash leftover.
const LOGIN_LOCK_STALE_SECS: u64 = 20 * 60;

struct LoginLock {
    path: PathBuf,
}

impl LoginLock {
    fn acquire(config_dir: &Path) -> Result<Self, String> {
        crate::crypto::create_secure_dir(config_dir)?;
        let path = config_dir.join("login.lock");
        for _ in 0..2 {
            match std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    use std::io::Write;
                    let _ = writeln!(file, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    let age = std::fs::metadata(&path)
                        .and_then(|m| m.modified())
                        .ok()
                        .and_then(|t| t.elapsed().ok())
                        .map(|d| d.as_secs())
                        .unwrap_or(u64::MAX);
                    if age > LOGIN_LOCK_STALE_SECS {
                        let _ = std::fs::remove_file(&path);
                        continue;
                    }
                    return Err(format!(
                        "Another login is already in progress (started {age}s ago). Finish it in your browser, or wait a few minutes for it to expire."
                    ));
                }
                Err(e) => return Err(format!("Couldn't start login: {e}")),
            }
        }
        Err("Couldn't take the login lock. Try again.".to_string())
    }
}

impl Drop for LoginLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Save the key ONLY after the Grid accepted this exact public key, then read it back and require the
/// same key. A mismatch here is the failure that used to surface later as "Signature verification
/// failed" on every attest and result.
fn save_registered_keypair(keypair: &NodeKeypair, kp_path: &Path) -> Result<(), String> {
    keypair.save(kp_path)?;
    let reloaded = NodeKeypair::load(kp_path)?;
    if reloaded.public_key_bs58() != keypair.public_key_bs58() {
        return Err("The saved node key does not match the key that was registered. Run `sgl logout`, then `sgl login` again.".to_string());
    }
    Ok(())
}

pub async fn login(
    config_dir: &Path,
    orchestrator_url: &str,
    tee_type: &str,
    models: &[String],
) -> Result<(), String> {
    let cfg_path = config::config_path(config_dir);
    if cfg_path.exists() {
        return Err(format!(
            "Node already initialized. Config at: {}",
            cfg_path.display()
        ));
    }

    let _login_lock = LoginLock::acquire(config_dir)?;
    // Re-check under the lock: another login may have finished between the first check and now.
    if cfg_path.exists() {
        return Err(format!(
            "Node already initialized. Config at: {}",
            cfg_path.display()
        ));
    }

    let caps = tee::detect();
    tee::print_capabilities(&caps);
    println!();

    // The key lives in memory until the Grid has registered it (see save_registered_keypair).
    let keypair = NodeKeypair::generate();
    let kp_path = config::keypair_path(config_dir);
    let public_key = keypair.public_key_bs58();

    let client = OrchestratorClient::new(orchestrator_url, None);
    let session = client.device_start().await?;

    println!("\n  Open to link this node:\n      {}\n  Approve with your staked Solana wallet (code: {}).\n", session.verify_url, session.user_code);
    // Only hand a real web URL to the OS opener (the verify link is always https from
    // our orchestrator). This guards the platform openers against an unexpected scheme.
    if session.verify_url.starts_with("https://") || session.verify_url.starts_with("http://") {
        #[cfg(target_os = "windows")]
        {
            // `rundll32 url.dll,FileProtocolHandler <url>` hands the URL to the OS URL
            // handler (default browser) as a single CreateProcess argument — no `cmd`
            // shell parsing/injection, and unlike `explorer.exe <url>` it still works on
            // Windows 11 24H2+ (explorer there ignores URLs and opens a file window).
            let _ = std::process::Command::new("rundll32")
                .args(["url.dll,FileProtocolHandler", &session.verify_url])
                .spawn();
        }
        #[cfg(not(target_os = "windows"))]
        {
            let opener = if cfg!(target_os = "macos") {
                "open"
            } else {
                "xdg-open"
            };
            let _ = std::process::Command::new(opener)
                .arg(&session.verify_url)
                .spawn();
        }
    }

    let interval = session.interval.max(2);
    let max_polls = if session.expires_in > 0 {
        (session.expires_in / interval) + 2
    } else {
        200
    };
    tracing::info!("Waiting for approval in the browser...");

    let mut reg_code: Option<String> = None;
    let mut wallet: Option<String> = None;
    for _ in 0..max_polls {
        tokio::time::sleep(std::time::Duration::from_secs(interval)).await;
        match client.device_poll(&session.device_code).await {
            Ok(p) if p.status == "approved" => {
                reg_code = p.registration_code;
                wallet = p.wallet_address;
                break;
            }
            Ok(p) if p.status == "expired" => {
                return Err("Login session expired. Run `sgl login` again.".to_string())
            }
            Ok(_) => {}
            Err(e) => tracing::warn!("poll error (retrying): {e}"),
        }
    }

    let reg_code = reg_code.ok_or("Login timed out waiting for approval.")?;
    let wallet = wallet.unwrap_or_default();
    tracing::info!("Approved by wallet {wallet}. Registering node...");

    let registration = client
        .register(
            &wallet,
            Some(&reg_code),
            tee_type,
            models,
            &public_key,
            &caps,
        )
        .await?;

    save_registered_keypair(&keypair, &kp_path)?;
    let node_config = NodeConfig {
        node_id: registration.node_id,
        auth_token: registration.auth_token,
        wallet_address: wallet,
        tee_type: tee_type.to_string(),
        orchestrator_url: orchestrator_url.to_string(),
        keypair_path: kp_path.to_string_lossy().to_string(),
    };
    config::save_config(config_dir, &node_config)?;
    tracing::info!(
        "Linked! Node ID: {}. Run `sgl attest`, then `sgl start --model-path <model.gguf>`.",
        node_config.node_id
    );
    Ok(())
}

/// Headless login for one-click machine deploys (cloud-init): registers with a
/// single-use provision code issued by the deploy pipeline and bound to the buyer's
/// wallet, instead of the interactive browser device flow. Identical trust model to
/// `login` — the keypair is generated ON this machine (private key never leaves it)
/// and the orchestrator validates the code + wallet + stake server-side before
/// returning the auth token. Only a short-lived, one-time code transits cloud-init.
pub async fn login_headless(
    config_dir: &Path,
    orchestrator_url: &str,
    tee_type: &str,
    models: &[String],
    code: &str,
    wallet: &str,
) -> Result<(), String> {
    let cfg_path = config::config_path(config_dir);
    if cfg_path.exists() {
        return Err(format!(
            "Node already initialized. Config at: {}",
            cfg_path.display()
        ));
    }
    if code.trim().is_empty() || wallet.trim().is_empty() {
        return Err("Provision code and wallet must be non-empty.".to_string());
    }

    let _login_lock = LoginLock::acquire(config_dir)?;
    if cfg_path.exists() {
        return Err(format!(
            "Node already initialized. Config at: {}",
            cfg_path.display()
        ));
    }

    let caps = tee::detect();
    tee::print_capabilities(&caps);

    let keypair = NodeKeypair::generate();
    let kp_path = config::keypair_path(config_dir);
    let public_key = keypair.public_key_bs58();

    let client = OrchestratorClient::new(orchestrator_url, None);
    tracing::info!("Registering node headlessly for wallet {wallet}...");
    let registration = client
        .register(wallet, Some(code), tee_type, models, &public_key, &caps)
        .await?;

    save_registered_keypair(&keypair, &kp_path)?;
    let node_config = NodeConfig {
        node_id: registration.node_id,
        auth_token: registration.auth_token,
        wallet_address: wallet.to_string(),
        tee_type: tee_type.to_string(),
        orchestrator_url: orchestrator_url.to_string(),
        keypair_path: kp_path.to_string_lossy().to_string(),
    };
    config::save_config(config_dir, &node_config)?;
    tracing::info!(
        "Linked! Node ID: {}. Run `sgl start --model-path <model.gguf>`.",
        node_config.node_id
    );
    Ok(())
}

/// Continuous-batching concurrency: how many requests this node serves in parallel.
/// llama-server runs N slots (`--parallel N --cont-batching`) over ONE loaded model — the
/// weights load once, so the only per-slot RAM cost is the KV cache. We keep each slot's
/// usable context at the operator's configured `context_size` by setting the server's total
/// `-c` to `slots * context_size` (llama-server divides total context across slots), so
/// concurrency trades RAM, not per-request context.
///
/// RAM-aware + conservative so a small operator Mac never OOMs:
///   fixed    = model weights (≈ GGUF file size) + headroom for OS/runtime/app
///   per-slot = KV cache at `context_size` (estimated from model size, rounded up)
///   slots    = clamp(free_for_kv / per_slot_kv, 1, MAX_SLOTS)
/// Boxes under MIN_RAM stay at 1. An explicit `--max-jobs N>0` caps (never raises) the auto
/// value; the baked default of 0 means "auto". This keeps `--max-jobs 1` literal.
fn compute_parallel_slots(
    memory_gb: f64,
    model_path: &Path,
    context_size: u32,
    requested_max_jobs: u32,
) -> u32 {
    // Ceiling on auto-sized slots. Raised 2 → 4 (2026-07-03): the per-slot KV estimate below
    // is deliberately HIGH and the RAM budget still gates the actual count per machine+model
    // (a 14B on 16GB still gets 1; a 2-3B on 24GB can use the headroom). Verified locally at
    // 3 concurrent sequences on a 16GB M4 (in-process, gemma-2-2b) with correct outputs and
    // deterministic token counts. Apple Silicon is unified memory, so model weights + KV
    // share ONE pool — we never assume 100% of RAM is ours.
    const MAX_SLOTS: u32 = 4;
    const OVERHEAD_GB: f64 = 4.0; // OS + llama runtime + node app + mmap slack
    const MIN_RAM_FOR_BATCHING_GB: f64 = 16.0;
    const USABLE_FRACTION: f64 = 0.85; // headroom for the rest of the machine

    let model_gb = std::fs::metadata(model_path)
        .map(|m| m.len() as f64 / 1e9)
        .unwrap_or(6.0); // unknown size → assume large, stay safe

    if memory_gb < MIN_RAM_FOR_BATCHING_GB {
        return 1; // too small to risk concurrency
    }

    // KV per slot at the configured context, estimated HIGH so we under-provision slots
    // rather than risk OOM (the estimate ignores exact dtype/arch, so we round up).
    let per_slot_kv_gb = (model_gb * 0.20).max(0.4) * (context_size as f64 / 8192.0).max(0.25);
    let usable = memory_gb * USABLE_FRACTION;
    let free_for_kv = (usable - model_gb - OVERHEAD_GB).max(0.0);
    let auto = ((free_for_kv / per_slot_kv_gb).floor() as u32).clamp(1, MAX_SLOTS);

    if requested_max_jobs > 0 {
        auto.min(requested_max_jobs) // explicit override caps, never raises past RAM-safe
    } else {
        auto
    }
}

/// How long a slot may be "busy with zero progress" before the watchdog treats the engine
/// as wedged. MUST exceed the orchestrator's model-aware stuck-job SLA (≈360s for 7–12B,
/// 900s for 13–34B, 1800s for 65B+) so a legitimately slow large-model inference is never
/// killed early. Tiered by GGUF size (a node serves one model) + margin over the SLA.
/// In-process concurrency (advertised capacity). DYNAMIC by default: the same machine- and
/// model-aware budget the server engine uses (total RAM, model file size, per-request
/// context) decides how many sequences batch concurrently — a small model on a big box gets
/// more slots, a big model on a small box gets 1. `SGL_INPROCESS_SLOTS=<n>` is a manual
/// override for operators/benchmarks, still capped by the RAM budget so a custom value can
/// never exceed what memory can safely hold.
fn inprocess_slots(
    memory_gb: f64,
    model_path: &Path,
    context_size: u32,
    requested_max_jobs: u32,
) -> u32 {
    let ram_cap =
        compute_parallel_slots(memory_gb, model_path, context_size, requested_max_jobs).max(1);
    match std::env::var("SGL_INPROCESS_SLOTS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
    {
        Some(n) if n >= 1 => n.min(ram_cap), // custom, RAM-capped
        _ => ram_cap,                        // dynamic default (machine + model aware)
    }
}

/// System One sidecars do not load GGUF weights in this process, so the GGUF
/// RAM estimator above cannot size slots for them. Laya/MLX can handle several
/// tiny typed-decision calls concurrently on Apple Silicon, but keep the default
/// conservative because third-party sidecars may serialize internally. Explicit
/// `--max-jobs 1` still pins strict single-flight; `0` means this safe auto mode.
fn systemone_sidecar_slots(memory_gb: f64, requested_max_jobs: u32) -> u32 {
    const AUTO_MAX_SLOTS: u32 = 3;
    let auto = if memory_gb >= 24.0 {
        3
    } else if memory_gb >= 12.0 {
        2
    } else {
        1
    };
    let auto = auto.min(AUTO_MAX_SLOTS);
    if requested_max_jobs > 0 {
        auto.min(requested_max_jobs).max(1)
    } else {
        auto
    }
}

fn wedge_timeout_ms(model_path: &Path) -> u64 {
    let gb = std::fs::metadata(model_path)
        .map(|m| m.len() as f64 / 1e9)
        .unwrap_or(6.0);
    if gb < 11.0 {
        600_000 // ~7–12B: SLA 360s + margin
    } else if gb < 40.0 {
        1_200_000 // ~13–34B: SLA 900s + margin
    } else {
        2_100_000 // 65B+: SLA 1800s + margin
    }
}

/// A pinned external executable is a request to run the server engine. Never accept
/// its identity and then silently serve through the in-process engine instead.
/// A Linux build WITHOUT the GPU (Vulkan) backend: the `sgl-linux-*` CPU assets.
const LINUX_CPU_BUILD: bool = cfg!(all(target_os = "linux", not(feature = "vulkan")));

/// The inference engine when SGL_ENGINE is unset.
///
/// - macOS and Linux GPU builds: in-process. On macOS it keeps the decrypted prompt inside
///   this attested process; on Linux GPU it was verified on a real NVIDIA A16 host (every
///   layer on Vulkan0, 2s against 43s for the CPU build, identical token counts).
/// - Linux CPU builds: the server engine. The embedded llama.cpp is compiled for baseline
///   x86-64 (no AVX2/FMA: the release builds no target-cpu, and llama-cpp-sys-2 maps Rust
///   target features straight to GGML flags), while the pinned llama-server picks the best
///   CPU kernels at runtime. Measured on a 4-vCPU runner with Singularity MARC 0.8B: about
///   1 minute per request through llama-server against 15 to 20 minutes in-process, so a
///   CPU node defaulting to in-process timed out every Grid request. Raising the build's
///   target-cpu would break older CPUs (SIGILL); runtime dispatch avoids that.
/// - Windows: unchanged (in-process).
fn default_engine_mode() -> crate::inference::EngineMode {
    if cfg!(not(feature = "inprocess")) || LINUX_CPU_BUILD {
        crate::inference::EngineMode::Server
    } else {
        crate::inference::EngineMode::InProcess
    }
}

/// Hardware-confidential tiers (attestation can route Confidential-tier work here).
fn is_confidential_tee(tee_type: &str) -> bool {
    matches!(tee_type, "intel_tdx" | "amd_sev" | "nvidia_cc" | "apple_se")
}

/// The default engine for this node. A confidential node keeps the in-process engine even
/// on a Linux CPU build, so decrypted Confidential-tier prompts never leave the node
/// process; the orchestrator routes by attestation, not by engine.
fn default_engine_for_tee(tee_type: &str) -> crate::inference::EngineMode {
    if cfg!(feature = "inprocess") && is_confidential_tee(tee_type) {
        crate::inference::EngineMode::InProcess
    } else {
        default_engine_mode()
    }
}

#[cfg(test)]
mod default_engine_tests {
    use super::{default_engine_for_tee, default_engine_mode, LINUX_CPU_BUILD};
    use crate::inference::EngineMode;

    #[test]
    fn linux_cpu_builds_default_to_the_server_engine() {
        let m = default_engine_mode();
        if cfg!(all(target_os = "linux", not(feature = "vulkan"))) {
            assert!(LINUX_CPU_BUILD);
            assert_eq!(m, EngineMode::Server);
        } else if cfg!(all(feature = "inprocess", target_os = "macos")) {
            assert!(!LINUX_CPU_BUILD);
            assert_eq!(m, EngineMode::InProcess);
        } else if cfg!(all(feature = "inprocess", target_os = "linux", feature = "vulkan")) {
            assert_eq!(m, EngineMode::InProcess);
        }
    }

    #[test]
    fn confidential_nodes_always_keep_the_in_process_engine() {
        if cfg!(feature = "inprocess") {
            for t in ["intel_tdx", "amd_sev", "nvidia_cc", "apple_se"] {
                assert_eq!(default_engine_for_tee(t), EngineMode::InProcess, "{t}");
            }
        }
        // Standard-tier claims follow the platform default.
        for t in ["linux_se", "none"] {
            assert_eq!(default_engine_for_tee(t), default_engine_mode(), "{t}");
        }
    }
}

fn select_pinned_llama_engine(
    mode: crate::inference::EngineMode,
    mode_explicit: bool,
    pinned_llama_server: bool,
) -> Result<crate::inference::EngineMode, String> {
    if !pinned_llama_server {
        return Ok(mode);
    }
    if mode_explicit && mode == crate::inference::EngineMode::InProcess {
        return Err(
            "--llama-server-path cannot be combined with SGL_ENGINE=inprocess".to_string(),
        );
    }
    Ok(crate::inference::EngineMode::Server)
}

#[cfg(test)]
mod pinned_llama_engine_tests {
    use super::select_pinned_llama_engine;
    use crate::inference::EngineMode;

    #[test]
    fn pinned_runtime_selects_the_server_engine_from_the_mac_default() {
        assert_eq!(
            select_pinned_llama_engine(EngineMode::InProcess, false, true).unwrap(),
            EngineMode::Server
        );
    }

    #[test]
    fn explicit_inprocess_cannot_ignore_the_pinned_runtime() {
        assert!(select_pinned_llama_engine(EngineMode::InProcess, true, true)
            .unwrap_err()
            .contains("SGL_ENGINE=inprocess"));
    }

    #[test]
    fn unpinned_and_explicit_server_modes_keep_their_selected_engines() {
        assert_eq!(
            select_pinned_llama_engine(EngineMode::InProcess, false, false).unwrap(),
            EngineMode::InProcess
        );
        assert_eq!(
            select_pinned_llama_engine(EngineMode::Server, true, true).unwrap(),
            EngineMode::Server
        );
    }
}

pub async fn start(
    config_dir: &Path,
    orchestrator_url: &str,
    model_path: Option<&str>,
    model_name: Option<&str>,
    llama_server_path: Option<&str>,
    llama_server_sha256: Option<&str>,
    embedding_python: Option<&str>,
    stt_whisper: Option<&str>,
    stt_whisper_sha256: Option<&str>,
    stt_python: Option<&str>,
    stt_smoke_dir: Option<&str>,
    tts_python: Option<&str>,
    tts_model_dir: Option<&str>,
    image_python: Option<&str>,
    image_model_dir: Option<&str>,
    video: Option<crate::video::VideoConfig>,
    systemone_sidecar_url: Option<&str>,
    mmproj_path: Option<&str>,
    image_max_tokens: Option<u32>,
    inference_port: u16,
    rc: &ResourceConfig,
) -> Result<(), String> {
    let explicit_llama_server =
        crate::inference::explicit_llama_server(llama_server_path, llama_server_sha256)?;
    if explicit_llama_server.is_some() && model_path.is_none() {
        return Err("--llama-server-path requires --model-path".to_string());
    }
    let cfg = config::load_config(config_dir)?;
    let keypair = NodeKeypair::load(&config::keypair_path(config_dir))?;

    let client = Arc::new(OrchestratorClient::new(
        orchestrator_url,
        Some(cfg.auth_token.clone()),
    ));

    let total_cpus = std::thread::available_parallelism()
        .map(|p| p.get() as u32)
        .unwrap_or(4);

    tracing::info!(
        "Starting node {} (wallet: {})",
        cfg.node_id,
        cfg.wallet_address
    );
    tracing::info!("Public key: {}", keypair.public_key_bs58());
    tracing::info!("Resource config:");
    tracing::info!("  Preset:       {}%", rc.resource_percent);
    tracing::info!("  Threads:      {}/{}", rc.threads, total_cpus);
    tracing::info!("  GPU layers:   {}", rc.gpu_layers);
    tracing::info!("  Context:      {} tokens", rc.context_size);
    tracing::info!("  Batch size:   {}", rc.batch_size);
    tracing::info!(
        "  Max jobs:     {}",
        if rc.max_jobs == 0 {
            "auto".to_string()
        } else {
            rc.max_jobs.to_string()
        }
    );
    tracing::info!(
        "  Streaming:    {}",
        if rc.streaming_enabled {
            "enabled"
        } else {
            "disabled"
        }
    );

    let mut engine: Option<Arc<InferenceEngine>> = None;
    let mut models: Vec<String> = vec![];
    let mut systemone_sidecar_url = if model_path.is_none() {
        systemone_sidecar_url
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .map(|s| {
                validate_systemone_sidecar_url(&s)?;
                Ok::<_, String>(s)
            })
            .transpose()?
    } else {
        if systemone_sidecar_url.is_some() {
            tracing::warn!("--systemone-sidecar-url is ignored when --model-path is set");
        }
        None
    };
    // Continuous-batching concurrency: how many requests this node serves at once.
    // Defaults to 1 (no model, or in-process engine); the server engine computes a
    // RAM-aware value below. Used for the LOCAL capacity gate AND advertised to the
    // orchestrator so it dispatches up to this many concurrent jobs.
    let mut effective_slots: u32 = 1;
    let mut active_gpu_layers = rc.gpu_layers;
    // #159 watchdog timeout, model-aware (set from the GGUF size once we know the model).
    let mut wedge_ms: u64 = 600_000;

    // A speech node has no single model file: its pinned folder doubles as the model path,
    // so `--model-name kokoro-82m --tts-python .. --tts-model-dir ..` is enough.
    let model_path = model_path
        .or(model_name
            .filter(|n| crate::tts::is_speech_model(n))
            .and(tts_model_dir))
        .or(model_name
            .filter(|n| crate::image::is_image_model(n))
            .and(image_model_dir))
        .or(video.as_ref().and_then(|v| v.model_dir.to_str()));
    if let Some(path) = model_path {
        let name = model_name.map(|s| s.to_string()).unwrap_or_else(|| {
            Path::new(path)
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "unknown".to_string())
        });
        let gguf_systemone = crate::inference::is_gguf_systemone_model(&name);
        let machine_memory_gb = tee::detect().memory_gb;
        crate::inference::validate_model_memory(&name, machine_memory_gb)?;
        active_gpu_layers = crate::inference::gpu_layers_for_model(&name, rc.gpu_layers);
        if active_gpu_layers != rc.gpu_layers {
            tracing::info!("  GPU layers:   {active_gpu_layers} (xMESH verified accelerator path)");
        }

        // Crash-loop engine auto-swap: if the OS service keeps restarting a young-dying
        // node on the GPU (Vulkan) engine, swap to the CPU build before creating the
        // engine. No-op on in-process/mac installs (no engine.variant marker).
        crate::setup::crashloop_autoswap().await;

        // Engine selection: SGL_ENGINE=server|inprocess. DEFAULT = in-process on builds
        // that ship it (macOS: the model runs INSIDE this attested process — no separate
        // llama-server child that can die while the wrapper heartbeats "healthy", killing
        // the zombie-node class by design). SGL_ENGINE=server remains the escape hatch.
        // Builds without the feature (Linux, for now) default to the server engine.
        let engine_explicit = std::env::var("SGL_ENGINE")
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        let engine_mode = match std::env::var("SGL_ENGINE").ok().as_deref() {
            Some(s) if !s.is_empty() => crate::inference::EngineMode::parse(s)?,
            _ => default_engine_for_tee(&cfg.tee_type),
        };
        // xMESH uses llama.cpp's native /v1/systemone server endpoint. The embedded
        // llama-cpp crate does not expose the decision batch API yet, so this model
        // must use the hash-pinned server engine on every platform.
        let engine_mode = if gguf_systemone {
            if engine_explicit
                && std::env::var("SGL_ENGINE")
                    .map(|value| {
                        value.eq_ignore_ascii_case("inprocess")
                            || value.eq_ignore_ascii_case("in-process")
                    })
                    .unwrap_or(false)
            {
                return Err(format!(
                    "{} requires the llama-server engine for /v1/systemone",
                    crate::inference::XMESH_MODEL_ID
                ));
            }
            crate::inference::EngineMode::Server
        } else {
            engine_mode
        };
        // Vision used to REQUIRE the server engine, which meant handing the decrypted prompt
        // and the image to a llama-server child over an unauthenticated 127.0.0.1 socket the
        // operator could read. A `vision` build serves images in-process instead, so the force
        // only remains where it is still true: builds without the feature.
        #[cfg(not(feature = "vision"))]
        let engine_mode = match engine_mode {
            crate::inference::EngineMode::InProcess if mmproj_path.is_some() => {
                tracing::warn!(
                    "--mmproj-path set: using the server engine (this build can't serve vision in-process)"
                );
                crate::inference::EngineMode::Server
            }
            m => m,
        };
        let engine_mode = select_pinned_llama_engine(
            engine_mode,
            engine_explicit,
            explicit_llama_server.is_some(),
        )?;
        // Linux CPU builds default to the server engine (see default_engine_mode()). Operators
        // who ran the earlier in-process default may never have installed llama.cpp, so put
        // the pinned, hash-verified CPU build in place before starting. Best-effort: if the
        // download fails, create() below falls back to the in-process engine.
        let linux_cpu_server_default = LINUX_CPU_BUILD
            && !engine_explicit
            && explicit_llama_server.is_none()
            && engine_mode == crate::inference::EngineMode::Server;
        if linux_cpu_server_default && !crate::setup::managed_server_healthy() {
            tracing::info!("Installing the pinned llama.cpp server for this CPU node (one-time)");
            if let Err(e) = crate::setup::run(true).await {
                tracing::warn!("llama.cpp install failed ({e}): trying existing installs");
            }
        }

        let model_pb = PathBuf::from(path);
        // Continuous batching applies to BOTH engines, sized by the same machine+model-aware
        // budget (RAM, model size, per-request context) so a node advertises the same honest
        // capacity whichever engine it runs. In-process additionally honors the
        // SGL_INPROCESS_SLOTS override (custom, still RAM-capped) — see inprocess_slots().
        effective_slots = if gguf_systemone {
            // A complete 2K decision batch is substantially heavier than token
            // generation. One universal slot is the verified safe default for CPU,
            // Metal, Vulkan, and CUDA; raise only after platform canaries prove it.
            1
        } else {
            match engine_mode {
                crate::inference::EngineMode::Server => compute_parallel_slots(
                    machine_memory_gb,
                    &model_pb,
                    rc.context_size,
                    rc.max_jobs,
                ),
                crate::inference::EngineMode::InProcess => inprocess_slots(
                    machine_memory_gb,
                    &model_pb,
                    rc.context_size,
                    rc.max_jobs,
                ),
            }
        };
        if crate::embed_catalog::is_multimodal_embedding_model(&name)
            || crate::stt::is_stt_model(&name)
            || crate::tts::is_speech_model(&name)
            || crate::image::is_image_model(&name)
            || crate::video::is_video_model(&name)
        {
            effective_slots = 1;
        }
        wedge_ms = wedge_timeout_ms(&model_pb).max(crate::video_job::media_wedge_ms(&name));
        // llama-server divides its total `-c` across slots, so pass slots × context_size
        // to keep each slot at the operator's configured per-request context.
        let per_slot_ctx = if gguf_systemone {
            crate::inference::XMESH_CONTEXT_TOKENS
        } else {
            rc.context_size
        };
        let total_ctx = effective_slots
            .saturating_mul(per_slot_ctx)
            .max(per_slot_ctx);

        tracing::info!("Loading model: {name} from {path}");
        tracing::info!(
            "  Parallel slots: {effective_slots} (continuous batching) — total ctx {total_ctx} ({} per slot)",
            per_slot_ctx
        );
        let eng_config = InferenceEngineConfig {
            llama_server: explicit_llama_server.clone(),
            embedding_python: embedding_python.map(PathBuf::from),
            stt_whisper: stt_whisper.map(PathBuf::from),
            stt_whisper_sha256: stt_whisper_sha256.map(str::to_string),
            stt_python: stt_python.map(PathBuf::from),
            stt_smoke_dir: stt_smoke_dir.map(PathBuf::from),
            tts_python: tts_python.map(PathBuf::from),
            tts_model_dir: tts_model_dir.map(PathBuf::from),
            image_python: image_python.map(PathBuf::from),
            image_model_dir: image_model_dir.map(PathBuf::from),
            video: video.clone().map(Box::new),
            model_path: model_pb,
            model_name: name.clone(),
            port: inference_port,
            threads: rc.threads,
            gpu_layers: active_gpu_layers,
            context_size: total_ctx,
            batch_size: if gguf_systemone {
                crate::inference::XMESH_CONTEXT_TOKENS
            } else {
                rc.batch_size
            },
            parallel_slots: effective_slots,
            mmproj_path: mmproj_path.map(PathBuf::from),
            image_max_tokens,
        };
        tracing::info!("Inference engine mode: {engine_mode:?}");
        // New-arch fallback: the embedded llama.cpp (llama-cpp-2 crate) trails the
        // llama-server pin, so a model whose arch landed upstream recently (e.g.
        // muse-glimmer needs >= b10353) loads fine under the server engine but fails
        // in-process. When the DEFAULTED in-process engine can't create, retry once
        // as a server child instead of dying. Deliberately narrow: an EXPLICIT
        // SGL_ENGINE=inprocess still fails loudly (operator asked for that engine),
        // and embedding models are excluded — create() routes them to the dedicated
        // embed engine before engine_mode applies, so their failures are unrelated.
        let eng = match InferenceEngine::create(eng_config.clone(), engine_mode).await {
            Ok(e) => e,
            Err(err)
                if engine_mode == crate::inference::EngineMode::InProcess
                    && !engine_explicit
                    && !crate::embed_catalog::is_embedding_model(&eng_config.model_name) =>
            {
                tracing::warn!(
                    "In-process engine failed to load {name} ({err}) — retrying with the \
                     server engine (llama-server carries newer model archs)"
                );
                // macOS self-provisioning: the server retry needs a llama-server whose
                // llama.cpp is at least as new as our pin — a stale Homebrew copy would
                // fail on the same new arch that broke in-process. Install the managed,
                // hash-verified pinned build (one-time ~11 MB) so app-only operators
                // never touch Homebrew. Best-effort: if the download fails we still
                // retry with whatever find_llama_server() can locate.
                #[cfg(target_os = "macos")]
                if !crate::setup::managed_server_healthy() {
                    if let Err(e) = crate::setup::run(false).await {
                        tracing::warn!(
                            "llama.cpp self-provision failed ({e}) — trying existing installs"
                        );
                    }
                }
                InferenceEngine::create(eng_config, crate::inference::EngineMode::Server).await?
            }
            Err(err)
                if linux_cpu_server_default
                    && !gguf_systemone
                    && cfg!(feature = "inprocess")
                    && (mmproj_path.is_none() || cfg!(feature = "vision")) =>
            {
                tracing::warn!(
                    "Server engine failed to start {name} ({err}): retrying with the in-process \
                     engine (slower on CPU, but serving)"
                );
                InferenceEngine::create(eng_config, crate::inference::EngineMode::InProcess)
                    .await?
            }
            Err(err) => return Err(err),
        };
        if gguf_systemone {
            systemone_sidecar_url = eng.systemone_base_url().map(str::to_string);
            if systemone_sidecar_url.is_none() {
                return Err("xMESH started without a /v1/systemone runtime".into());
            }
        }
        models.push(name);
        engine = Some(Arc::new(eng));
        tracing::info!("Inference engine ready ({engine_mode:?})");
    } else if systemone_sidecar_url.is_some() {
        let name = model_name.unwrap_or("convaiinnovations/laya").to_string();
        models.push(name.clone());
        effective_slots = systemone_sidecar_slots(tee::detect().memory_gb, rc.max_jobs);
        tracing::info!(
            "System One sidecar mode enabled for {name} at {} (slots: {effective_slots})",
            systemone_sidecar_url.as_deref().unwrap_or_default()
        );
    } else {
        tracing::warn!("No model specified — node will register but cannot process inference jobs");
        tracing::warn!("Use --model-path <path.gguf> --model-name <name> to enable inference, or --systemone-sidecar-url <url> --model-name convaiinnovations/laya for System One");
    }

    tracing::info!("Heartbeat interval: {}s", rc.heartbeat_interval);

    // Node's X25519 encryption key (derived from its ed25519 seed). Published on
    // every REST heartbeat so the orchestrator can seal prompts to it (E2E).
    let node_secret = keypair.signing_key.to_bytes();
    let node_enc_pubkey =
        crate::encryption::EncryptionKeypair::from_ed25519_seed(&node_secret).public_key_bs58();
    tracing::info!("X25519 encryption key: {node_enc_pubkey}");

    // #94: sign the keybind blob once (it's static per node — node_id + ed25519 +
    // x25519 + key_version are all fixed) and publish it on every heartbeat. Clients
    // verify this against the node's on-chain identity before sealing, so a malicious
    // orchestrator can't substitute its own key. Backward-compatible: if signing
    // can't happen (e.g. node_id isn't a UUID) we just publish the key unsigned.
    const KEY_VERSION: u32 = 1;
    let node_enc_pubkey_bytes =
        crate::encryption::EncryptionKeypair::from_ed25519_seed(&node_secret).public_key_bytes();
    let keybind_sig = crate::crypto::sign_keybind_v1(
        &node_secret,
        &cfg.node_id,
        &node_enc_pubkey_bytes,
        KEY_VERSION,
    );
    let key_version_opt = keybind_sig.as_ref().map(|_| KEY_VERSION);
    match &keybind_sig {
        Some(_) => {
            tracing::info!("Signed key identity published (keybind v1, key_version={KEY_VERSION})")
        }
        None => {
            tracing::warn!("Could not sign keybind (node_id not a UUID?) — publishing key unsigned")
        }
    }
    // E2E v3 (hybrid post-quantum): independent ML-KEM-768 key next to keypair.json, bound
    // to this identity by keybind v2 and published on the REST heartbeat. Additive: on any
    // failure (or SGL_E2E_V3=0) the node serves v1/v2 exactly as before.
    crate::e2e_v3::init_node_kem(config_dir, &node_secret, &cfg.node_id, &node_enc_pubkey_bytes, KEY_VERSION);

    // Mac step 1 (2026-10-30): Secure Enclave identity key, made once and reported on every
    // heartbeat. Record-only: None on any machine without an enclave, or on any failure, and
    // the node serves exactly as before. Kill switch: SGL_SE_IDENTITY=0.
    // Off the startup path with a hard deadline: a stalled Security service or file read must
    // never keep a node from serving. On timeout it just runs without the key this session.
    let se_identity = {
        let dir = config_dir.to_path_buf();
        let secret = node_secret;
        let node_id = cfg.node_id.clone();
        let task = tokio::task::spawn_blocking(move || {
            crate::se_identity::load_or_create(&dir, &secret, &node_id)
        });
        match tokio::time::timeout(std::time::Duration::from_secs(5), task).await {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                tracing::warn!("Secure Enclave identity task failed ({e}); continuing without it");
                None
            }
            Err(_) => {
                tracing::warn!("Secure Enclave identity timed out after 5s; continuing without it");
                None
            }
        }
    };
    if let Some(se) = &se_identity {
        tracing::info!("Secure Enclave identity key: {}", se.public_key);
    }

    // sha256 of the running binary, computed ONCE (reading the whole exe every
    // heartbeat would be wasteful — it can't change under a live process). Sent on
    // every heartbeat so the orchestrator tracks the build that's actually serving
    // and re-gates it against the allowlist (the attest-time hash goes stale the
    // moment `sgl update` swaps the binary). Empty string → send None.
    let binary_hash = {
        let h = crate::tee::detect_binary_hash();
        if h.is_empty() {
            None
        } else {
            Some(h)
        }
    };

    let active_jobs = Arc::new(AtomicU32::new(0));
    // Real in-flight job ids (#119) — reported in each heartbeat so the orchestrator can
    // clear ghost slots safely. Distinct from `active_jobs` (the capacity CAS counter).
    let inflight: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    let seen_jobs = Arc::new(Mutex::new(SeenJobs::new()));
    // #159 watchdog input: unix-ms of the last job accept/completion. The heartbeat loop
    // treats "busy (active_jobs>0) but no activity for WEDGE_MS" as a wedged engine —
    // catches the case where llama-server answers /health but inference hangs forever.
    let last_activity = Arc::new(AtomicU64::new(now_ms()));
    // Monotonic count of genuinely-completed jobs — the watchdog resets its abort
    // backstop only when this advances (real progress, not a forced slot-reset).
    let completions = Arc::new(AtomicU64::new(0));
    // Empty-completion self-heal state (shared across both dispatch paths + the heartbeat loop).
    // Catches the "answers /health but returns 0 tokens" zombie the other watchdogs miss.
    let empty_health = Arc::new(EmptyHealth::load(config_dir));
    let systemone_sidecar = systemone_sidecar_url.map(Arc::new);
    // Additive heartbeat telemetry (telemetry.rs), fed by both dispatch paths.
    let telemetry = Arc::new(crate::telemetry::Telemetry::new());

    // ── WebSocket push-dispatch (additive fast-path) ──────────────────
    // Connects to the orchestrator and processes jobs the instant they're pushed,
    // removing the heartbeat pickup delay. If the socket is down the REST loop
    // below keeps serving (fallback). Jobs are de-duplicated by id across both.
    let ws_state = Arc::new(crate::ws::WsState::new());
    {
        let base = orchestrator_url.to_string();
        let node_id = cfg.node_id.clone();
        let client_ws = Arc::clone(&client);
        let client_job = Arc::clone(&client);
        let client_tok = Arc::clone(&client);
        let engine_ws = engine.clone();
        let systemone_ws = systemone_sidecar.clone();
        let secret = node_secret;
        let se = rc.streaming_enabled;
        let aj = Arc::clone(&active_jobs);
        let inf = Arc::clone(&inflight);
        let sj = Arc::clone(&seen_jobs);
        let mj = effective_slots;
        let la = Arc::clone(&last_activity);
        let co = Arc::clone(&completions);
        let eh = Arc::clone(&empty_health);
        let tm = Arc::clone(&telemetry);
        let st = Arc::clone(&ws_state);
        let cfg_tok = cfg.clone();
        let config_dir_buf = config_dir.to_path_buf();
        let embedding_heartbeat: Option<Arc<dyn Fn() -> serde_json::Value + Send + Sync>> =
            engine.as_ref().filter(|e| e.mode_label() == "embedding-worker").map(|eng| {
                let eng = eng.clone();
                let models = models.clone();
                let encryption_public_key = node_enc_pubkey.clone();
                let signature = keybind_sig.clone();
                let current_load = rc.load_factor();
                Arc::new(move || {
                    let snapshot=eng.embedding_snapshot(&models).expect("dedicated embedding engine");
                    let (available,cap)=(snapshot.available_models,snapshot.capabilities);
                    serde_json::json!({"type":"heartbeat", "current_load":current_load,
                        "available_models":available, "capabilities":crate::orchestrator::eg2_capability_wire(cap),
                        "encryption_public_key":encryption_public_key,
                        "encryption_public_key_signature":signature, "key_version":key_version_opt,
                        "max_concurrent_jobs":1})
                }) as Arc<dyn Fn() -> serde_json::Value + Send + Sync>
            });
        let stt_heartbeat: Option<Arc<dyn Fn() -> serde_json::Value + Send + Sync>> =
            engine.as_ref().filter(|e| e.mode_label() == "stt-worker").map(|eng| {
                let eng = eng.clone();
                let models = models.clone();
                let encryption_public_key = node_enc_pubkey.clone();
                let signature = keybind_sig.clone();
                let current_load = rc.load_factor();
                let active = Arc::clone(&active_jobs);
                Arc::new(move || {
                    let snapshot=eng.stt_snapshot(&models).expect("dedicated transcription engine");
                    let (available,cap)=(snapshot.available_models,snapshot.capabilities);
                    let cap = cap.map(|c| c.bind_heartbeat(
                        1u32.saturating_sub(active.load(Ordering::Relaxed)),
                        &encryption_public_key, signature.as_deref(), key_version_opt));
                    serde_json::json!({"type":"heartbeat", "current_load":current_load,
                        "available_models":available, "capabilities":crate::orchestrator::stt_capability_wire(cap),
                        "encryption_public_key":encryption_public_key,
                        "encryption_public_key_signature":signature, "key_version":key_version_opt,
                        "max_concurrent_jobs":1})
                }) as Arc<dyn Fn() -> serde_json::Value + Send + Sync>
            });
        let tts_heartbeat: Option<Arc<dyn Fn() -> serde_json::Value + Send + Sync>> =
            engine.as_ref().filter(|e| e.mode_label() == "tts-worker").map(|eng| {
                let eng = eng.clone();
                let models = models.clone();
                let encryption_public_key = node_enc_pubkey.clone();
                let signature = keybind_sig.clone();
                let current_load = rc.load_factor();
                let active = Arc::clone(&active_jobs);
                Arc::new(move || {
                    let snapshot=eng.tts_snapshot(&models).expect("dedicated speech engine");
                    let (available,cap)=(snapshot.available_models,snapshot.capabilities);
                    let cap = cap.map(|c| c.bind_heartbeat(
                        1u32.saturating_sub(active.load(Ordering::Relaxed)),
                        &encryption_public_key, signature.as_deref(), key_version_opt));
                    serde_json::json!({"type":"heartbeat", "current_load":current_load,
                        "available_models":available, "capabilities":crate::orchestrator::tts_capability_wire(cap),
                        "encryption_public_key":encryption_public_key,
                        "encryption_public_key_signature":signature, "key_version":key_version_opt,
                        "max_concurrent_jobs":1})
                }) as Arc<dyn Fn() -> serde_json::Value + Send + Sync>
            });
        let image_heartbeat = engine.as_ref().and_then(|eng| {
            crate::video_job::media_ws_heartbeat(
                eng,
                models.clone(),
                node_enc_pubkey.clone(),
                keybind_sig.clone(),
                key_version_opt,
                rc.load_factor(),
                Arc::clone(&active_jobs),
            )
        });
        tokio::spawn(async move {
            crate::ws::run(
                base,
                node_id,
                client_ws,
                st,
                stt_heartbeat
                    .or(tts_heartbeat)
                    .or(image_heartbeat)
                    .or(embedding_heartbeat),
                move |job| {
                    maybe_spawn_job(
                        job,
                        Arc::clone(&client_job),
                        engine_ws.clone(),
                        systemone_ws.clone(),
                        secret,
                        se,
                        Arc::clone(&aj),
                        Arc::clone(&inf),
                        Arc::clone(&sj),
                        mj,
                        Arc::clone(&la),
                        Arc::clone(&co),
                        Arc::clone(&eh),
                        Arc::clone(&tm),
                    );
                },
                move |new_tok, _exp| {
                    client_tok.update_auth_token(new_tok.clone());
                    let mut updated = cfg_tok.clone();
                    updated.auth_token = new_tok;
                    if let Err(e) = config::save_config(&config_dir_buf, &updated) {
                        tracing::error!("Failed to save WS-rotated token: {e}");
                    } else {
                        tracing::info!("Auth token rotated over WS");
                    }
                },
            )
            .await;
        });
    }

    // Liveness-gated advertising: only advertise the model while llama-server actually
    // answers /health. If the engine has crashed/OOM'd mid-run (e.g. a 14B model on a
    // too-small box) we stop advertising after 2 consecutive failed probes, so the
    // orchestrator routes elsewhere instead of dispatching jobs this node would ghost.
    // A single transient blip is tolerated, and advertising resumes automatically the
    // moment /health is OK again (self-healing on operator restart or engine recovery).
    // Auto-restart supervision: when the engine has been unhealthy for 2+ checks we
    // KILL + RELAUNCH llama-server (instead of waiting for the operator). Bounded by a
    // restart cap so a model that can't run on this box (e.g. a 14B OOM-loop) doesn't
    // thrash forever — after the cap we stay unadvertised until a manual fix/recovery.
    // The counter resets the moment the engine is healthy again, so transient crashes
    // get unlimited future restarts. This is what lets a dead node self-heal.
    const MAX_ENGINE_RESTARTS: u32 = 5;
    let mut unhealthy_streak: u32 = 0;
    let mut restart_attempts: u32 = 0;
    // #159 inference-progress watchdog. `wedge_ms` (set above per model size) is always
    // LONGER than the orchestrator's stuck-job SLA for this model, so a legitimately slow
    // inference is never mistaken for a wedge — only a truly hung slot trips it.
    const MAX_WEDGE_RESTARTS: u32 = 3; // restart up to this many times, THEN abort the process
    let mut wedge_restarts: u32 = 0;
    let mut last_completions: u64 = 0;

    // Empty-completion self-heal (the fast-empty zombie: /health OK but 0-token replies). Unlike
    // /health + wedge, this trip has its OWN budget + cooldown because those reset on /health OK
    // (a zombie passes /health), so reusing them would leave the empty-loop effectively uncapped.
    // Default ON; operators can disable with SGL_EMPTY_RESTART=0. Canary-confirmed before any
    // restart, so it can't be weaponized by crafted client requests.
    const EMPTY_TRIP_THRESHOLD: u32 = 3; // consecutive empty completions before we investigate
    const MAX_EMPTY_RESTARTS: u32 = 5; // cap on empty-triggered restarts within the window below
    const EMPTY_RESTART_MIN_INTERVAL_MS: u64 = 600_000; // >=10 min between empty restarts
    const EMPTY_RESTART_BUDGET_WINDOW_MS: u64 = 3_600_000; // restarts older than 1h don't count
                                                           // Max time to stay parked on ONLY-inconclusive probes before releasing to real traffic. Bounds
                                                           // the alive-but-canary-slow case (which /health can't restart) so the node can't go dark forever.
    const MAX_QUARANTINE_MS: u64 = 300_000; // 5 min
    let empty_restart_enabled = std::env::var("SGL_EMPTY_RESTART")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    // Persisted relaunch budget for a fatal in-process backend error (see FatalBackendBudget).
    let mut fatal_budget = FatalBackendBudget::load(config_dir);
    // Last fatal-backend action logged, so a parked node logs on change (and periodically), not
    // on every heartbeat.
    let mut last_fatal_action: Option<FatalBackendAction> = None;

    // #231: advertise the node's modality once (static per engine). An embedding node reports
    // kind="embedding" + its native dim so the orchestrator routes embeddings vs chat correctly
    // and can surface embeddings separately in /v1/models. Chat nodes send neither (byte-identical).
    let embed_dim: Option<u32> = engine.as_ref().and_then(|e| e.embedding_dim());
    let node_kind: Option<&str> = if systemone_sidecar.is_some() {
        Some("systemone")
    } else if let Some(kind) = engine
        .as_ref()
        .and_then(|e| crate::video_job::dedicated_kind(e.mode_label()))
    {
        Some(kind)
    } else if embed_dim.is_some() {
        Some("embedding")
    } else {
        None
    };
    // Vision (multimodal): advertise `vision: true` only when actually serving an mmproj model
    // (chat/embedding nodes omit it) so the orchestrator routes image requests only here.
    let node_vision: Option<bool> =
        engine
            .as_ref()
            .and_then(|e| if e.is_vision() { Some(true) } else { None });
    // Confidentiality signal, reported from the engine that is ACTUALLY running rather than
    // from the requested mode — a vision model silently forces the server engine below, so a
    // node can be inprocess for text and server for vision. None only before the engine
    // exists; the orchestrator must treat an ABSENT value as unknown, never as safe.
    let node_engine: Option<&str> = engine.as_ref().map(|e| e.mode_label());
    // Tool capability comes from the ENGINE, not from a guess about the engine kind: the
    // server engine always can, the in-process engine only when the loaded model's template
    // can express a call. Advertising it wrongly either starves the node of tool traffic or
    // routes it jobs that fail.
    let node_tools_capable = engine.as_ref().map(|e| e.supports_tools()).unwrap_or(false);

    loop {
        // ── #159 inference-progress watchdog ──────────────────────────────
        // The /health restart below only fires when llama-server stops answering /health.
        // But a slot can WEDGE while /health still passes — the job hangs, no tokens, no
        // completion (seen live with qwen-7b). Detect it independently: if we are busy
        // (active_jobs>0) yet nothing has started or finished for WEDGE_MS, the engine is
        // stuck → kill+relaunch llama-server to free the slot and abandon the hung job (the
        // orchestrator's stuck-reaper terminalizes it; it never completed so it is never
        // billed). Backstop: if the wedge survives MAX_WEDGE_RESTARTS with no real
        // completion in between, abort the process for a clean OS relaunch (anti-zombie).
        {
            let done = completions.load(Ordering::Relaxed);
            if done > last_completions {
                last_completions = done;
                wedge_restarts = 0; // real progress happened → reset the backstop
            }
            if let Some(ref eng) = engine {
                let busy = active_jobs.load(Ordering::Relaxed) > 0;
                let idle_ms = now_ms().saturating_sub(last_activity.load(Ordering::Relaxed));
                if busy && idle_ms > wedge_ms {
                    wedge_restarts += 1;
                    tracing::error!(
                        "inference WEDGED: busy {}s with no progress — restarting engine (wedge {wedge_restarts}/{MAX_WEDGE_RESTARTS})",
                        idle_ms / 1000
                    );
                    if wedge_restarts > MAX_WEDGE_RESTARTS {
                        tracing::error!("engine still wedged after {MAX_WEDGE_RESTARTS} restarts — aborting for a clean OS relaunch");
                        std::process::abort();
                    }
                    let _ = eng.restart().await;
                    // Abandon the hung job(s): drop them from inflight and release EXACTLY that
                    // many slots (saturating). Their tasks are still awaiting the now-killed
                    // llama-server; when they error out they'll find their id already gone and
                    // skip their own decrement (see maybe_spawn_job) — so no double-release and
                    // no underflow. The orchestrator's stuck-reaper terminalizes the jobs; they
                    // never completed, so they're never billed.
                    let abandoned = {
                        let mut g = inflight.lock().unwrap();
                        let n = g.len() as u32;
                        g.clear();
                        n
                    };
                    if abandoned > 0 {
                        let _ = active_jobs.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |c| {
                            Some(c.saturating_sub(abandoned))
                        });
                    }
                    last_activity.store(now_ms(), Ordering::Relaxed);
                }
            }
        }

        // ── empty-completion self-heal (canary-confirmed, sticky quarantine) ──
        // The wedge watchdog above only catches busy+no-progress; the /health path only catches a
        // dead server. A live server that returns FAST empty replies passes both, keeps advertising,
        // and serves empties — the observed zombie. On EMPTY_TRIP_THRESHOLD consecutive empties we
        // QUARANTINE (de-advertise + refuse new jobs) and CANARY-CONFIRM with our own probe; only a
        // confirmed FAST-EMPTY canary restarts the engine (cause-scoped: no Vulkan→CPU swap). This
        // turns an attacker/user-controllable signal into node-controlled ground truth. Quarantine
        // is STICKY: a canary-confirmed-dead engine stays parked (never resumes serving empties)
        // until a canary produces real output — even after the restart budget is exhausted. Budget +
        // cooldown are dedicated (the crash/wedge budgets reset on /health OK → no cap here) and
        // PERSISTED (an in-process abort() would otherwise reset them and abort-loop forever).
        if empty_restart_enabled {
            if let Some(ref eng) = engine {
                // Enter when a fresh streak trips OR we're already quarantined (sticky re-check).
                let tripped = empty_health.take_trip(EMPTY_TRIP_THRESHOLD);
                if tripped || empty_health.is_quarantined() {
                    let now = now_ms();
                    // Park immediately: de-advertise AND make maybe_spawn_job refuse work while we
                    // probe (≤20s), so no request hits a suspect engine during the window. Stamps
                    // the park-start time on first entry (for the max-age escape below).
                    empty_health.enter_quarantine(now);
                    match run_canary(eng).await {
                        CanaryOutcome::Empty => {
                            let prior = empty_health
                                .effective_restarts(now, EMPTY_RESTART_BUDGET_WINDOW_MS);
                            let since = now.saturating_sub(empty_health.last_restart_ms());
                            if prior >= MAX_EMPTY_RESTARTS {
                                // Budget exhausted for this window: the engine is confirmed dead but
                                // restarting isn't fixing it. STAY PARKED (quarantined) — do NOT resume
                                // serving empties — until it recovers on its own or an operator acts.
                                tracing::error!(
                                    "empty-completion engine still dead after {MAX_EMPTY_RESTARTS} restarts this window — staying PARKED (de-advertised); needs operator attention"
                                );
                            } else if prior > 0 && since < EMPTY_RESTART_MIN_INTERVAL_MS {
                                // Confirmed dead but within cooldown: stay parked, don't thrash-restart.
                                tracing::warn!(
                                    "empty-completion engine still dead but within {}s cooldown — staying parked this cycle",
                                    EMPTY_RESTART_MIN_INTERVAL_MS / 1000
                                );
                            } else {
                                tracing::error!(
                                    "canary confirms engine produces nothing — restarting (empty-cause, no variant swap)"
                                );
                                // Persist the restart BEFORE restarting: an in-process restart is abort(),
                                // which never returns, so the budget must already be on disk.
                                empty_health.note_restart(now);
                                let _ = eng.restart_empty().await;
                                // Reuse the wedge path's cleanup EXACTLY: abandon inflight jobs and
                                // release exactly that many slots (saturating). Their tasks error out
                                // against the killed server and skip their own decrement (id already
                                // gone), so no double-release/underflow; the orchestrator reaps them
                                // (never completed → never billed). Stay quarantined — next cycle's
                                // canary confirms recovery before we re-advertise.
                                let abandoned = {
                                    let mut g = inflight.lock().unwrap();
                                    let n = g.len() as u32;
                                    g.clear();
                                    n
                                };
                                if abandoned > 0 {
                                    let _ = active_jobs.fetch_update(
                                        Ordering::SeqCst,
                                        Ordering::SeqCst,
                                        |c| Some(c.saturating_sub(abandoned)),
                                    );
                                }
                                last_activity.store(now_ms(), Ordering::Relaxed);
                            }
                        }
                        CanaryOutcome::NonEmpty => {
                            // Proven healthy → the empties were request-shaped (or transient), not a
                            // fault. Clear quarantine and resume advertising.
                            tracing::info!(
                                "empty-completion canary produced output — engine healthy; clearing quarantine"
                            );
                            empty_health.clear_quarantine();
                        }
                        CanaryOutcome::Inconclusive => {
                            // Busy/hung/transient — neither proven dead nor proven recovered. Do NOT
                            // restart. Normally stay quarantined and re-probe next cycle (parking
                            // sheds new load, so the next canary usually gets through), and a truly
                            // DEAD engine is meanwhile caught by the /health auto-restart which now
                            // always runs. But if we've been parked on ONLY inconclusive probes past
                            // MAX_QUARANTINE_MS (an alive-but-canary-slow engine /health won't
                            // restart), release so real traffic re-tests it instead of going dark.
                            let parked_ms = now.saturating_sub(empty_health.quarantined_since());
                            if parked_ms > MAX_QUARANTINE_MS {
                                tracing::warn!(
                                    "empty-completion quarantine exceeded {}s on inconclusive probes — releasing to let real traffic re-test",
                                    MAX_QUARANTINE_MS / 1000
                                );
                                empty_health.clear_quarantine();
                            } else {
                                tracing::warn!(
                                    "empty-completion canary inconclusive — staying quarantined, re-probing next cycle"
                                );
                            }
                        }
                    }
                }
            }
        }
        let empty_quarantined = empty_health.is_quarantined();

        // Snapshot the jobs we're actually running right now (#119) so the orchestrator can
        // clear any ghost slots. Always sent (even empty) so an idle node frees its slots.
        let active_job_ids: Vec<String> = inflight.lock().unwrap().iter().cloned().collect();

        // /health supervision ALWAYS runs — even while empty-quarantined — so a quarantined engine
        // that then dies outright is still caught by the /health auto-restart (the empty-canary
        // returns Inconclusive on a dead engine and won't restart it, and the wedge watchdog can't
        // fire because quarantine refuses new jobs → never busy). Quarantine only SUPPRESSES the
        // advertisement afterward; it must not disable the crash self-heal.
        let health_advertised: Vec<String> = if let Some(ref eng) = engine {
            if eng.is_healthy().await {
                if unhealthy_streak > 0 {
                    tracing::info!("llama-server healthy again — resuming model advertisement");
                }
                unhealthy_streak = 0;
                restart_attempts = 0; // healthy → future crashes get a fresh restart budget
                models.clone()
            } else {
                unhealthy_streak += 1;
                if eng.backend_failed() {
                    // Fatal backend error (llama.cpp decode -3): the in-process GPU backend is in
                    // a sticky error state and every job would fail. Unlike a crash this is
                    // definitive, so stop advertising NOW (no one-blip tolerance). Relaunch once
                    // the failing job has had time to report, under a PERSISTED budget: the
                    // relaunch is abort(), which would reset the in-memory restart_attempts cap.
                    let now = now_ms();
                    let prior = fatal_budget.effective_restarts(now, FATAL_BACKEND_WINDOW_MS);
                    let since = now.saturating_sub(fatal_budget.last_restart_ms);
                    let in_flight = active_jobs.load(Ordering::Relaxed) > 0;
                    let action = fatal_backend_action(unhealthy_streak, in_flight, prior, since);
                    let loud = last_fatal_action.as_ref() != Some(&action)
                        || unhealthy_streak.is_multiple_of(60);
                    match action {
                        FatalBackendAction::Settle if loud => tracing::error!(
                            "inference backend failed (fatal decode error) — model de-advertised; relaunch (budget permitting) after the failed job reports"
                        ),
                        FatalBackendAction::Cooldown if loud => tracing::warn!(
                            "inference backend failed again within {}s of the last relaunch — staying de-advertised until then",
                            FATAL_BACKEND_MIN_INTERVAL_MS / 1000
                        ),
                        FatalBackendAction::Parked if loud => tracing::error!(
                            "inference backend still failing after {FATAL_BACKEND_MAX_RESTARTS} relaunches this hour — staying de-advertised; needs operator attention (GPU memory? try a smaller model or context)"
                        ),
                        FatalBackendAction::Settle
                        | FatalBackendAction::Cooldown
                        | FatalBackendAction::Parked => {}
                        FatalBackendAction::Relaunch => {
                            tracing::error!(
                                "inference backend failed — relaunching for a fresh GPU backend (relaunch {}/{FATAL_BACKEND_MAX_RESTARTS} this hour)",
                                prior + 1
                            );
                            // Persist BEFORE restart(): in-process restart is abort(), no return.
                            fatal_budget.note_restart(now);
                            if let Err(e) = eng.restart().await {
                                tracing::error!("engine restart failed: {e}");
                            }
                        }
                    }
                    last_fatal_action = Some(action);
                    Vec::new()
                } else if unhealthy_streak >= 2 {
                    // Engine is down: stop advertising (grid routes elsewhere) AND try to
                    // self-heal by relaunching llama-server, up to the cap.
                    if restart_attempts < MAX_ENGINE_RESTARTS {
                        restart_attempts += 1;
                        tracing::warn!(
                            "llama-server not responding ({unhealthy_streak} checks) — auto-restarting engine (attempt {restart_attempts}/{MAX_ENGINE_RESTARTS})"
                        );
                        match eng.restart().await {
                            Ok(()) => {
                                tracing::info!("engine restarted; re-verifying health next cycle")
                            }
                            Err(e) => tracing::error!("engine restart failed: {e}"),
                        }
                    } else {
                        tracing::error!(
                            "llama-server still down after {MAX_ENGINE_RESTARTS} restarts — staying unadvertised (likely the model can't run on this box; pick a smaller model)"
                        );
                    }
                    Vec::new()
                } else if crate::video_job::is_dedicated_worker(eng.mode_label()) {
                    Vec::new() // dedicated worker readiness has no transient grace period
                } else {
                    models.clone() // tolerate one transient blip before pulling the model
                }
            }
        } else {
            models.clone()
        };
        // Empty-suspect (canary running, just restarted, or parked): advertise nothing so the
        // orchestrator routes elsewhere. A zombie passes /health, so this is independent of it —
        // but the health supervision above still ran, so a dead quarantined engine self-heals.
        let embedding_snapshot = engine.as_ref().and_then(|e| e.embedding_snapshot(&models));
        let embedding_capabilities = embedding_snapshot
            .as_ref()
            .and_then(|s| s.capabilities.clone());
        let stt_snapshot = engine.as_ref().and_then(|e| e.stt_snapshot(&models));
        let stt_capabilities = stt_snapshot
            .as_ref()
            .and_then(|s| s.capabilities.clone())
            .map(|c| {
                c.bind_heartbeat(
                    1u32.saturating_sub(active_jobs.load(Ordering::Relaxed)),
                    &node_enc_pubkey,
                    keybind_sig.as_deref(),
                    key_version_opt,
                )
            });
        let tts_snapshot = engine.as_ref().and_then(|e| e.tts_snapshot(&models));
        let tts_capabilities = tts_snapshot
            .as_ref()
            .and_then(|s| s.capabilities.clone())
            .map(|c| {
                c.bind_heartbeat(
                    1u32.saturating_sub(active_jobs.load(Ordering::Relaxed)),
                    &node_enc_pubkey,
                    keybind_sig.as_deref(),
                    key_version_opt,
                )
            });
        let image_snapshot = engine.as_ref().and_then(|e| e.image_snapshot(&models));
        let image_capabilities = image_snapshot
            .as_ref()
            .and_then(|s| s.capabilities.clone())
            .map(|c| {
                c.bind_heartbeat(
                    1u32.saturating_sub(active_jobs.load(Ordering::Relaxed)),
                    &node_enc_pubkey,
                    keybind_sig.as_deref(),
                    key_version_opt,
                )
            });
        let video_parts =
            crate::video_job::rest_snapshot(engine.as_ref(), &models, active_jobs.as_ref());
        let advertised: Vec<String> = if let Some(snapshot) = embedding_snapshot {
            snapshot.available_models
        } else if let Some(snapshot) = stt_snapshot {
            snapshot.available_models
        } else if let Some(snapshot) = tts_snapshot {
            snapshot.available_models
        } else if let Some(snapshot) = image_snapshot {
            snapshot.available_models
        } else if let Some((available, _)) = &video_parts {
            available.clone()
        } else if empty_quarantined {
            Vec::new()
        } else {
            health_advertised
        };
        let mut heartbeat_telemetry = telemetry.snapshot(crate::telemetry::SnapshotInputs {
            has_sidecar: systemone_sidecar.is_some(),
            accelerator: engine
                .as_ref()
                .map(|e| e.accelerator_hint(active_gpu_layers)),
            has_engine: engine.is_some(),
            unhealthy_streak,
            quarantined: empty_quarantined,
            models: &models,
            slots_busy: active_jobs.load(Ordering::Relaxed),
            slots_total: effective_slots,
        });

        if let (Some(t), Some(runtime)) = (
            &mut heartbeat_telemetry,
            node_engine.and_then(crate::video_job::worker_runtime),
        ) {
            t.runtime = runtime;
        }

        match client
            .heartbeat(
                &cfg.node_id,
                &advertised,
                rc.load_factor(),
                Some(&node_enc_pubkey),
                keybind_sig.as_deref(),
                key_version_opt,
                rc.streaming_enabled,
                rc.context_size,
                active_job_ids,
                binary_hash.clone(),
                effective_slots,
                node_kind,
                embed_dim,
                node_vision,
                node_engine,
                node_tools_capable,
                heartbeat_telemetry,
                embedding_capabilities,
                stt_capabilities,
                tts_capabilities,
                image_capabilities,
                video_parts.and_then(|(_, cap)| cap),
                se_identity.as_ref(),
            )
            .await
        {
            Ok(resp) => {
                tracing::debug!("Heartbeat OK — status: {}", resp.status);

                // Handle token rotation
                if let Some(new_token) = &resp.new_auth_token {
                    tracing::info!("Auth token rotated by orchestrator, saving new token...");
                    let mut updated_cfg = cfg.clone();
                    updated_cfg.auth_token = new_token.clone();
                    if let Err(e) = config::save_config(config_dir, &updated_cfg) {
                        tracing::error!("Failed to save rotated token: {e}");
                    } else {
                        client.update_auth_token(new_token.clone());
                        tracing::info!(
                            "New token saved (expires: {})",
                            resp.token_expires_at.as_deref().unwrap_or("unknown")
                        );
                    }
                }

                // Process jobs concurrently (REST fallback path; de-duped against
                // anything already picked up via WS push).
                for job in resp.pending_jobs {
                    maybe_spawn_job(
                        job,
                        Arc::clone(&client),
                        engine.clone(),
                        systemone_sidecar.clone(),
                        node_secret,
                        rc.streaming_enabled,
                        Arc::clone(&active_jobs),
                        Arc::clone(&inflight),
                        Arc::clone(&seen_jobs),
                        effective_slots,
                        Arc::clone(&last_activity),
                        Arc::clone(&completions),
                        Arc::clone(&empty_health),
                        Arc::clone(&telemetry),
                    );
                }
            }
            Err(e) => {
                tracing::warn!("Heartbeat failed: {e}");
            }
        }

        tokio::time::sleep(std::time::Duration::from_secs(rc.heartbeat_interval)).await;
    }
}

pub async fn status(config_dir: &Path, orchestrator_url: &str) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let keypair = NodeKeypair::load(&config::keypair_path(config_dir))?;

    println!("=== SGL Node Status ===");
    println!("Node ID:    {}", cfg.node_id);
    println!("Wallet:     {}", cfg.wallet_address);
    println!("TEE type:   {}", cfg.tee_type);
    println!("Public key: {}", keypair.public_key_bs58());
    println!("Config:     {}", config::config_path(config_dir).display());
    println!();

    let caps = tee::detect();
    tee::print_capabilities(&caps);
    println!();

    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    match client.get_node_status(&cfg.node_id).await {
        Ok(info) => {
            println!("--- Orchestrator ---");
            println!("Status:       {}", info.status);
            println!("Attested:     {}", info.attestation_verified);
            if let Some(score) = info.reputation_score {
                println!("Reputation:   {:.1}", score);
            }
            if let Some(completed) = info.jobs_completed {
                println!("Jobs done:    {completed}");
            }
            if let Some(failed) = info.jobs_failed {
                println!("Jobs failed:  {failed}");
            }
        }
        Err(e) => {
            println!("Could not reach orchestrator: {e}");
        }
    }

    Ok(())
}

/// Toggle off-grid (maintenance) mode. Off-grid removes the node from job
/// dispatch for planned downtime — no jobs are routed to it and it isn't
/// penalized for being offline. Tamper slashing is unaffected.
pub async fn set_off_grid(
    config_dir: &Path,
    orchestrator_url: &str,
    off_grid: bool,
) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    client.set_off_grid(&cfg.node_id, off_grid).await?;
    if off_grid {
        println!("🔌 Node is now OFF-GRID (maintenance).");
        println!("   It won't receive new jobs and won't be penalized for being offline.");
        println!("   Run `sgl on-grid` when you're ready to serve again.");
    } else {
        println!("✅ Node is back ON-GRID — eligible to receive jobs again.");
    }
    Ok(())
}

/// Show this node's per-model pricing (custom vs platform suggested, + the band).
pub async fn show_prices(
    config_dir: &Path,
    orchestrator_url: &str,
    json: bool,
) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    if json {
        let raw = client.get_media_prices(&cfg.node_id).await?;
        println!("{raw}");
        return Ok(());
    }
    let data = client.get_prices(&cfg.node_id).await?;
    let prices = data
        .get("prices")
        .and_then(|p| p.as_array())
        .cloned()
        .unwrap_or_default();
    if prices.is_empty() {
        println!("This node isn't serving any models yet.");
        print_media_prices(&client, &cfg.node_id).await;
        return Ok(());
    }
    println!("Per-model pricing (USD per 1M tokens):\n");
    for p in prices {
        let model = p.get("model").and_then(|m| m.as_str()).unwrap_or("?");
        let eff = p.get("effective");
        let custom = p.get("custom").map(|c| !c.is_null()).unwrap_or(false);
        let r = p.get("reference");
        let g = |v: Option<&serde_json::Value>, k: &str| {
            v.and_then(|o| o.get(k))
                .and_then(|n| n.as_f64())
                .unwrap_or(0.0)
        };
        println!(
            "  {model:<20} in ${:.6} / out ${:.6}  [{}]   (suggested in ${:.6} / out ${:.6})",
            g(eff, "inputPerM"),
            g(eff, "outputPerM"),
            if custom { "custom" } else { "suggested" },
            g(r, "inputPerM"),
            g(r, "outputPerM"),
        );
    }
    print_media_prices(&client, &cfg.node_id).await;
    Ok(())
}

/// One media model row from GET media-prices (only what the CLI prints).
#[derive(Debug, PartialEq)]
struct MediaPriceRow {
    model: String,
    kind: String,
    enabled: bool,
    mult_ppm: i64,
    custom: bool,
    reference_micro: Option<i64>,
    price_micro: Option<i64>,
}

/// Parse the media-prices GET body; malformed entries are skipped.
fn parse_media_prices(data: &serde_json::Value) -> Vec<MediaPriceRow> {
    let micro = |v: Option<&serde_json::Value>| -> Option<i64> {
        let ex = v?.get("examples")?.as_array()?;
        let hit = ex
            .iter()
            .find(|e| e.get("label").and_then(|l| l.as_str()) == Some("1024x1024"))
            .or_else(|| ex.first())?;
        hit.get("price_micro_usd")
            .or_else(|| hit.get("micro_usd"))
            .and_then(|n| n.as_i64())
    };
    data.get("prices")
        .and_then(|p| p.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|p| {
                    let model = p.get("model")?.as_str()?.to_string();
                    let eff = p.get("effective");
                    Some(MediaPriceRow {
                        model,
                        kind: p
                            .get("kind")
                            .and_then(|k| k.as_str())
                            .unwrap_or("media")
                            .to_string(),
                        enabled: p.get("enabled").and_then(|e| e.as_bool()).unwrap_or(false),
                        mult_ppm: eff
                            .and_then(|e| e.get("price_mult_ppm"))
                            .and_then(|n| n.as_i64())
                            .unwrap_or(1_000_000),
                        custom: p.get("custom").map(|c| !c.is_null()).unwrap_or(false),
                        reference_micro: micro(p.get("reference")),
                        price_micro: micro(eff),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Convert a human multiplier (0.5 to 2.0) to parts per million, bounds-checked.
fn multiplier_to_ppm(multiplier: f64) -> Result<i64, String> {
    if !multiplier.is_finite() {
        return Err("Multiplier must be a number between 0.5 and 2.0.".to_string());
    }
    let ppm = (multiplier * 1_000_000.0).round() as i64;
    if !(500_000..=2_000_000).contains(&ppm) {
        return Err(format!(
            "Multiplier {multiplier} is outside the allowed range of 0.5 to 2.0."
        ));
    }
    Ok(ppm)
}

fn fmt_micro_usd(micro: Option<i64>) -> String {
    match micro {
        Some(m) => format!("${:.4}", m as f64 / 1_000_000.0),
        None => "n/a".to_string(),
    }
}

/// Print the media section of `sgl price show`. Never fails the command.
async fn print_media_prices(client: &OrchestratorClient, node_id: &str) {
    let Ok(data) = client.get_media_prices(node_id).await else {
        return;
    };
    let rows = parse_media_prices(&data);
    if rows.is_empty() {
        return;
    }
    println!("\nMedia models (image: price per 1024x1024; video: price per example clip):\n");
    for r in rows {
        println!(
            "  {:<20} {:<6} reference {}   yours x{:.2} = {}  [{}]{}",
            r.model,
            r.kind,
            fmt_micro_usd(r.reference_micro),
            r.mult_ppm as f64 / 1_000_000.0,
            fmt_micro_usd(r.price_micro),
            if r.custom { "custom" } else { "suggested" },
            if r.enabled {
                ""
            } else {
                "   (provider prices are not enabled yet)"
            },
        );
    }
}

/// Set a media model's price multiplier (0.5 to 2.0 on the reference price).
pub async fn set_media_price(
    config_dir: &Path,
    orchestrator_url: &str,
    model: &str,
    multiplier: f64,
) -> Result<(), String> {
    let ppm = multiplier_to_ppm(multiplier)?;
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    let resp = client
        .post_media_price(&cfg.node_id, model, Some(ppm))
        .await?;
    let price = parse_post_example(&resp);
    println!(
        "✅ Price set for {model}: x{:.2}, example now {}. You keep 80% ({}).",
        ppm as f64 / 1_000_000.0,
        fmt_micro_usd(price),
        fmt_micro_usd(price.map(|p| p * 4 / 5)),
    );
    Ok(())
}

/// The 1024x1024 (else first) `price_micro_usd` from a POST response.
fn parse_post_example(resp: &serde_json::Value) -> Option<i64> {
    let ex = resp.get("examples")?.as_array()?;
    let hit = ex
        .iter()
        .find(|e| e.get("label").and_then(|l| l.as_str()) == Some("1024x1024"))
        .or_else(|| ex.first())?;
    hit.get("price_micro_usd").and_then(|n| n.as_i64())
}

/// Set a custom per-token price for a model (USD per 1M tokens). Band-enforced server-side.
pub async fn set_price(
    config_dir: &Path,
    orchestrator_url: &str,
    model: &str,
    input_per_m: f64,
    output_per_m: f64,
) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    client
        .set_price(&cfg.node_id, model, input_per_m, output_per_m)
        .await?;
    println!("✅ Price set for {model}: in ${input_per_m}/1M · out ${output_per_m}/1M. You earn 80% of what you charge.");
    Ok(())
}

/// Reset a model's price back to the platform suggested rate.
pub async fn reset_price(
    config_dir: &Path,
    orchestrator_url: &str,
    model: &str,
) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    // A model the media-prices route lists is a media model; anything else (or a
    // failed lookup) takes the original chat reset.
    let is_media = match client.get_media_prices(&cfg.node_id).await {
        Ok(d) => parse_media_prices(&d).iter().any(|r| r.model == model),
        Err(_) => false,
    };
    if is_media {
        client.post_media_price(&cfg.node_id, model, None).await?;
    } else {
        client.reset_price(&cfg.node_id, model).await?;
    }
    println!("✅ {model} reset to the platform suggested price.");
    Ok(())
}

pub async fn attest(config_dir: &Path, orchestrator_url: &str) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let keypair = NodeKeypair::load(&config::keypair_path(config_dir))?;

    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));

    tracing::info!("Requesting attestation challenge...");
    let challenge = client.request_challenge(&cfg.node_id).await?;
    let expiry_owned;
    let expiry = match challenge.expires_at.as_deref() {
        Some(at) => at,
        None => {
            expiry_owned = challenge
                .expires_in_seconds
                .map(|s| format!("{s}s"))
                .unwrap_or_else(|| "unknown".to_string());
            &expiry_owned
        }
    };
    tracing::info!("Challenge received (expires: {expiry})");

    // Build the hardware report (TEE type, SIP status, binary self-hash). The
    // orchestrator gates on SIP + binary-hash allowlist before activating.
    let report = crate::tee::generate_attestation_report();
    let report_hash = report.report_hash.clone();
    tracing::info!(
        "Hardware report: sip_enabled={}, binary_hash={}…",
        report.sip_enabled,
        &report.binary_hash[..report.binary_hash.len().min(12)]
    );

    // Sign the plain challenge (proves key ownership). The hardware report is
    // delivered over the authenticated node session and gated server-side.
    let _ = report_hash;
    let signature = keypair.sign_message(challenge.challenge.as_bytes());
    tracing::info!("Challenge signed, submitting with hardware report...");

    // Derive the node's X25519 encryption key (for E2E-encrypted prompts) from
    // the same ed25519 seed and publish it during attestation.
    let enc_keypair =
        crate::encryption::EncryptionKeypair::from_ed25519_seed(&keypair.signing_key.to_bytes());
    let encryption_public_key = enc_keypair.public_key_bs58();
    tracing::info!("Publishing X25519 encryption key: {encryption_public_key}");

    let report_json = serde_json::to_value(&report).ok();
    let result = client
        .verify_attestation(
            &cfg.node_id,
            &signature,
            Some(encryption_public_key),
            report_json,
        )
        .await?;

    if result.verified {
        println!("✅ Attestation verified — node status: {}", result.status);
    } else {
        return Err("Attestation verification failed".to_string());
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn process_job(
    client: &OrchestratorClient,
    engine: &Option<Arc<InferenceEngine>>,
    systemone_sidecar_url: Option<Arc<String>>,
    job: &PendingJob,
    node_secret: &[u8; 32],
    streaming_enabled: bool,
    empty_health: &EmptyHealth,
    telemetry: &crate::telemetry::Telemetry,
) {
    tracing::info!("Processing job {} (type: {})", job.id, job.job_type);
    if job.job_type == "image" {
        return crate::image_job::process(client, engine, job, node_secret, telemetry).await;
    }
    if job.job_type == "video" {
        return crate::video_job::process(client, engine, job, node_secret, telemetry).await;
    }

    let transcription_reservation = if job.job_type == "transcription" {
        if job.model.as_deref().and_then(crate::stt::model_by_id).is_none() {
            let _ = client
                .fail_job(&job.id, "transcription_input_invalid")
                .await;
            return;
        }
        match job
            .input_payload
            .as_ref()
            .ok_or_else(|| "missing transcription dispatch".to_string())
            .and_then(crate::stt::ReservationBinding::parse_dispatch)
        {
            Ok(binding) => Some(binding),
            Err(_) => {
                let _ = client
                    .fail_job(&job.id, "transcription_input_invalid")
                    .await;
                return;
            }
        }
    } else {
        None
    };
    let speech_reservation = if job.job_type == "speech" {
        let binding = job
            .model
            .as_deref()
            .and_then(crate::tts::model_by_id)
            .is_some()
            .then_some(job.input_payload.as_ref())
            .flatten()
            .ok_or_else(|| "missing speech dispatch".to_string())
            .and_then(crate::tts::ReservationBinding::parse_dispatch);
        match binding {
            Ok(binding) => Some(binding),
            Err(_) => {
                let _ = client.fail_job(&job.id, "speech_input_invalid").await;
                return;
            }
        }
    } else {
        None
    };

    // If the prompt is sealed (E2E), decrypt it with the node's X25519 key and
    // remember the caller's response key so we can seal the reply back.
    let mut response_pubkey: Option<[u8; 32]> = None;
    // E2E v3 only: the caller's ML-KEM-768 reply key. The reply is sealed in the version
    // the caller used, never lower.
    let mut response_kem: Option<Vec<u8>> = None;
    let mut enc_version = crate::encryption::EncVersion::V1;
    let mut effective_job = job.clone();
    if let Some(payload) = &job.input_payload {
        match crate::encryption::unseal_input_full(payload, node_secret) {
            Ok(u) => {
                response_pubkey = u.response_pub;
                response_kem = u.response_kem;
                enc_version = u.version;
                if u.response_pub.is_some() {
                    effective_job.input_payload = Some(u.inner);
                }
            }
            Err(e) => {
                tracing::error!("Failed to unseal job {}: {e}", job.id);
                let _ = client
                    .fail_job(&job.id, &format!("decrypt failed: {e}"))
                    .await;
                return;
            }
        }
    }

    // Structured media must use the negotiated sealed base64 envelope, with protocol
    // authenticated inside the JSON. A relay cannot downgrade it to plaintext/base58.
    if job.job_type == "embedding"
        && job
            .model
            .as_deref()
            .map(crate::embed_catalog::is_multimodal_embedding_model)
            .unwrap_or(false)
    {
        if let Some(input) = effective_job
            .input_payload
            .as_ref()
            .and_then(|p| p.get("input"))
        {
            let parsed = crate::embedding_input::EmbeddingBatch::parse(input, true);
            if let Ok(batch) = parsed {
                if batch.modalities().iter().any(|m| *m != "text")
                    && (response_pubkey.is_none()
                        || enc_version != crate::encryption::EncVersion::V2
                        || job
                            .input_payload
                            .as_ref()
                            .and_then(|p| p.get("enc"))
                            .and_then(|e| e.get("embedding_protocol"))
                            .and_then(|v| v.as_str())
                            != Some(crate::eg2::PROTOCOL))
                {
                    let _ = client
                        .fail_job(
                            &job.id,
                            "multimodal embedding requires negotiated sealed base64 input",
                        )
                        .await;
                    return;
                }
            }
        }
    }

    // Transcription audio must use the negotiated sealed base64 envelope, with the
    // protocol authenticated inside the envelope. A relay cannot downgrade it, and
    // plaintext PCM is never accepted on this path.
    if job.job_type == "transcription"
        && (response_pubkey.is_none()
            || enc_version != crate::encryption::EncVersion::V2
            || transcription_reservation.is_none())
    {
        let _ = client
            .fail_job(&job.id, "transcription_input_invalid")
            .await;
        return;
    }

    // Speech text likewise only arrives in the negotiated sealed v2 envelope, and its result
    // is sealed back as `speech-result-v1` (JSON header line + raw m4a), not as JSON.
    if job.job_type == "speech" {
        let (Some(resp_pub), true, Some(reservation)) = (
            response_pubkey,
            enc_version == crate::encryption::EncVersion::V2,
            speech_reservation.as_ref(),
        ) else {
            let _ = client.fail_job(&job.id, "speech_input_invalid").await;
            return;
        };
        let started = std::time::Instant::now();
        let outcome = execute_speech(engine, &effective_job, reservation).await;
        let summary = outcome
            .as_ref()
            .map(|(_, usage)| usage.clone())
            .map_err(|e| e.clone());
        telemetry.record_buffered_result("speech", started.elapsed(), &summary);
        match outcome {
            Ok((plaintext, usage)) => {
                complete_sealed_bytes(client, job, node_secret, &resp_pub, &plaintext, usage).await
            }
            Err(reason) => {
                let _ = client.fail_job(&job.id, &reason).await;
            }
        }
        return;
    }

    // Streaming path requires three independent agreements, so a single party
    // can't force it:
    //   1. this node has streaming enabled locally (`streaming_enabled`)
    //   2. the orchestrator set the cleartext dispatch marker (it set up the SSE
    //      relay) — read from the ORIGINAL job payload, alongside `enc`
    //   3. the client asked for it in the AUTHENTICATED, sealed payload — read from
    //      the DECRYPTED inner payload (a relay can't flip this)
    let dispatch_stream = job
        .input_payload
        .as_ref()
        .and_then(|p| p.get("stream"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let sealed_stream = effective_job
        .input_payload
        .as_ref()
        .and_then(|p| p.get("stream"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    // E2E v3 has no stream protocol yet (the orchestrator never sets the dispatch marker
    // for v3). If a relay sets it anyway, fail closed instead of streaming under v2 keys.
    if dispatch_stream && enc_version == crate::encryption::EncVersion::V3 {
        let _ = client
            .fail_job(&job.id, "e2e v3 streaming is not supported by this node version")
            .await;
        return;
    }
    if streaming_enabled
        && dispatch_stream
        && sealed_stream
        && enc_version == crate::encryption::EncVersion::V2
        && effective_job.job_type == "inference"
    {
        if let Some(resp_pub) = response_pubkey {
            let started = std::time::Instant::now();
            let (end, output_tokens) = process_inference_stream(
                client,
                engine,
                &effective_job,
                node_secret,
                &resp_pub,
                empty_health,
            )
            .await;
            telemetry.record_stream(end, started.elapsed(), output_tokens);
            return;
        }
    }

    let started = std::time::Instant::now(); // engine time only, for telemetry
    let result = match effective_job.job_type.as_str() {
        "inference" => execute_inference(engine, &effective_job, empty_health).await,
        "embedding" => execute_embedding(engine, &effective_job).await,
        "transcription" => {
            execute_transcription(
                engine,
                &effective_job,
                transcription_reservation.as_ref().expect("checked above"),
            )
            .await
        }
        "systemone" => {
            execute_systemone(
                systemone_sidecar_url.as_deref().map(|s| s.as_str()),
                &effective_job,
            )
            .await
        }
        _ => {
            tracing::warn!("Unsupported job type: {}", effective_job.job_type);
            Err(format!("Unsupported job type: {}", effective_job.job_type))
        }
    };
    telemetry.record_buffered_result(&effective_job.job_type, started.elapsed(), &result);

    match result {
        Ok(output) => {
            if let Some(resp_pub) = response_pubkey {
                // ── E2E: seal the result to the caller's response key ──
                let result_bytes = output.to_string();
                let usage = output.get("usage").cloned();
                // Reply in the SAME version the caller used (v3 = hybrid PQ, v2 = HKDF + AAD).
                let mut kem_ciphertext: Option<Vec<u8>> = None;
                let sealed = match (enc_version, response_kem.as_deref()) {
                    (crate::encryption::EncVersion::V3, Some(resp_kem)) => {
                        crate::e2e_v3::seal_output(&resp_pub, resp_kem, result_bytes.as_bytes())
                            .map(|(s, eph, ct)| {
                                kem_ciphertext = Some(ct);
                                (s, eph)
                            })
                    }
                    (crate::encryption::EncVersion::V3, None) => {
                        Err("e2e v3 reply key missing".to_string())
                    }
                    (crate::encryption::EncVersion::V2, _) => {
                        crate::encryption::encrypt_for_recipient_v2(&resp_pub, result_bytes.as_bytes())
                    }
                    (crate::encryption::EncVersion::V1, _) => {
                        crate::encryption::encrypt_for_recipient(&resp_pub, result_bytes.as_bytes())
                    }
                };
                let algo = match enc_version {
                    crate::encryption::EncVersion::V3 => crate::e2e_v3::ALGO_V3,
                    crate::encryption::EncVersion::V2 => crate::encryption::ALGO_V2,
                    crate::encryption::EncVersion::V1 => "x25519-xchacha20poly1305",
                };
                match sealed {
                    Ok((sealed, ephemeral_pub)) => {
                        // base64 (linear-time), NOT base58 (O(n^2) big-int math): an embedding
                        // batch result is ~100KB of ciphertext, which base58 took ~13s to encode
                        // and the orchestrator another ~13s to decode — dwarfing the ~100ms
                        // compute and 503-ing large batches. `encoding` tells decoders which
                        // alphabet this envelope uses; old envelopes (no field) remain base58.
                        // The envelope signature covers the encoded string verbatim, so the
                        // orchestrator's verify (hash of the received string) is unchanged.
                        use base64::Engine as _;
                        let ciphertext_b64 =
                            base64::engine::general_purpose::STANDARD.encode(&sealed);
                        // Sign an envelope over the *public* ciphertext + job id so the
                        // orchestrator can prove which node produced this result for this
                        // job (anti-replay) without ever seeing the plaintext.
                        let env_sig = sign_sealed_result_envelope(
                            node_secret,
                            &job.job_type,
                            &job.id,
                            ciphertext_b64.as_bytes(),
                        );
                        let mut sealed_result = serde_json::json!({
                            "ciphertext": ciphertext_b64,
                            "encoding": "base64",
                            "ephemeral_public_key": bs58::encode(ephemeral_pub).into_string(),
                            "algorithm": algo,
                        });
                        if let Some(ct) = &kem_ciphertext {
                            sealed_result["kem_ciphertext"] = serde_json::Value::String(
                                base64::engine::general_purpose::STANDARD.encode(ct),
                            );
                        }
                        if let Err(e) = client
                            .complete_job_sealed(&job.id, sealed_result, usage, Some(env_sig))
                            .await
                        {
                            tracing::error!("Failed to report sealed completion: {e}");
                        } else {
                            tracing::info!("Job {} completed (E2E sealed, REST)", job.id);
                        }
                    }
                    Err(e) => {
                        tracing::error!("Failed to seal result for job {}: {e}", job.id);
                        let _ = client.fail_job(&job.id, &format!("seal failed: {e}")).await;
                    }
                }
            } else {
                let result_str = output.to_string();
                let env_sig = crate::crypto::sign_result_envelope(
                    node_secret,
                    &job.id,
                    "plain",
                    result_str.as_bytes(),
                );
                if let Err(e) = client.complete_job(&job.id, &output, Some(env_sig)).await {
                    tracing::error!("Failed to report job completion: {e}");
                } else {
                    tracing::info!("Job {} completed", job.id);
                }
            }
        }
        Err(reason) => {
            if let Err(e) = client.fail_job(&job.id, &reason).await {
                tracing::error!("Failed to report job failure: {e}");
            } else {
                tracing::warn!("Job {} failed: {reason}", job.id);
            }
        }
    }
}

/// The orchestrator verifies transcription completions in a distinct signature
/// domain. Every other buffered encrypted result keeps the existing `sealed`
/// domain for backward compatibility.
pub(crate) fn sign_sealed_result_envelope(
    node_secret: &[u8; 32],
    job_type: &str,
    job_id: &str,
    ciphertext: &[u8],
) -> String {
    let kind = match job_type {
        "transcription" => "transcription",
        "speech" => "speech",
        "image" => "image",
        "video" => "video",
        _ => "sealed",
    };
    crate::crypto::sign_result_envelope(node_secret, job_id, kind, ciphertext)
}

/// Parse + bound the inference parameters from a (decrypted) job payload. Shared
/// by the non-streaming and streaming paths so both apply identical validation.
/// Validated inference request pulled off a job payload. `messages` is kept as opaque JSON so
/// tool-calling round-trips survive verbatim (assistant `tool_calls`, `tool`-role messages,
/// null content); `tools`/`tool_choice` are forwarded to llama-server (which needs `--jinja`).
struct InferenceParams {
    messages: serde_json::Value,
    temperature: f64,
    max_tokens: i32,
    tools: Option<serde_json::Value>,
    tool_choice: Option<serde_json::Value>,
}

fn parse_inference_params(payload: Option<&serde_json::Value>) -> Result<InferenceParams, String> {
    let payload = payload.ok_or("Job has no input payload")?;

    // Forward messages opaquely (don't destructure to {role,content} — that would drop tool
    // fields on agent-loop turns). Accept a `prompt` string as a convenience shorthand.
    let messages: serde_json::Value = if let Some(msgs) = payload.get("messages") {
        if !msgs.is_array() {
            return Err("'messages' must be an array".to_string());
        }
        msgs.clone()
    } else if let Some(prompt) = payload.get("prompt").and_then(|p| p.as_str()) {
        serde_json::json!([{ "role": "user", "content": prompt }])
    } else {
        return Err("Payload must contain 'messages' array or 'prompt' string".to_string());
    };

    // Bound untrusted input before handing it to the inference server.
    const MAX_MESSAGES: usize = 256;
    const MAX_TOTAL_PROMPT_BYTES: usize = 4 * 1024 * 1024; // 4 MiB
    let msg_count = messages.as_array().map(|a| a.len()).unwrap_or(0);
    if msg_count == 0 {
        return Err("'messages' must not be empty".to_string());
    }
    if msg_count > MAX_MESSAGES {
        return Err(format!("too many messages ({msg_count} > {MAX_MESSAGES})"));
    }
    // Serialized size is a safe upper bound on the prompt bytes (incl. tool_calls / tool results).
    let total_bytes = messages.to_string().len();
    if total_bytes > MAX_TOTAL_PROMPT_BYTES {
        return Err(format!(
            "prompt too large ({total_bytes} bytes > {MAX_TOTAL_PROMPT_BYTES})"
        ));
    }

    let temperature = payload
        .get("temperature")
        .and_then(|t| t.as_f64())
        .unwrap_or(0.7)
        .clamp(0.0, 2.0);

    let max_tokens = payload
        .get("max_tokens")
        .and_then(|t| t.as_i64())
        .unwrap_or(2048)
        .clamp(1, 8192) as i32;

    // Tool-calling passthrough: forward `tools` only when it's a non-empty array (ignore junk so
    // we never confuse the chat template), and `tool_choice` only alongside it.
    let tools = payload
        .get("tools")
        .filter(|t| t.as_array().map(|a| !a.is_empty()).unwrap_or(false))
        .cloned();
    if let Some(t) = &tools {
        // Bound the tool schema independently of the prompt — an unbounded `tools` array would
        // otherwise sail past the message-size guard above and OOM the server. Tool defs are
        // small in practice; 512 KiB / 128 tools is generous.
        const MAX_TOOLS: usize = 128;
        const MAX_TOOLS_BYTES: usize = 512 * 1024;
        let n = t.as_array().map(|a| a.len()).unwrap_or(0);
        if n > MAX_TOOLS {
            return Err(format!("too many tools ({n} > {MAX_TOOLS})"));
        }
        let bytes = t.to_string().len();
        if bytes > MAX_TOOLS_BYTES {
            return Err(format!(
                "tools schema too large ({bytes} bytes > {MAX_TOOLS_BYTES})"
            ));
        }
    }
    let tool_choice = if tools.is_some() {
        payload.get("tool_choice").cloned()
    } else {
        None
    };

    Ok(InferenceParams {
        messages,
        temperature,
        max_tokens,
        tools,
        tool_choice,
    })
}

/// Fallback tool-call extraction. Some models (verified live: Qwen2.5-Coder) wrap tool calls in
/// nonstandard tags — `<function-call>`, `<function_call>`, `<xml>`, ```json fences — that
/// llama.cpp's parser doesn't recognise (it extracts only `<tool_call>`), so the call arrives as
/// TEXT in `content` and agentic clients (OpenCode/Cline) see "no tool call" and stall
/// (upstream: ggml-org/llama.cpp#12279). When tools were requested and no structured tool_calls
/// came back, scan the text for `{"name": ..., "arguments": ...}` objects whose name matches a
/// REQUESTED tool (never invent calls) and synthesize the OpenAI tool_calls array.
fn extract_text_tool_calls(
    content: &str,
    allowed: &[String],
    job_id: &str,
) -> Option<serde_json::Value> {
    if allowed.is_empty() || content.is_empty() {
        return None;
    }
    let id8 = job_id.get(..8).unwrap_or(job_id);
    let mut calls: Vec<serde_json::Value> = Vec::new();
    let mut from = 0usize;
    // Walk every '{' and try to parse a JSON value there; serde stops at the value's end, so
    // surrounding tags/fences/prose don't matter. '{' is ASCII → indices stay on char bounds.
    while let Some(rel) = content[from..].find('{') {
        let start = from + rel;
        let mut iter =
            serde_json::Deserializer::from_str(&content[start..]).into_iter::<serde_json::Value>();
        match iter.next() {
            Some(Ok(v)) => {
                let consumed = iter.byte_offset().max(1);
                let name = v.get("name").and_then(|n| n.as_str());
                let args = v.get("arguments").or_else(|| v.get("parameters"));
                if let (Some(name), Some(args)) = (name, args) {
                    if allowed.iter().any(|a| a == name) {
                        // OpenAI shape: arguments is a STRING of JSON.
                        let args_str = match args.as_str() {
                            Some(s) => s.to_string(),
                            None => args.to_string(),
                        };
                        calls.push(serde_json::json!({
                            "id": format!("call_{id8}_{}", calls.len()),
                            "type": "function",
                            "function": { "name": name, "arguments": args_str },
                        }));
                    }
                }
                from = start + consumed;
            }
            _ => {
                from = start + 1;
            }
        }
    }
    // Fallback B — XML-attribute style: `<function name="X" arguments='{...}' />`.
    // Under tool_choice:auto (no forced grammar), some Qwen-Coder builds emit the call as this
    // tag instead of a JSON `{"name":..,"arguments":..}` block, so Fallback A above misses it
    // (the only `{...}` present is the arguments value, which has no `name` key). This is what
    // OpenCode hit. Only runs when the JSON walk found nothing, and still gated to allowed names.
    if calls.is_empty() {
        let mut fpos = 0usize;
        while let Some(rel) = content[fpos..].find("<function") {
            let tstart = fpos + rel;
            let tend = content[tstart..]
                .find('>')
                .map(|e| tstart + e + 1)
                .unwrap_or(content.len());
            let tag = &content[tstart..tend];
            if let (Some(name), Some(args)) = (
                xml_attr(tag, "name"),
                xml_attr(tag, "arguments").or_else(|| xml_attr(tag, "parameters")),
            ) {
                if allowed.iter().any(|a| a == name) {
                    // arguments is a JSON string; keep verbatim if it parses, else JSON-encode it.
                    let args_str = if serde_json::from_str::<serde_json::Value>(args).is_ok() {
                        args.to_string()
                    } else {
                        serde_json::Value::String(args.to_string()).to_string()
                    };
                    calls.push(serde_json::json!({
                        "id": format!("call_{id8}_{}", calls.len()),
                        "type": "function",
                        "function": { "name": name, "arguments": args_str },
                    }));
                }
            }
            fpos = tend;
        }
    }
    if calls.is_empty() {
        None
    } else {
        Some(serde_json::Value::Array(calls))
    }
}

/// Extract an XML attribute value (`attr="..."` or `attr='...'`) from a tag slice. Returns the
/// raw inner string. Tolerant of surrounding whitespace around `=`. ASCII quotes only.
fn xml_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let mut search = 0usize;
    while let Some(rel) = tag[search..].find(attr) {
        let i = search + rel;
        let after = tag[i + attr.len()..].trim_start();
        if let Some(rest) = after.strip_prefix('=') {
            let rest = rest.trim_start();
            let q = rest.chars().next();
            if q == Some('"') || q == Some('\'') {
                let quote = q.unwrap();
                if let Some(end) = rest[1..].find(quote) {
                    return Some(&rest[1..1 + end]);
                }
            }
        }
        search = i + attr.len();
    }
    None
}

async fn execute_inference(
    engine: &Option<Arc<InferenceEngine>>,
    job: &PendingJob,
    empty_health: &EmptyHealth,
) -> Result<serde_json::Value, String> {
    let engine = engine
        .as_ref()
        .ok_or("No inference engine configured — start with --model-path")?;

    let p = parse_inference_params(job.input_payload.as_ref())?;
    // Whether THIS request should have produced output — captured before `p.messages` is moved
    // into the engine call, for the empty-completion health signal below.
    let expects_output = request_expects_output(&p.messages, p.max_tokens);
    // Names of the requested tools — kept for the fallback extractor (only synthesizes calls to
    // tools the CLIENT asked for; a hallucinated name never becomes a tool_call).
    let tool_names: Vec<String> = p
        .tools
        .as_ref()
        .and_then(|t| t.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|t| {
                    t.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default();
    let tools_requested = p.tools.is_some();

    let result = engine
        .chat_completion(
            p.messages,
            p.temperature,
            p.max_tokens,
            p.tools,
            p.tool_choice,
        )
        .await?;

    let homura_model = is_homura_model(job);
    let mut content = result.content;
    let mut tool_calls = result.tool_calls;
    let mut finish_reason = result.finish_reason;
    if homura_model {
        content = strip_homura_message_envelope(&content);
    }
    // Empty-completion health signal (non-streaming). Content-emptiness is the signal — NOT
    // completion_tokens, which some server builds omit (0 tokens with real content) and which a
    // 1-EOS-token zombie would sneak past. Exempt only a genuine tool-call turn (its content is
    // "" by design — inference.rs normalises it) and, via `expects_output`, empty-prompt /
    // max_tokens<=1. A request that merely *offers* tools but got neither content nor a tool_call
    // IS a zombie (agent clients always send tools — they must not be blanket-exempt). For HOMURA,
    // check AFTER protocol cleanup so a reply containing only `to=user<|message|><|eot|>` cannot
    // become a billed blank success.
    // An EXEMPT request (empty prompt / max_tokens<=1) is a no-op: it proves nothing about engine
    // health, so it must neither trip nor RESET the streak (else a client could indefinitely defer
    // detection by interleaving max_tokens:1 health-check probes with real traffic).
    if !expects_output {
        // exempt — leave the streak untouched
    } else if tool_calls.is_none() && content.trim().is_empty() {
        empty_health.record_empty();
        if homura_model {
            return Err(
                "Inference produced no user-visible output after HOMURA protocol cleanup"
                    .to_string(),
            );
        }
    } else {
        empty_health.record_ok();
    }
    // Tolerant fallback: model emitted the tool call as text → synthesize structured tool_calls.
    if tools_requested && tool_calls.is_none() {
        if let Some(tc) = extract_text_tool_calls(&content, &tool_names, &job.id) {
            tracing::info!(
                "job {}: extracted tool_calls from text reply (nonstandard format)",
                job.id
            );
            tool_calls = Some(tc);
            finish_reason = Some("tool_calls".to_string());
            // OpenAI semantics: a tool-call turn carries no user-facing content.
            content = String::new();
        }
    }

    let mut out = serde_json::json!({
        "content": content,
        "model": result.model,
        "usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        }
    });
    // Surface tool-calling fields only when present (keeps plain-chat replies byte-identical).
    if let Some(tc) = tool_calls {
        out["tool_calls"] = tc;
    }
    if let Some(fr) = finish_reason {
        out["finish_reason"] = serde_json::Value::String(fr);
    }
    Ok(out)
}

/// Execute an embedding job (#231). Parses the (decrypted) payload's `input` (string | string[]),
/// optional `input_type` (query/document) + `dimensions` (Matryoshka), runs the dedicated
/// embedding engine, and returns an OpenAI-compatible embeddings response. The orchestrator
/// structurally validates every vector (dim/finite/non-zero) before it bills, so a wrong shape
/// here fails the job (input-only billing → nothing charged), never a silently-wrong embedding.
async fn execute_embedding(
    engine: &Option<Arc<InferenceEngine>>,
    job: &PendingJob,
) -> Result<serde_json::Value, String> {
    {
        let engine = engine
            .as_ref()
            .ok_or("No embedding engine configured — start with an embedding --model-path")?;
        if !engine.is_embedding() {
            return Err("this node is not an embedding node".to_string());
        }
        let payload = job
            .input_payload
            .as_ref()
            .ok_or("Job has no input payload")?;

        let multimodal = job
            .model
            .as_deref()
            .map(crate::embed_catalog::is_multimodal_embedding_model)
            .unwrap_or(false);
        let inputs = crate::embedding_input::EmbeddingBatch::parse(
            payload.get("input").ok_or("missing embedding input")?,
            multimodal,
        )?;

        if multimodal {
            if let Some(value) = payload.get("input_type") {
                if !matches!(value.as_str(), Some("query" | "document" | "unspecified")) {
                    return Err("invalid multimodal embedding input_type".into());
                }
            }
        }
        let input_type = match payload.get("input_type").and_then(|v| v.as_str()) {
            Some("query") => crate::embed_catalog::InputType::Query,
            Some("document") => crate::embed_catalog::InputType::Document,
            _ => crate::embed_catalog::InputType::Unspecified,
        };
        // `dimensions` (Matryoshka): reject a present-but-invalid value rather than truncating a
        // huge JSON number via `as u32` (which would wrap, Codex #2). Absent = native dim.
        let dimensions = match payload.get("dimensions") {
            None => None,
            Some(v) => match v.as_u64().and_then(|d| u32::try_from(d).ok()) {
                Some(d) => Some(d),
                None => return Err("'dimensions' must be a positive 32-bit integer".to_string()),
            },
        };

        if multimodal {
            let out = engine
                .embed_multimodal(inputs, input_type, dimensions)
                .await?;
            let total = out.usage.total()?;
            return Ok(serde_json::json!({
                "object": "list", "model": crate::eg2::MODEL_ID,
                "data": out.vectors.iter().enumerate().map(|(i, v)| serde_json::json!({"object":"embedding", "index":i, "embedding":v})).collect::<Vec<_>>(),
                "usage": {"prompt_tokens":total, "total_tokens":total, "breakdown":out.usage},
                "processor_revision": crate::eg2::MLX_VLM_REVISION,
                "embedding_protocol": crate::eg2::PROTOCOL,
            }));
        }
        let out = engine
            .embed(inputs.legacy_text()?, input_type, dimensions)
            .await?;

        let data: Vec<serde_json::Value> = out
            .vectors
            .iter()
            .enumerate()
            .map(|(i, v)| serde_json::json!({ "object": "embedding", "index": i, "embedding": v }))
            .collect();

        Ok(serde_json::json!({
            "object": "list",
            "data": data,
            "model": job.model.clone().unwrap_or_default(),
            // Input-only billing: total_tokens == prompt_tokens (no output). The orchestrator
            // caps the billed count at its pre-quoted upper bound regardless.
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "total_tokens": out.prompt_tokens,
            }
        }))
    }
}

/// Run one sealed speech job. Returns the `speech-result-v1` plaintext and cleartext usage.
/// Every client mistake maps to `speech_input_invalid`; only the worker can fail the runtime.
async fn execute_speech(
    engine: &Option<Arc<InferenceEngine>>,
    job: &PendingJob,
    reservation: &crate::tts::ReservationBinding,
) -> Result<(Vec<u8>, serde_json::Value), String> {
    let engine = engine
        .as_ref()
        .filter(|e| e.mode_label() == "tts-worker")
        .ok_or("speech_runtime_failed")?;
    // Only the model this node's worker serves (one speech model per node).
    let served = engine.tts_model().ok_or("speech_runtime_failed")?;
    if job.model.as_deref() != Some(served.id) {
        return Err("speech_input_invalid".into());
    }
    let request = job
        .input_payload
        .as_ref()
        .ok_or("speech_input_invalid")
        .and_then(|p| crate::tts::SpeechRequest::parse(p).map_err(|_| "speech_input_invalid"))?;
    if request.request_id != job.id || !reservation.matches(&request) {
        return Err("speech_input_invalid".into());
    }
    let output = engine.speak(request.clone()).await?;
    let usage = serde_json::json!({
        "input_bytes": request.text.len(),
        "audio_seconds": output.duration_seconds,
    });
    Ok((crate::tts::result_plaintext(&job.id, &request, &output), usage))
}

/// Seal raw result bytes to the caller (v2) and report them, in the job type's signature domain.
async fn complete_sealed_bytes(
    client: &OrchestratorClient,
    job: &PendingJob,
    node_secret: &[u8; 32],
    resp_pub: &[u8; 32],
    plaintext: &[u8],
    usage: serde_json::Value,
) {
    match crate::encryption::encrypt_for_recipient_v2(resp_pub, plaintext) {
        Ok((sealed, ephemeral_pub)) => {
            use base64::Engine as _;
            let ciphertext_b64 = base64::engine::general_purpose::STANDARD.encode(&sealed);
            let env_sig = sign_sealed_result_envelope(
                node_secret,
                &job.job_type,
                &job.id,
                ciphertext_b64.as_bytes(),
            );
            let sealed_result = serde_json::json!({
                "ciphertext": ciphertext_b64,
                "encoding": "base64",
                "ephemeral_public_key": bs58::encode(ephemeral_pub).into_string(),
                "algorithm": crate::encryption::ALGO_V2,
            });
            if let Err(e) = client
                .complete_job_sealed(&job.id, sealed_result, Some(usage), Some(env_sig))
                .await
            {
                tracing::error!("Failed to report sealed completion: {e}");
            } else {
                tracing::info!("Job {} completed (E2E sealed {})", job.id, job.job_type);
            }
        }
        Err(e) => {
            tracing::error!("Failed to seal result for job {}: {e}", job.id);
            let _ = client.fail_job(&job.id, "speech_runtime_failed").await;
        }
    }
}

async fn execute_transcription(
    engine: &Option<Arc<InferenceEngine>>,
    job: &PendingJob,
    reservation: &crate::stt::ReservationBinding,
) -> Result<serde_json::Value, String> {
    {
        let engine = engine
            .as_ref()
            .ok_or("No transcription engine configured — start with --stt-whisper")?;
        if engine.mode_label() != "stt-worker" {
            return Err("this node is not a transcription node".to_string());
        }
        let payload = job
            .input_payload
            .as_ref()
            .ok_or("Job has no input payload")?;
        let audio = crate::stt::AudioRequest::parse(payload)
            .map_err(|_| "transcription_input_invalid".to_string())?;
        // The job's model must be exactly the model this node serves: a Turbo job never runs on
        // a Small node (or vice versa), even though both share one protocol.
        let served = engine
            .stt_model()
            .ok_or("this node is not a transcription node")?;
        if !reservation.matches(&audio)
            || audio.request_id != job.id
            || job.model.as_deref() != Some(audio.model.as_str())
            || audio.model != served.id
        {
            return Err("transcription_input_invalid".into());
        }
        let request_id = audio.request_id.clone();
        let model_revision = audio.model_revision.clone();
        let sample_count = audio.sample_count;
        let out = engine.transcribe(audio).await?;
        let duration_seconds = sample_count as f64 / crate::stt::SAMPLE_RATE as f64;
        Ok(serde_json::json!({
            "object": "transcription",
            "protocol": crate::stt::PROTOCOL,
            "request_id": request_id,
            "job_id": job.id,
            "model": served.id,
            "model_revision": model_revision,
            "model_sha256": served.sha256,
            "sample_count": sample_count,
            "text": out.text,
            "language": out.language,
            "language_hint": reservation.language,
            "duration_seconds": duration_seconds,
            "segments": out.segments,
            "usage": {"audio_seconds": duration_seconds},
        }))
    }
}

fn set_public_systemone_model(
    output: &mut serde_json::Map<String, serde_json::Value>,
    public_model: &str,
) {
    output.insert(
        "model".to_string(),
        serde_json::Value::String(public_model.to_string()),
    );
}

async fn execute_systemone(
    sidecar_url: Option<&str>,
    job: &PendingJob,
) -> Result<serde_json::Value, String> {
    let base = sidecar_url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("No System One sidecar configured — start with --systemone-sidecar-url")?;
    let payload = job
        .input_payload
        .as_ref()
        .ok_or("Job has no input payload")?;
    let payload_obj = payload
        .as_object()
        .ok_or("System One payload must be a JSON object")?;

    let public_model = job
        .model
        .as_ref()
        .filter(|model| !model.trim().is_empty())
        .ok_or("System One job is missing its catalog model id")?
        .clone();
    let mut request = serde_json::Map::new();
    request.insert(
        "model".to_string(),
        serde_json::Value::String(public_model.clone()),
    );
    for key in ["state", "questions", "task", "lang"] {
        if let Some(v) = payload_obj.get(key) {
            request.insert(key.to_string(), v.clone());
        }
    }
    if !request.contains_key("state") {
        return Err("System One payload missing 'state'".to_string());
    }
    if !request.contains_key("questions") {
        return Err("System One payload missing 'questions'".to_string());
    }

    let request_value = serde_json::Value::Object(request);
    let request_bytes = serde_json::to_vec(&request_value)
        .map_err(|e| format!("failed to encode System One payload: {e}"))?;
    const MAX_SYSTEMONE_PAYLOAD_BYTES: usize = 256 * 1024;
    if request_bytes.len() > MAX_SYSTEMONE_PAYLOAD_BYTES {
        return Err(format!(
            "System One payload too large ({} bytes > {MAX_SYSTEMONE_PAYLOAD_BYTES})",
            request_bytes.len()
        ));
    }

    let url = format!("{}/v1/systemone", base.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()
        .map_err(|e| format!("failed to create System One HTTP client: {e}"))?;
    let resp = client
        .post(&url)
        .json(&request_value)
        .send()
        .await
        .map_err(|e| format!("System One sidecar request failed: {e}"))?;
    let status = resp.status();
    let body = resp
        .text()
        .await
        .map_err(|e| format!("System One sidecar response read failed: {e}"))?;
    if !status.is_success() {
        return Err(format!("System One sidecar returned HTTP {status}: {body}"));
    }

    let mut out: serde_json::Value = serde_json::from_str(&body)
        .map_err(|e| format!("System One sidecar returned invalid JSON: {e}"))?;
    let out_obj = out
        .as_object_mut()
        .ok_or("System One sidecar response must be a JSON object")?;
    // llama-server identifies itself with the local GGUF path. Never expose an
    // operator filesystem path to a Grid caller; the public catalog id is the
    // only model identity that crosses this boundary.
    set_public_systemone_model(out_obj, &public_model);
    match out_obj.get_mut("usage") {
        Some(serde_json::Value::Object(usage)) => {
            usage
                .entry("input_tokens".to_string())
                .or_insert(serde_json::Value::Number(0.into()));
            usage
                .entry("output_tokens".to_string())
                .or_insert(serde_json::Value::Number(0.into()));
        }
        _ => {
            out_obj.insert(
                "usage".to_string(),
                serde_json::json!({ "input_tokens": 0, "output_tokens": 0 }),
            );
        }
    }
    Ok(out)
}

fn validate_systemone_sidecar_url(raw: &str) -> Result<(), String> {
    let url =
        reqwest::Url::parse(raw).map_err(|e| format!("Invalid System One sidecar URL: {e}"))?;
    match url.scheme() {
        "http" | "https" => {}
        s => return Err(format!("System One sidecar URL must be http(s), got {s:?}")),
    }
    let host = url
        .host_str()
        .ok_or("System One sidecar URL must include a host")?;
    let host = host.trim_start_matches('[').trim_end_matches(']');
    if host.eq_ignore_ascii_case("localhost") {
        return Ok(());
    }
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        if ip.is_loopback() {
            return Ok(());
        }
    }
    Err("System One sidecar URL must be loopback-only (127.0.0.1, ::1, or localhost)".to_string())
}

#[cfg(test)]
mod tool_extract_tests {
    use super::{
        extract_text_tool_calls, set_public_systemone_model, systemone_sidecar_slots,
        validate_systemone_sidecar_url,
    };

    fn allowed() -> Vec<String> {
        vec!["get_weather".to_string()]
    }

    #[test]
    fn systemone_sidecar_accepts_only_loopback_urls() {
        for url in [
            "http://127.0.0.1:8000",
            "http://localhost:8000",
            "http://[::1]:8000",
            "https://127.0.0.1",
        ] {
            assert!(validate_systemone_sidecar_url(url).is_ok(), "{url}");
        }
        for url in [
            "http://10.0.0.8:8000",
            "http://example.com:8000",
            "file:///tmp/laya.sock",
            "http://0.0.0.0:8000",
        ] {
            assert!(validate_systemone_sidecar_url(url).is_err(), "{url}");
        }
    }

    #[test]
    fn systemone_sidecar_slots_are_conservative_and_overridable() {
        assert_eq!(systemone_sidecar_slots(8.0, 0), 1);
        assert_eq!(systemone_sidecar_slots(16.0, 0), 2);
        assert_eq!(systemone_sidecar_slots(32.0, 0), 3);
        assert_eq!(systemone_sidecar_slots(32.0, 1), 1);
        assert_eq!(systemone_sidecar_slots(32.0, 2), 2);
        assert_eq!(systemone_sidecar_slots(32.0, 99), 3);
    }

    #[test]
    fn systemone_response_never_exposes_the_runtime_model_path() {
        let mut output = serde_json::json!({
            "model": "/Users/operator/private/models/xmesh.gguf",
            "answers": {}
        })
        .as_object()
        .unwrap()
        .clone();
        set_public_systemone_model(
            &mut output,
            crate::inference::XMESH_MODEL_ID,
        );
        assert_eq!(
            output.get("model").and_then(|value| value.as_str()),
            Some(crate::inference::XMESH_MODEL_ID)
        );
        assert!(!serde_json::Value::Object(output)
            .to_string()
            .contains("/Users/operator"));
    }

    #[test]
    fn extracts_from_function_call_tags() {
        let c = "<function-call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</function-call>";
        let tc = extract_text_tool_calls(c, &allowed(), "jobid123").unwrap();
        assert_eq!(tc[0]["function"]["name"], "get_weather");
        assert!(tc[0]["function"]["arguments"]
            .as_str()
            .unwrap()
            .contains("Tokyo"));
    }

    #[test]
    fn extracts_from_xml_and_fences() {
        for c in [
            "<xml>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</xml>",
            "```json\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n```",
            "{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"Paris\\\"}\"}",
        ] {
            let tc = extract_text_tool_calls(c, &allowed(), "jobid123").unwrap();
            assert_eq!(tc.as_array().unwrap().len(), 1, "case: {c}");
        }
    }

    #[test]
    fn ignores_unrequested_tool_names_and_plain_text() {
        assert!(extract_text_tool_calls(
            "{\"name\": \"rm_rf\", \"arguments\": {}}",
            &allowed(),
            "j"
        )
        .is_none());
        assert!(
            extract_text_tool_calls("Here is code: `{}` and {\"a\":1}", &allowed(), "j").is_none()
        );
        assert!(extract_text_tool_calls("no braces at all", &allowed(), "j").is_none());
    }

    #[test]
    fn extracts_xml_attribute_function_tags() {
        // The exact shape Qwen-Coder emitted under tool_choice:auto (OpenCode's default).
        // Real emitted shape: double-quoted name, single-quoted JSON arguments (JSON needs "").
        for c in [
            "<function name=\"get_weather\" arguments='{\"city\": \"Tokyo\"}' />",
            "<function name='get_weather' arguments='{\"city\": \"Tokyo\"}'>",
            "Sure, I'll check.\n<function name=\"get_weather\" arguments='{\"city\":\"Tokyo\"}'/>",
        ] {
            let tc = extract_text_tool_calls(c, &allowed(), "jobid123").unwrap();
            assert_eq!(tc.as_array().unwrap().len(), 1, "case: {c}");
            assert_eq!(tc[0]["function"]["name"], "get_weather", "case: {c}");
            assert!(
                tc[0]["function"]["arguments"]
                    .as_str()
                    .unwrap()
                    .contains("Tokyo"),
                "case: {c}"
            );
        }
    }

    #[test]
    fn xml_tags_still_gate_on_allowed_names() {
        // An unrequested tool in XML form is never synthesized.
        assert!(extract_text_tool_calls(
            "<function name=\"rm_rf\" arguments='{}' />",
            &allowed(),
            "j"
        )
        .is_none());
    }
}

#[cfg(test)]
mod homura_normalizer_tests {
    use super::{strip_homura_message_envelope, HomuraStreamCleaner};

    #[test]
    fn strips_plain_homura_message_envelope() {
        assert_eq!(
            strip_homura_message_envelope(
                "to=user<|message|>Hey fam! What's spinning in your head lately?<|eot|>",
            ),
            "Hey fam! What's spinning in your head lately?"
        );
    }

    #[test]
    fn strips_start_and_channel_envelope() {
        assert_eq!(
            strip_homura_message_envelope(
                "<|start|>assistant to=user <|channel|>final <|message|>Hi there<|end|>",
            ),
            "Hi there"
        );
    }

    #[test]
    fn leaves_normal_text_untouched() {
        let text = "Here is a literal token later: to=user<|message|>, not an envelope.";
        assert_eq!(strip_homura_message_envelope(text), text);
    }

    #[test]
    fn stream_cleaner_strips_split_prefix_and_terminal() {
        let mut c = HomuraStreamCleaner::new();
        assert_eq!(c.push("to=us"), "");
        assert_eq!(c.push("er<|mess"), "");
        assert_eq!(c.push("age|>Hey fam"), "Hey fam");
        assert_eq!(c.push("! What's up?<|e"), "! What's up?");
        assert_eq!(c.push("ot|> ignored"), "");
        assert_eq!(c.finish(), "");
    }

    #[test]
    fn stream_cleaner_passes_non_enveloped_text() {
        let mut c = HomuraStreamCleaner::new();
        assert_eq!(c.push("Hello there"), "Hello there");
        assert_eq!(c.finish(), "");
    }

    #[test]
    fn stream_cleaner_drops_partial_terminal_on_finish() {
        let mut c = HomuraStreamCleaner::new();
        assert_eq!(c.push("to=user<|message|>Hello<|e"), "Hello");
        assert_eq!(c.finish(), "");
    }
}

#[cfg(test)]
mod fatal_backend_tests {
    use super::{
        fatal_backend_action, FatalBackendAction, FatalBackendBudget, FATAL_BACKEND_MAX_RESTARTS,
        FATAL_BACKEND_MAX_SETTLE_CHECKS, FATAL_BACKEND_MIN_INTERVAL_MS, FATAL_BACKEND_WINDOW_MS,
    };

    fn temp_state(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "sgl_fatal_backend_{name}_{}.json",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&p);
        p
    }

    #[test]
    fn waits_for_the_failed_job_to_report_before_relaunching() {
        assert_eq!(
            fatal_backend_action(1, false, 0, u64::MAX),
            FatalBackendAction::Settle
        );
        assert_eq!(
            fatal_backend_action(2, false, 0, u64::MAX),
            FatalBackendAction::Relaunch
        );
        // A job is still reporting its failure: keep waiting, but only up to the cap.
        assert_eq!(
            fatal_backend_action(2, true, 0, u64::MAX),
            FatalBackendAction::Settle
        );
        assert_eq!(
            fatal_backend_action(FATAL_BACKEND_MAX_SETTLE_CHECKS - 1, true, 0, u64::MAX),
            FatalBackendAction::Settle
        );
        assert_eq!(
            fatal_backend_action(FATAL_BACKEND_MAX_SETTLE_CHECKS, true, 0, u64::MAX),
            FatalBackendAction::Relaunch
        );
    }

    #[test]
    fn cooldown_then_park_bound_the_relaunch_loop() {
        // Relaunched a minute ago: wait out the interval instead of relaunching again.
        assert_eq!(
            fatal_backend_action(2, false, 1, 60_000),
            FatalBackendAction::Cooldown
        );
        assert_eq!(
            fatal_backend_action(2, false, 1, FATAL_BACKEND_MIN_INTERVAL_MS),
            FatalBackendAction::Relaunch
        );
        // Budget used up: park, however long ago the last relaunch was (the window decay in
        // effective_restarts is what re-opens it).
        assert_eq!(
            fatal_backend_action(9, false, FATAL_BACKEND_MAX_RESTARTS, u64::MAX),
            FatalBackendAction::Parked
        );
    }

    #[test]
    fn budget_survives_a_relaunch() {
        // The relaunch is abort(): the count must come back from disk, or it never binds.
        let p = temp_state("persist");
        let mut b = FatalBackendBudget::load_from(p.clone());
        assert_eq!(b.effective_restarts(1_000, FATAL_BACKEND_WINDOW_MS), 0);
        b.note_restart(1_000);
        b.note_restart(2_000);
        let mut reloaded = FatalBackendBudget::load_from(p.clone());
        assert_eq!(
            reloaded.effective_restarts(3_000, FATAL_BACKEND_WINDOW_MS),
            2
        );
        assert_eq!(reloaded.last_restart_ms, 2_000);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn budget_decays_after_the_window() {
        let p = temp_state("decay");
        let mut b = FatalBackendBudget::load_from(p.clone());
        for _ in 0..FATAL_BACKEND_MAX_RESTARTS {
            b.note_restart(10_000);
        }
        assert_eq!(
            b.effective_restarts(10_000 + FATAL_BACKEND_WINDOW_MS, FATAL_BACKEND_WINDOW_MS),
            FATAL_BACKEND_MAX_RESTARTS
        );
        assert_eq!(
            b.effective_restarts(10_001 + FATAL_BACKEND_WINDOW_MS, FATAL_BACKEND_WINDOW_MS),
            0
        );
        // The decay is persisted too.
        let mut reloaded = FatalBackendBudget::load_from(p.clone());
        assert_eq!(
            reloaded.effective_restarts(10_001 + FATAL_BACKEND_WINDOW_MS, FATAL_BACKEND_WINDOW_MS),
            0
        );
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn missing_or_corrupt_state_starts_empty() {
        let p = temp_state("corrupt");
        assert_eq!(FatalBackendBudget::load_from(p.clone()).restarts, 0);
        std::fs::write(&p, "not json").unwrap();
        let b = FatalBackendBudget::load_from(p.clone());
        assert_eq!((b.restarts, b.last_restart_ms), (0, 0));
        let _ = std::fs::remove_file(&p);
    }
}

#[cfg(test)]
mod empty_health_tests {
    use super::{request_expects_output, EmptyHealth};
    use serde_json::json;

    // ── request_expects_output: the false-positive gate ──────────────────

    #[test]
    fn normal_prompt_expects_output() {
        let msgs = json!([{ "role": "user", "content": "Write a haiku about the sea." }]);
        assert!(request_expects_output(&msgs, 512));
    }

    #[test]
    fn max_tokens_one_is_exempt() {
        // A 1-token cap can legitimately produce an empty/EOS reply — never a zombie signal.
        let msgs = json!([{ "role": "user", "content": "hello" }]);
        assert!(!request_expects_output(&msgs, 1));
    }

    #[test]
    fn whitespace_or_empty_prompt_is_exempt() {
        assert!(!request_expects_output(
            &json!([{ "role": "user", "content": "   " }]),
            512
        ));
        assert!(!request_expects_output(
            &json!([{ "role": "user", "content": "" }]),
            512
        ));
        // No string content at all (e.g. only a tool/assistant scaffold) → exempt.
        assert!(!request_expects_output(
            &json!([{ "role": "assistant", "content": null }]),
            512
        ));
    }

    #[test]
    fn any_message_with_text_counts() {
        // A system+user pair where the user carries the real ask.
        let msgs = json!([
            { "role": "system", "content": "" },
            { "role": "user", "content": "Explain TCP." }
        ]);
        assert!(request_expects_output(&msgs, 512));
    }

    #[test]
    fn array_of_parts_content_is_recognized() {
        // OpenAI multimodal shape: content is an array of typed parts. A text part with real text
        // must count as expecting output (llama-server serves these; they must not be blanket-exempt).
        let msgs =
            json!([{ "role": "user", "content": [{ "type": "text", "text": "Describe this." }] }]);
        assert!(request_expects_output(&msgs, 512));
        // An array with only empty text is exempt.
        let empty = json!([{ "role": "user", "content": [{ "type": "text", "text": "  " }] }]);
        assert!(!request_expects_output(&empty, 512));
    }

    // ── EmptyHealth state machine ────────────────────────────────────────

    #[test]
    fn streak_advances_and_resets() {
        let h = EmptyHealth::new_for_test();
        assert_eq!(h.consecutive(), 0);
        h.record_empty();
        h.record_empty();
        assert_eq!(h.consecutive(), 2);
        // A single good (or exempt-legit-empty) reply clears the streak — no false trip on
        // alternating empty/non-empty traffic.
        h.record_ok();
        assert_eq!(h.consecutive(), 0);
        h.record_empty();
        assert_eq!(h.consecutive(), 1);
    }

    #[test]
    fn take_trip_consumes_only_at_threshold() {
        let h = EmptyHealth::new_for_test();
        h.record_empty();
        h.record_empty();
        // Below threshold: no trip, streak preserved.
        assert!(!h.take_trip(3));
        assert_eq!(h.consecutive(), 2);
        h.record_empty();
        assert_eq!(h.consecutive(), 3);
        // At threshold: trips once and clears the streak.
        assert!(h.take_trip(3));
        assert_eq!(h.consecutive(), 0);
        // Restart budget is independent and starts empty.
        assert_eq!(h.restarts(), 0);
        assert_eq!(h.last_restart_ms(), 0);
    }

    #[test]
    fn quarantine_flag_toggles_and_stamps_entry_once() {
        let h = EmptyHealth::new_for_test();
        assert!(!h.is_quarantined());
        assert_eq!(h.quarantined_since(), 0);
        h.enter_quarantine(5_000);
        assert!(h.is_quarantined());
        assert_eq!(h.quarantined_since(), 5_000);
        // Re-entering while already quarantined must NOT re-stamp — the max-age is measured from
        // the first entry, not each re-probe cycle.
        h.enter_quarantine(9_000);
        assert_eq!(h.quarantined_since(), 5_000);
        h.clear_quarantine();
        assert!(!h.is_quarantined());
        assert_eq!(h.quarantined_since(), 0);
        // A fresh entry after clearing stamps the new time.
        h.enter_quarantine(12_000);
        assert_eq!(h.quarantined_since(), 12_000);
    }

    #[test]
    fn note_restart_tracks_budget_and_cooldown_stamp() {
        let h = EmptyHealth::new_for_test();
        h.note_restart(1000);
        assert_eq!(h.restarts(), 1);
        assert_eq!(h.last_restart_ms(), 1000);
        h.note_restart(700_000);
        assert_eq!(h.restarts(), 2);
        assert_eq!(h.last_restart_ms(), 700_000);
    }

    #[test]
    fn effective_restarts_decays_after_window() {
        let h = EmptyHealth::new_for_test();
        h.note_restart(1_000_000);
        assert_eq!(h.restarts(), 1);
        // Within window: still counts.
        assert_eq!(h.effective_restarts(1_500_000, 3_600_000), 1);
        // Past the window: decays to 0 (and clears the persisted count).
        assert_eq!(h.effective_restarts(1_000_000 + 3_600_001, 3_600_000), 0);
        assert_eq!(h.restarts(), 0);
    }
}

/// Streaming inference: run llama-server with streaming, seal each token batch as
/// an ordered chunk, and POST it to the orchestrator (which relays it to the
/// client over SSE). Each chunk's AAD binds its seq + final flag; the node also
/// signs an envelope per chunk so the orchestrator can attribute it. Billing
/// happens on the final chunk's usage; if the client aborts, chunk POSTs start
/// failing and we stop early (no final → no charge). Text deltas that queued up
/// while a POST was in flight are coalesced into one chunk (`stream_relay`).
async fn process_inference_stream(
    client: &OrchestratorClient,
    engine: &Option<Arc<InferenceEngine>>,
    job: &PendingJob,
    node_secret: &[u8; 32],
    resp_pub: &[u8; 32],
    empty_health: &EmptyHealth,
) -> (crate::telemetry::JobEnd, Option<u64>) {
    use crate::telemetry::JobEnd::{ClientGone, Failed, Ok as Done};
    let engine = match engine {
        Some(e) => e.clone(),
        None => {
            let _ = client
                .fail_job(&job.id, "No inference engine configured")
                .await;
            return (Failed, None);
        }
    };

    let p = match parse_inference_params(job.input_payload.as_ref()) {
        Ok(v) => v,
        Err(e) => {
            let _ = client.fail_job(&job.id, &e).await;
            return (Failed, None);
        }
    };
    let (temperature, max_tokens) = (p.temperature, p.max_tokens);
    // Whether THIS request should have produced output — captured before `p.messages` is moved,
    // for the empty-completion health signal recorded at the terminal Done chunk below.
    let expects_output = request_expects_output(&p.messages, p.max_tokens);
    // Messages are forwarded OPAQUELY, exactly like the non-stream path. Destructuring them
    // into {role,content} dropped tool fields AND hard-failed on an agent-loop turn (assistant
    // `content: null` + `tool_calls` -> "invalid type: null, expected a string"), so every
    // multi-turn tool loop died on turn 2. The engine validates the shape it needs.
    let tools = p.tools.clone();
    let tool_choice = p.tool_choice.clone();
    let wants_tools = tools.is_some();
    // Opaque forwarding is required ONLY for tool requests (agent-loop turns carry
    // assistant `tool_calls` + `content: null`, which the old typed shape hard-failed on).
    // For a plain-chat stream we keep sanitizing to {role,content} so the request that
    // reaches llama-server is byte-identical to every previous release — no prompt-rendering
    // change on the live grid from stray fields we used to drop (Codex).
    // Multimodal content is forwarded opaquely for the same reason tools are: `ChatMessage`
    // has `content: String`, so an OpenAI array-content (image) message fails this parse and
    // the job dies with "Invalid messages format". That made every STREAMED vision request
    // fail, on the server engine, before any of the in-process work — the non-stream path
    // forwards verbatim and was unaffected, which is why it went unnoticed.
    let messages = if wants_tools || crate::multimodal::has_multimodal_content(&p.messages) {
        p.messages
    } else {
        match serde_json::from_value::<Vec<ChatMessage>>(p.messages) {
            Ok(v) => match serde_json::to_value(v) {
                Ok(val) => val,
                Err(e) => {
                    let _ = client
                        .fail_job(&job.id, &format!("Invalid messages format: {e}"))
                        .await;
                    return (Failed, None);
                }
            },
            Err(e) => {
                let _ = client
                    .fail_job(&job.id, &format!("Invalid messages format: {e}"))
                    .await;
                return (Failed, None);
            }
        }
    };

    // Per-request nonce + stream sealer. The nonce is required and never defaulted;
    // see crate::streamseal for why an empty nonce removes forgery protection.
    let sealer = match crate::streamseal::init(job.input_payload.as_ref(), resp_pub) {
        Ok(s) => s,
        Err(reason) => {
            let _ = client.fail_job(&job.id, &reason).await;
            return (Failed, None);
        }
    };
    let eph_b58 = sealer.ephemeral_public_b58().to_string();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<crate::inference::StreamEvent>(64);
    let engine2 = engine.clone();
    let inf = tokio::spawn(async move {
        engine2
            .chat_completion_stream(messages, tools, tool_choice, temperature, max_tokens, tx)
            .await
    });

    // Wire format for this stream. `wants_tools` was captured from the sealed request:
    // with tools the payload must carry STRUCTURE (text vs tool-call deltas), so every
    // chunk is JSON and is tagged `fmt:"json"`. Without tools it stays raw UTF-8 text,
    // byte-identical to every previous release, so old clients are untouched.
    let chunk_fmt: Option<&str> = if wants_tools { Some("json") } else { None };
    let encode_text = |t: &str| -> Vec<u8> {
        if wants_tools {
            serde_json::json!({ "c": t }).to_string().into_bytes()
        } else {
            t.as_bytes().to_vec()
        }
    };

    let mut seq: u64 = 0;
    let mut saw_tool_call = false;
    let mut emitted_tokens: u32 = 0;
    // Did the stream emit any NON-whitespace content? The Server engine counts a whitespace-only
    // delta (e.g. "\n") toward emitted_tokens, so emitted_tokens>0 alone wouldn't catch a
    // whitespace-only zombie; track real content separately for the empty-completion signal.
    let mut emitted_nonws = false;
    let mut final_sent = false;
    let mut final_tokens: Option<u64> = None; // telemetry only
    let mut client_gone = false;
    let mut homura_cleaner = is_homura_model(job).then(HomuraStreamCleaner::new);
    let mut stream_failure_reason: Option<String> = None;
    let coalesce_max = crate::stream_relay::coalesce_max_bytes();
    // A tool-call/Done event pulled while coalescing text; handled before the next recv.
    let mut held: Option<crate::inference::StreamEvent> = None;

    loop {
        let ev = match held.take() {
            Some(ev) => ev,
            None => match rx.recv().await {
                Some(ev) => ev,
                None => break,
            },
        };
        match ev {
            // Tool-call delta: forwarded verbatim inside the sealed payload. Counts as
            // real output (an agent's whole answer may be a tool call with no prose), so it
            // marks the stream non-empty for the empty-completion health check — otherwise a
            // pure tool-call turn would look like a zombie engine and trip self-heal.
            crate::inference::StreamEvent::ToolCalls { delta } => {
                emitted_nonws = true;
                saw_tool_call = true;
                let payload = serde_json::json!({ "tc": delta }).to_string();
                match seal_post_chunk(
                    client,
                    &sealer,
                    node_secret,
                    &job.id,
                    &eph_b58,
                    seq,
                    false,
                    payload.as_bytes(),
                    None,
                    Some("json"),
                )
                .await
                {
                    Ok(false) => seq += 1,
                    Ok(true) => {
                        client_gone = true;
                        break;
                    }
                    Err(e) => {
                        tracing::warn!("Job {} tool chunk {seq} post failed: {e}", job.id);
                        client_gone = true;
                        break;
                    }
                }
            }
            crate::inference::StreamEvent::Delta { text, tokens } => {
                // Merge text deltas already queued behind this one (never waits). Tokens
                // are billed on accept; on a failed POST only `lead_tokens`, which is what
                // the one-delta-per-chunk loop would have counted (see stream_relay).
                let batch = crate::stream_relay::coalesce_deltas(
                    text,
                    tokens,
                    coalesce_max,
                    |t| match homura_cleaner.as_mut() {
                        Some(cleaner) => cleaner.push(&t),
                        None => t,
                    },
                    || rx.try_recv().ok(),
                );
                held = batch.held;
                if batch.text.is_empty() {
                    emitted_tokens = emitted_tokens.saturating_add(batch.tokens);
                    continue;
                }
                if !batch.text.trim().is_empty() {
                    emitted_nonws = true;
                }
                let posted = seal_post_chunk(
                    client,
                    &sealer,
                    node_secret,
                    &job.id,
                    &eph_b58,
                    seq,
                    false,
                    &encode_text(&batch.text),
                    None,
                    chunk_fmt,
                )
                .await;
                if matches!(posted, Ok(false)) {
                    emitted_tokens = emitted_tokens.saturating_add(batch.tokens);
                    seq += 1;
                    continue;
                }
                emitted_tokens = emitted_tokens.saturating_add(batch.lead_tokens);
                if let Err(e) = posted {
                    tracing::warn!("Job {} chunk {seq} post failed: {e}", job.id);
                }
                client_gone = true;
                break;
            }
            crate::inference::StreamEvent::Done {
                prompt_tokens,
                completion_tokens,
            } => {
                if let Some(cleaner) = homura_cleaner.as_mut() {
                    let tail = cleaner.finish();
                    if !tail.is_empty() {
                        if !tail.trim().is_empty() {
                            emitted_nonws = true;
                        }
                        match seal_post_chunk(
                            client,
                            &sealer,
                            node_secret,
                            &job.id,
                            &eph_b58,
                            seq,
                            false,
                            &encode_text(&tail),
                            None,
                            chunk_fmt,
                        )
                        .await
                        {
                            Ok(false) => seq += 1,
                            Ok(true) => {
                                client_gone = true;
                                break;
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "Job {} cleanup tail chunk post failed: {e}",
                                    job.id
                                );
                                client_gone = true;
                                break;
                            }
                        }
                    }
                }
                if homura_cleaner.is_some() && expects_output && !emitted_nonws {
                    empty_health.record_empty();
                    stream_failure_reason = Some(
                        "Inference produced no user-visible output after HOMURA protocol cleanup"
                            .to_string(),
                    );
                    break;
                }
                let usage = serde_json::json!({
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                });
                // OpenAI clients branch on finish_reason: "tool_calls" tells an agent loop to
                // execute the calls and come back. Without it a streamed tool turn looks like
                // a normal answer and the agent stops instead of acting.
                let finish_reason = if saw_tool_call {
                    Some("tool_calls")
                } else {
                    None
                };
                let _ = &finish_reason;
                // Only treat as success if the final chunk was actually accepted;
                // otherwise fall through to the failure path below.
                match seal_post_chunk(
                    client,
                    &sealer,
                    node_secret,
                    &job.id,
                    &eph_b58,
                    seq,
                    true,
                    b"",
                    Some(usage),
                    None,
                )
                .await
                {
                    Ok(_) => {
                        final_sent = true;
                        final_tokens = Some(completion_tokens as u64);
                        // Empty-completion health signal (streaming). `emitted_nonws` is true iff any
                        // non-whitespace content was streamed — the streaming twin of content
                        // emptiness, independent of whether the build reported usage. Only counted
                        // on an accepted final (this arm); the client-gone/partial and stream-failure
                        // paths below are NOT counted (already correct-by-construction). An EXEMPT
                        // request is a no-op — neither trips nor resets (see the non-stream site).
                        if !expects_output {
                            // exempt — leave the streak untouched
                        } else if !emitted_nonws {
                            empty_health.record_empty();
                        } else {
                            empty_health.record_ok();
                        }
                    }
                    Err(e) => tracing::warn!("Job {} final chunk post failed: {e}", job.id),
                }
                break;
            }
        }
    }

    if final_sent {
        inf.abort(); // generation already finished; ensure the task is reaped
        tracing::info!("Job {} completed (E2E stream, {} chunk(s))", job.id, seq);
        return (Done, final_tokens);
    }

    if client_gone {
        // Client disconnected mid-stream. Stop the generator FIRST (drop the
        // receiver so llama-server reads stop unblocking the task, then abort it),
        // then settle the partial so the generated tokens aren't free. Prompt
        // tokens are unknown without [DONE]; bill completion tokens only
        // (conservative, favors the user).
        drop(rx);
        inf.abort();
        let usage = serde_json::json!({
            "prompt_tokens": 0,
            "completion_tokens": emitted_tokens,
            "total_tokens": emitted_tokens,
        });
        let _ = seal_post_chunk(
            client,
            &sealer,
            node_secret,
            &job.id,
            &eph_b58,
            seq,
            true,
            b"",
            Some(usage),
            None,
        )
        .await;
        tracing::warn!(
            "Job {} client aborted after {} chunk(s); settled partial ({} tokens)",
            job.id,
            seq,
            emitted_tokens
        );
        return (ClientGone, None);
    }

    // Generation failure (upstream EOF without [DONE], or the final post failed) —
    // abort the client stream and fail the job. NO billing.
    let reason = match stream_failure_reason {
        Some(reason) => {
            let _ = inf.await;
            reason
        }
        None => {
            let inf_res = inf
                .await
                .unwrap_or_else(|_| Err("inference task panicked".to_string()));
            inf_res
                .err()
                .unwrap_or_else(|| "stream ended without completion".to_string())
        }
    };
    if let Err(e) = client.report_stream_error(&job.id).await {
        tracing::warn!("stream error report failed for {}: {e}", job.id);
        let _ = client
            .fail_job(&job.id, &format!("stream failed: {reason}"))
            .await;
    }
    tracing::warn!("Job {} stream failed: {reason}", job.id);
    (Failed, None)
}

#[cfg(test)]
mod transcription_binding_tests {
    use super::*;

    #[test]
    fn sealed_result_signatures_use_the_orchestrator_domain_for_each_job_type() {
        let secret = [7u8; 32];
        let job_id = "00000000-0000-4000-8000-000000000001";
        let ciphertext = b"sealed-result";

        assert_eq!(
            sign_sealed_result_envelope(&secret, "transcription", job_id, ciphertext),
            crate::crypto::sign_result_envelope(&secret, job_id, "transcription", ciphertext)
        );

        for job_type in ["inference", "embedding", "systemone"] {
            assert_eq!(
                sign_sealed_result_envelope(&secret, job_type, job_id, ciphertext),
                crate::crypto::sign_result_envelope(&secret, job_id, "sealed", ciphertext),
                "{job_type}"
            );
        }
    }

    #[tokio::test]
    async fn result_uses_authenticated_samples_and_rejects_job_or_reservation_drift() {
        let ready = serde_json::json!({
            "type":"ready", "protocol":crate::stt::PROTOCOL, "runtime":crate::stt::RUNTIME,
            "runtime_revision":crate::stt::RUNTIME_REVISION, "model_revision":crate::stt::MODEL_REVISION,
            "model_sha256":crate::stt::MODEL_SHA256, "model_bytes":crate::stt::MODEL_BYTES,
            "runtime_binary_sha256":"11".repeat(32), "runtime_binary_bytes":123,
            "model_id":crate::stt::MODEL_ID, "audio_format":"pcm_s16le_16k_mono",
            "max_duration_seconds":60, "smoke_transcript":"and so my fellow americans ask not what your country can do for you",
        });
        let script = format!(
            "import sys,json\nprint({},flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({{'type':'result','request_id':r['request_id'],'text':'hello','language':'en','duration_seconds':0.2,'segments':[]}}),flush=True)",
            serde_json::to_string(&ready.to_string()).unwrap()
        );
        let stt = crate::stt::SttEngine::start(crate::stt::WorkerConfig {
            model: &crate::stt::MODELS[0],
            program: "python3".into(),
            args: vec!["-u".into(), "-c".into(), script],
            startup_timeout: std::time::Duration::from_secs(10),
            request_timeout: std::time::Duration::from_secs(5),
            expected_runtime_sha256: "11".repeat(32),
            expected_runtime_bytes: 123,
        })
        .await
        .unwrap();
        let engine = Some(Arc::new(InferenceEngine::Stt(Box::new(stt))));
        use base64::Engine;
        let request_id = "00000000-0000-4000-8000-000000000001";
        let payload = serde_json::json!({
            "protocol":crate::stt::PROTOCOL,"request_id":request_id,"model":crate::stt::MODEL_ID,
            "model_revision":crate::stt::MODEL_REVISION,"model_sha256":crate::stt::MODEL_SHA256,"language":"auto",
            "audio":{"format":"pcm_s16le","sample_rate":16000,"channels":1,"bits_per_sample":16,"sample_count":1600,"data":base64::engine::general_purpose::STANDARD.encode(vec![0u8;3200])},
        });
        let reservation: crate::stt::ReservationBinding = serde_json::from_value(serde_json::json!({
            "protocol":crate::stt::PROTOCOL,"request_id":request_id,"model":crate::stt::MODEL_ID,
            "model_revision":crate::stt::MODEL_REVISION,"model_sha256":crate::stt::MODEL_SHA256,"language":"auto","sample_count":1600,
        })).unwrap();
        let mut job = PendingJob {
            id: request_id.into(),
            job_type: "transcription".into(),
            model: Some(crate::stt::MODEL_ID.into()),
            input_payload: Some(payload),
        };
        job.id = "00000000-0000-4000-8000-000000000002".into();
        assert_eq!(
            execute_transcription(&engine, &job, &reservation)
                .await
                .unwrap_err(),
            "transcription_input_invalid"
        );
        job.id = request_id.into();
        let mut wrong = reservation.clone();
        wrong.sample_count += 1;
        assert_eq!(
            execute_transcription(&engine, &job, &wrong)
                .await
                .unwrap_err(),
            "transcription_input_invalid"
        );
        job.model = Some("other-model".into());
        assert_eq!(
            execute_transcription(&engine, &job, &reservation)
                .await
                .unwrap_err(),
            "transcription_input_invalid"
        );
        job.model = Some(crate::stt::MODEL_ID.into());
        let out = execute_transcription(&engine, &job, &reservation)
            .await
            .unwrap();
        assert_eq!(out["request_id"], request_id);
        assert_eq!(out["job_id"], request_id);
        assert_eq!(out["model_revision"], crate::stt::MODEL_REVISION);
        assert_eq!(out["model_sha256"], crate::stt::MODEL_SHA256);
        assert_eq!(out["sample_count"], 1600);
        assert_eq!(out["duration_seconds"], 0.1);
        assert_eq!(out["usage"]["audio_seconds"], 0.1);
        assert_eq!(out["language_hint"], "auto");
        let second_id = "00000000-0000-4000-8000-000000000002";
        job.id = second_id.into();
        job.input_payload.as_mut().unwrap()["request_id"] = serde_json::json!(second_id);
        job.input_payload.as_mut().unwrap()["language"] = serde_json::json!("fr");
        let mut french = reservation.clone();
        french.language = "fr".into();
        french.request_id = second_id.into();
        let french_out = execute_transcription(&engine, &job, &french).await.unwrap();
        assert_eq!(french_out["language_hint"], "fr");
        assert_eq!(french_out["language"], "en");
    }
}

#[cfg(test)]
mod stt_model_binding_tests {
    use super::*;

    /// A Turbo job must never run on a node that serves Whisper Small.
    #[tokio::test]
    async fn turbo_job_is_refused_by_a_small_node() {
        let ready = serde_json::json!({
            "type":"ready", "protocol":crate::stt::PROTOCOL, "runtime":crate::stt::RUNTIME,
            "runtime_revision":crate::stt::RUNTIME_REVISION, "model_revision":crate::stt::MODEL_REVISION,
            "model_sha256":crate::stt::MODEL_SHA256, "model_bytes":crate::stt::MODEL_BYTES,
            "runtime_binary_sha256":"11".repeat(32), "runtime_binary_bytes":123,
            "model_id":crate::stt::MODEL_ID, "audio_format":"pcm_s16le_16k_mono",
            "max_duration_seconds":60, "smoke_transcript":"and so my fellow americans ask not what your country can do for you",
        });
        let script = format!(
            "import sys,json\nprint({},flush=True)\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({{'type':'result','request_id':r['request_id'],'text':'hello','language':'en','duration_seconds':0.2,'segments':[]}}),flush=True)",
            serde_json::to_string(&ready.to_string()).unwrap()
        );
        let stt = crate::stt::SttEngine::start(crate::stt::WorkerConfig {
            model: &crate::stt::MODELS[0],
            program: "python3".into(),
            args: vec!["-u".into(), "-c".into(), script],
            startup_timeout: std::time::Duration::from_secs(10),
            request_timeout: std::time::Duration::from_secs(5),
            expected_runtime_sha256: "11".repeat(32),
            expected_runtime_bytes: 123,
        })
        .await
        .unwrap();
        let engine = Some(Arc::new(InferenceEngine::Stt(Box::new(stt))));
        let turbo = &crate::stt::MODELS[1];
        use base64::Engine;
        let request_id = "00000000-0000-4000-8000-000000000001";
        let payload = serde_json::json!({
            "protocol":crate::stt::PROTOCOL,"request_id":request_id,"model":turbo.id,
            "model_revision":crate::stt::MODEL_REVISION,"model_sha256":turbo.sha256,"language":"auto",
            "audio":{"format":"pcm_s16le","sample_rate":16000,"channels":1,"bits_per_sample":16,"sample_count":1600,"data":base64::engine::general_purpose::STANDARD.encode(vec![0u8;3200])},
        });
        let reservation: crate::stt::ReservationBinding = serde_json::from_value(serde_json::json!({
            "protocol":crate::stt::PROTOCOL,"request_id":request_id,"model":turbo.id,
            "model_revision":crate::stt::MODEL_REVISION,"model_sha256":turbo.sha256,"language":"auto","sample_count":1600,
        })).unwrap();
        let job = PendingJob {
            id: request_id.into(),
            job_type: "transcription".into(),
            model: Some(turbo.id.into()),
            input_payload: Some(payload),
        };
        assert_eq!(
            execute_transcription(&engine, &job, &reservation).await.unwrap_err(),
            "transcription_input_invalid"
        );
    }
}

#[cfg(test)]
mod speech_binding_tests {
    use super::*;

    #[test]
    fn speech_results_sign_in_their_own_domain() {
        let secret = [7u8; 32];
        let job_id = "00000000-0000-4000-8000-000000000001";
        assert_eq!(
            sign_sealed_result_envelope(&secret, "speech", job_id, b"c"),
            crate::crypto::sign_result_envelope(&secret, job_id, "speech", b"c")
        );
        assert_ne!(
            sign_sealed_result_envelope(&secret, "speech", job_id, b"c"),
            sign_sealed_result_envelope(&secret, "transcription", job_id, b"c")
        );
    }

    /// Full node path on real hardware: a client seals the canonical request exactly as the
    /// spec says, the node unseals it, binds it to the reservation, speaks with the real
    /// Kokoro worker, seals speech-result-v1 back, and the client opens a playable m4a.
    /// SGL_TTS_CANARY_PYTHON=... SGL_TTS_CANARY_MODEL_DIR=... [SGL_TTS_CANARY_OUT=x.m4a]
    /// cargo test --bin sgl speech_binding_tests::real_sealed_round_trip -- --ignored
    #[tokio::test]
    #[ignore]
    async fn real_sealed_round_trip() {
        use base64::Engine;
        let python = std::env::var("SGL_TTS_CANARY_PYTHON").expect("SGL_TTS_CANARY_PYTHON");
        let model = std::env::var("SGL_TTS_CANARY_MODEL_DIR").expect("SGL_TTS_CANARY_MODEL_DIR");
        let tts = crate::tts::TtsEngine::production(
            &crate::tts::MODELS[0],
            std::path::Path::new(&model),
            std::path::Path::new(&python),
        )
        .await
        .expect("worker starts");
        let engine = Some(Arc::new(InferenceEngine::Tts(Box::new(tts))));

        let node_seed = [0x55u8; 32];
        let node_pub_b58 = crate::encryption::EncryptionKeypair::from_ed25519_seed(&node_seed)
            .public_key_bs58();
        let response_secret = [0x66u8; 32];
        let response_pub = *x25519_dalek::PublicKey::from(&x25519_dalek::StaticSecret::from(
            response_secret,
        ))
        .as_bytes();

        let request_id = "6f1d2c3b-4a59-4e8f-9a7b-1c2d3e4f5a6b";
        let text = "Hello from a Singularity Layer node. Every word of this was private.";
        let data = base64::engine::general_purpose::STANDARD.encode(text);
        // Canonical plaintext, exact key order, as the spec defines it.
        let canonical = format!(
            r#"{{"protocol":"{}","request_id":"{}","model":"{}","model_revision":"{}","model_sha256":"{}","voice":"am_michael","speed":"1.00","input":{{"encoding":"base64","bytes":{},"data":"{}"}}}}"#,
            crate::tts::PROTOCOL,
            request_id,
            crate::tts::MODEL_ID,
            crate::tts::MODEL_REVISION,
            crate::tts::MODEL_SHA256,
            text.len(),
            data
        );
        let enc = crate::encryption::test_client::seal_input_v2(
            &node_pub_b58,
            [0x77u8; 32],
            &response_pub,
            canonical.as_bytes(),
        );
        // The billing invariant the orchestrator relies on.
        let template = canonical.replace(&data, "");
        let sealed_len = base64::engine::general_purpose::STANDARD
            .decode(enc["ciphertext"].as_str().unwrap())
            .unwrap()
            .len();
        assert_eq!(sealed_len, template.len() + text.len().div_ceil(3) * 4 + 40);

        let dispatch = serde_json::json!({"enc": enc, "speech_reservation": {
            "protocol": crate::tts::PROTOCOL, "request_id": request_id, "model": crate::tts::MODEL_ID,
            "model_revision": crate::tts::MODEL_REVISION, "model_sha256": crate::tts::MODEL_SHA256,
            "voice": "am_michael", "speed": "1.00", "input_bytes": text.len()}});
        let reservation = crate::tts::ReservationBinding::parse_dispatch(&dispatch).unwrap();
        let (inner, resp, version) = crate::encryption::unseal_input(&dispatch, &node_seed).unwrap();
        assert_eq!(version, crate::encryption::EncVersion::V2);
        assert_eq!(resp.unwrap(), response_pub);
        let job = PendingJob {
            id: request_id.into(),
            job_type: "speech".into(),
            model: Some(crate::tts::MODEL_ID.into()),
            input_payload: Some(inner),
        };
        let (plaintext, usage) = execute_speech(&engine, &job, &reservation).await.unwrap();
        assert_eq!(usage["input_bytes"], text.len());

        let (sealed, node_eph) =
            crate::encryption::encrypt_for_recipient_v2(&response_pub, &plaintext).unwrap();
        let opened = crate::encryption::test_client::open_result_v2(response_secret, &node_eph, &sealed);
        assert_eq!(opened, plaintext);
        let split = opened.iter().position(|b| *b == b'\n').unwrap();
        let header: serde_json::Value = serde_json::from_slice(&opened[..split]).unwrap();
        let audio = &opened[split + 1..];
        assert_eq!(header["audio"]["bytes"], audio.len());
        assert_eq!(header["voice"], "am_michael");
        assert!(header["audio"]["duration_seconds"].as_f64().unwrap() > 3.0);
        assert!(base64::engine::general_purpose::STANDARD.encode(&sealed).len() < 1_000_000);
        if let Ok(path) = std::env::var("SGL_TTS_CANARY_OUT") {
            std::fs::write(path, audio).unwrap();
        }
    }

    #[tokio::test]
    async fn speech_job_binds_reservation_job_and_model() {
        let ready = serde_json::json!({
            "type":"ready","protocol":crate::tts::PROTOCOL,"runtime":crate::tts::RUNTIME,
            "runtime_revision":crate::tts::RUNTIME_REVISION,"model_id":crate::tts::MODEL_ID,
            "model_revision":crate::tts::MODEL_REVISION,"model_sha256":crate::tts::MODEL_SHA256,
            "voices":crate::tts::VOICES,"output_format":crate::tts::OUTPUT_FORMAT,
            "max_input_bytes":crate::tts::MAX_INPUT_BYTES,"max_audio_seconds":crate::tts::MAX_AUDIO_SECONDS,
            "smoke_seconds":2.0,
        });
        let script = format!(
            "import sys,json,hashlib,base64\nprint({},flush=True)\na=b'\\x00\\x00\\x00\\x18ftypM4A '+b'x'*64\nfor line in sys.stdin:\n r=json.loads(line)\n print(json.dumps({{'type':'result','request_id':r['request_id'],'duration_seconds':1.0,'bytes':len(a),'sha256':hashlib.sha256(a).hexdigest(),'audio_b64':base64.b64encode(a).decode()}}),flush=True)",
            serde_json::to_string(&ready.to_string()).unwrap()
        );
        let tts = crate::tts::TtsEngine::start(crate::tts::WorkerConfig {
            model: &crate::tts::MODELS[0],
            program: "python3".into(),
            args: vec!["-u".into(), "-c".into(), script],
            startup_timeout: std::time::Duration::from_secs(10),
            request_timeout: std::time::Duration::from_secs(5),
        })
        .await
        .unwrap();
        let engine = Some(Arc::new(InferenceEngine::Tts(Box::new(tts))));
        use base64::Engine;
        let request_id = "00000000-0000-4000-8000-000000000001";
        let text = "Hello grid.";
        let payload = serde_json::json!({
            "protocol":crate::tts::PROTOCOL,"request_id":request_id,"model":crate::tts::MODEL_ID,
            "model_revision":crate::tts::MODEL_REVISION,"model_sha256":crate::tts::MODEL_SHA256,
            "voice":"af_heart","speed":"1.00",
            "input":{"encoding":"base64","bytes":text.len(),"data":base64::engine::general_purpose::STANDARD.encode(text)},
        });
        let reservation = crate::tts::ReservationBinding::parse_dispatch(&serde_json::json!({
            "enc": {}, "speech_reservation": {
                "protocol":crate::tts::PROTOCOL,"request_id":request_id,"model":crate::tts::MODEL_ID,
                "model_revision":crate::tts::MODEL_REVISION,"model_sha256":crate::tts::MODEL_SHA256,
                "voice":"af_heart","speed":"1.00","input_bytes":text.len()}
        }))
        .unwrap();
        let mut job = PendingJob {
            id: "00000000-0000-4000-8000-000000000002".into(),
            job_type: "speech".into(),
            model: Some(crate::tts::MODEL_ID.into()),
            input_payload: Some(payload),
        };
        assert_eq!(
            execute_speech(&engine, &job, &reservation)
                .await
                .unwrap_err(),
            "speech_input_invalid",
            "request id must equal the job id"
        );
        job.id = request_id.into();
        let mut wrong = reservation.clone();
        wrong.input_bytes += 1;
        assert_eq!(
            execute_speech(&engine, &job, &wrong).await.unwrap_err(),
            "speech_input_invalid",
            "byte count must equal the reservation"
        );
        job.model = Some(crate::stt::MODEL_ID.into());
        assert_eq!(
            execute_speech(&engine, &job, &reservation)
                .await
                .unwrap_err(),
            "speech_input_invalid"
        );
        job.model = Some(crate::tts::MODEL_ID.into());
        let (plaintext, usage) = execute_speech(&engine, &job, &reservation).await.unwrap();
        assert_eq!(usage["input_bytes"], text.len());
        let split = plaintext.iter().position(|b| *b == b'\n').unwrap();
        let header: serde_json::Value = serde_json::from_slice(&plaintext[..split]).unwrap();
        assert_eq!(header["job_id"], request_id);
        assert_eq!(header["voice"], "af_heart");
        assert_eq!(&plaintext[split + 5..split + 9], b"ftyp");
        // The same request id is never served twice by this node.
        assert_eq!(
            execute_speech(&engine, &job, &reservation)
                .await
                .unwrap_err(),
            "speech_input_invalid"
        );
        // A chat engine can never serve speech.
        assert_eq!(
            execute_speech(&None, &job, &reservation).await.unwrap_err(),
            "speech_runtime_failed"
        );
    }
}

#[cfg(test)]
mod media_price_cli_tests {
    use super::*;

    #[test]
    fn multiplier_converts_and_rounds() {
        assert_eq!(multiplier_to_ppm(1.0), Ok(1_000_000));
        assert_eq!(multiplier_to_ppm(1.25), Ok(1_250_000));
        assert_eq!(multiplier_to_ppm(0.5), Ok(500_000));
        assert_eq!(multiplier_to_ppm(2.0), Ok(2_000_000));
        assert_eq!(multiplier_to_ppm(1.0000004), Ok(1_000_000));
        assert_eq!(multiplier_to_ppm(1.0000006), Ok(1_000_001));
        // 1.1 * 1e6 is 1100000.0000000002 in f64; rounding must absorb it.
        assert_eq!(multiplier_to_ppm(1.1), Ok(1_100_000));
    }

    #[test]
    fn multiplier_rejects_out_of_bounds_and_non_finite() {
        assert!(multiplier_to_ppm(0.49).is_err());
        assert!(multiplier_to_ppm(2.01).is_err());
        assert!(multiplier_to_ppm(0.0).is_err());
        assert!(multiplier_to_ppm(-1.0).is_err());
        assert!(multiplier_to_ppm(f64::NAN).is_err());
        assert!(multiplier_to_ppm(f64::INFINITY).is_err());
    }

    #[test]
    fn parses_media_prices_body() {
        let body = serde_json::json!({
            "node_id": "n",
            "prices": [
                {
                    "model": "flux", "kind": "image", "enabled": false,
                    "reference": {"examples": [{"label": "512x512", "micro_usd": 1}, {"label": "1024x1024", "micro_usd": 6292}]},
                    "custom": {"price_mult_ppm": 1250000, "updated_at": "t"},
                    "effective": {"price_mult_ppm": 1250000, "examples": [{"label": "1024x1024", "reference_micro_usd": 6292, "price_micro_usd": 7865}]}
                },
                {"kind": "image"}
            ]
        });
        let rows = parse_media_prices(&body);
        assert_eq!(
            rows,
            vec![MediaPriceRow {
                model: "flux".into(),
                kind: "image".into(),
                enabled: false,
                mult_ppm: 1_250_000,
                custom: true,
                reference_micro: Some(6292),
                price_micro: Some(7865),
            }]
        );
        assert!(parse_media_prices(&serde_json::json!({})).is_empty());
    }

    #[test]
    fn parses_post_example_and_formats() {
        let resp = serde_json::json!({"examples": [{"label": "1024x1024", "price_micro_usd": 7865}]});
        assert_eq!(parse_post_example(&resp), Some(7865));
        assert_eq!(parse_post_example(&serde_json::json!({})), None);
        assert_eq!(fmt_micro_usd(Some(6292)), "$0.0063");
        assert_eq!(fmt_micro_usd(None), "n/a");
    }
}

#[cfg(test)]
mod login_race_tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("sgl-login-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn a_second_login_is_refused_while_the_first_is_waiting() {
        let dir = temp_dir("lock");
        let first = LoginLock::acquire(&dir).expect("first login takes the lock");
        let second = LoginLock::acquire(&dir);
        assert!(second.is_err(), "a second login must not run at the same time");
        assert!(second.err().unwrap().contains("already in progress"));
        drop(first);
        assert!(LoginLock::acquire(&dir).is_ok(), "the lock is released when the login ends");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_crashed_logins_old_lock_does_not_block_forever() {
        let dir = temp_dir("stale");
        let lock_path = dir.join("login.lock");
        std::fs::write(&lock_path, "99999\n").unwrap();
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(LOGIN_LOCK_STALE_SECS + 60);
        let file = std::fs::OpenOptions::new().write(true).open(&lock_path).unwrap();
        file.set_modified(old).unwrap();
        assert!(LoginLock::acquire(&dir).is_ok(), "a lock older than the login session is a leftover");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_saved_key_is_the_registered_key_and_nothing_is_written_before_registration() {
        let dir = temp_dir("key");
        let kp_path = config::keypair_path(&dir);
        let registered = NodeKeypair::generate();
        // Generating a key (what login does first) must not touch the disk.
        let _other = NodeKeypair::generate();
        assert!(!kp_path.exists(), "no key file may exist until the Grid registered the key");
        save_registered_keypair(&registered, &kp_path).expect("saves and verifies");
        assert_eq!(
            NodeKeypair::load(&kp_path).unwrap().public_key_bs58(),
            registered.public_key_bs58()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
