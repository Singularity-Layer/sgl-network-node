//! Upstream mode (`sgl start --upstream`): the node serves Grid chat jobs by passing them to a
//! provider's OpenAI-compatible API instead of running a local model. See docs/UPSTREAM.md.
//!
//! Rules this module holds (API nodes contract, "Way 2"):
//! - The provider key is read from an environment variable on the provider's machine. It lives
//!   only inside the HTTP client as a sensitive header: never logged, never written to disk,
//!   never sent to the orchestrator, never shown by `Debug`.
//! - `https://` only, unless the host is loopback (local tests).
//! - Upstream 401/403: stop taking jobs and say "upstream key rejected". 429/5xx: fail that job.
//! - Errors returned from here can reach the orchestrator (fail_job reasons), so they carry a
//!   status code at most, never an upstream response body (a provider may echo the key).

use crate::inference::{InferenceResult, StreamEvent};
use reqwest::{header, Client, StatusCode, Url};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Most models one upstream node may serve (same cap as a dashboard API node).
pub const MAX_MODELS: usize = 8;
const MAX_URL_LEN: usize = 2048;
/// How long a health answer is reused. The heartbeat asks every few seconds; the provider
/// should see one cheap GET /models a minute, not one per heartbeat.
const HEALTH_TTL: Duration = Duration::from_secs(60);
const HEALTH_TIMEOUT: Duration = Duration::from_secs(15);
/// Plain message for the orchestrator's 403 `{code:'upstream_invite_only'}`.
pub const INVITE_ONLY_MESSAGE: &str =
    "Upstream mode is invite-only for now. Ask the Singularity Layer team to enable your wallet.";
/// Error text used for every refusal after the key was rejected.
const KEY_REJECTED: &str = "upstream key rejected";

/// One served model: the Grid catalog id and the name the provider's API uses for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRoute {
    pub grid: String,
    pub upstream: String,
}

/// Parse one `--model <grid id>[=<upstream id>]`.
pub fn parse_model_arg(raw: &str) -> Result<ModelRoute, String> {
    let (grid, upstream) = match raw.split_once('=') {
        Some((g, u)) => (g.trim(), u.trim()),
        None => (raw.trim(), raw.trim()),
    };
    let ok = |s: &str| {
        !s.is_empty() && s.len() <= 200 && !s.chars().any(|c| c.is_whitespace() || c.is_control())
    };
    if !ok(grid) {
        return Err(format!(
            "--model {raw:?}: the Grid model id is empty or has spaces"
        ));
    }
    if !ok(upstream) {
        return Err(format!(
            "--model {raw:?}: the upstream model name is empty or has spaces"
        ));
    }
    Ok(ModelRoute {
        grid: grid.to_string(),
        upstream: upstream.to_string(),
    })
}

/// Parse every `--model` flag: at least one, at most MAX_MODELS, no Grid id twice.
pub fn parse_models(raw: &[String]) -> Result<Vec<ModelRoute>, String> {
    if raw.is_empty() {
        return Err(
            "--upstream needs at least one --model <grid model id>[=<upstream name>]".into(),
        );
    }
    if raw.len() > MAX_MODELS {
        return Err(format!("--upstream serves at most {MAX_MODELS} models"));
    }
    let mut out: Vec<ModelRoute> = Vec::with_capacity(raw.len());
    for r in raw {
        let route = parse_model_arg(r)?;
        if out.iter().any(|m| m.grid.eq_ignore_ascii_case(&route.grid)) {
            return Err(format!("--model {} is listed twice", route.grid));
        }
        out.push(route);
    }
    Ok(out)
}

/// Check and normalise the upstream base URL (e.g. `https://api.example.com/v1`).
/// https only, unless the host is loopback. No userinfo, query or fragment: those are where
/// a key would hide, and this URL is printed in logs.
pub fn validate_base_url(raw: &str) -> Result<String, String> {
    let raw = raw.trim();
    if raw.len() > MAX_URL_LEN {
        return Err("--upstream URL is too long".into());
    }
    let url = Url::parse(raw).map_err(|_| "--upstream is not a valid URL".to_string())?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(
            "--upstream must not contain a user name or password; pass the key with --key-env"
                .into(),
        );
    }
    if url.query().is_some() || url.fragment().is_some() {
        return Err(
            "--upstream must not have a query string or fragment; pass the key with --key-env"
                .into(),
        );
    }
    let host = url
        .host_str()
        .filter(|h| !h.is_empty())
        .ok_or_else(|| "--upstream has no host".to_string())?;
    let loopback = match host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .parse::<std::net::IpAddr>()
    {
        Ok(ip) => ip.is_loopback(),
        Err(_) => host.eq_ignore_ascii_case("localhost"),
    };
    match url.scheme() {
        "https" => {}
        "http" if loopback => {}
        _ => {
            return Err(
                "--upstream must be an https:// URL (http:// is allowed only for localhost)".into(),
            )
        }
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

/// The provider API key. Deliberately not `Clone`, `Display` or `Serialize`; `Debug` redacts.
pub struct UpstreamKey(String);

impl UpstreamKey {
    /// Read the key from the named environment variable. Errors name the variable, never a value.
    pub fn from_env(var: &str) -> Result<Self, String> {
        let valid_name = !var.is_empty()
            && var.len() <= 128
            && var.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid_name {
            return Err("--key-env takes the NAME of an environment variable (letters, digits, _), not the key itself".into());
        }
        Self::from_value(std::env::var(var).ok(), var)
    }

    fn from_value(value: Option<String>, var: &str) -> Result<Self, String> {
        let var = display_var(var);
        let key = value.map(|v| v.trim().to_string()).unwrap_or_default();
        if key.is_empty() {
            return Err(format!("environment variable {var} is not set or is empty"));
        }
        if key.len() > 4096 || key.chars().any(|c| c.is_control() || c == ' ') {
            return Err(format!(
                "environment variable {var} does not hold a usable API key"
            ));
        }
        Ok(Self(key))
    }

    fn header_value(&self) -> Result<header::HeaderValue, String> {
        let mut v = header::HeaderValue::from_str(&format!("Bearer {}", self.0))
            .map_err(|_| "the API key cannot be sent as a header".to_string())?;
        v.set_sensitive(true);
        Ok(v)
    }
}

impl std::fmt::Debug for UpstreamKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UpstreamKey(<redacted>)")
    }
}

/// How a `--key-env` name is shown in messages. Real variable names are UPPER_CASE; a value
/// with lowercase letters is most likely a key pasted where the name goes (e.g. `gsk_...`,
/// which passes the name check), so it is never echoed.
fn display_var(var: &str) -> String {
    let looks_like_a_name = var.len() <= 64
        && var
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
    if looks_like_a_name {
        format!("${var}")
    } else {
        "named by --key-env".to_string()
    }
}

/// Clamp provider-reported usage to what this request can have used. The provider (often the
/// node operator) reports usage and the Grid bills from it, so an inflated count must never
/// bill: completion is capped at the request's max_tokens, prompt at its size in bytes (a
/// token always covers at least one byte) plus room for the chat template's own tokens.
#[derive(Clone, Copy)]
struct UsageCap {
    prompt: u32,
    completion: Option<u32>,
}

impl UsageCap {
    fn new(
        messages: &serde_json::Value,
        tools: Option<&serde_json::Value>,
        max_tokens: i32,
    ) -> Self {
        let bytes = messages.to_string().len() + tools.map(|t| t.to_string().len()).unwrap_or(0);
        Self {
            prompt: u32::try_from(bytes).unwrap_or(u32::MAX).saturating_add(512),
            completion: u32::try_from(max_tokens).ok().filter(|m| *m > 0),
        }
    }

    fn prompt(&self, reported: u32) -> u32 {
        reported.min(self.prompt)
    }

    fn completion(&self, reported: u32) -> u32 {
        self.completion.map_or(reported, |cap| reported.min(cap))
    }
}

/// Everything `sgl start --upstream` was given, checked.
#[derive(Debug)]
pub struct UpstreamConfig {
    pub base_url: String,
    pub key_env: String,
    pub key: UpstreamKey,
    pub models: Vec<ModelRoute>,
}

impl UpstreamConfig {
    pub fn from_flags(url: &str, key_env: &str, models: &[String]) -> Result<Self, String> {
        Ok(Self {
            base_url: validate_base_url(url)?,
            key_env: key_env.to_string(),
            key: UpstreamKey::from_env(key_env)?,
            models: parse_models(models)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Probe {
    Up,
    Down,
    KeyRejected,
}

/// Map an upstream HTTP status to a job error. Never includes the response body.
fn status_error(status: StatusCode) -> String {
    match status.as_u16() {
        401 | 403 => KEY_REJECTED.to_string(),
        429 => "upstream rate limited (429)".to_string(),
        300..=399 => format!("upstream redirect refused ({})", status.as_u16()),
        500..=599 => format!("upstream error ({})", status.as_u16()),
        code => format!("upstream rejected the request ({code})"),
    }
}

pub struct UpstreamEngine {
    client: Client,
    base_url: String,
    key_env: String,
    models: Vec<ModelRoute>,
    key_rejected: AtomicBool,
    health: Mutex<Option<(Instant, bool)>>,
}

impl std::fmt::Debug for UpstreamEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpstreamEngine")
            .field("base_url", &self.base_url)
            .field("key_env", &display_var(&self.key_env))
            .field("models", &self.models)
            .field("key_rejected", &self.key_rejected)
            .finish_non_exhaustive()
    }
}

impl UpstreamEngine {
    /// Build the client (the key goes into it and nowhere else) without any network call.
    pub fn new(cfg: UpstreamConfig) -> Result<Self, String> {
        let mut headers = header::HeaderMap::new();
        headers.insert(header::AUTHORIZATION, cfg.key.header_value()?);
        drop(cfg.key);
        let client = Client::builder()
            .default_headers(headers)
            // Never follow a redirect: the key must only go to the URL the provider gave.
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(10))
            // Per-read, not total: a long streamed answer must not be cut off.
            .read_timeout(Duration::from_secs(120))
            .build()
            .map_err(|_| "could not build the upstream HTTP client".to_string())?;
        Ok(Self {
            client,
            base_url: cfg.base_url,
            key_env: cfg.key_env,
            models: cfg.models,
            key_rejected: AtomicBool::new(false),
            health: Mutex::new(None),
        })
    }

    /// Build and probe once. A rejected key stops the start (nothing to serve); an unreachable
    /// upstream does not: the node starts unhealthy and advertises once the upstream answers.
    pub async fn start(cfg: UpstreamConfig) -> Result<Self, String> {
        let engine = Self::new(cfg)?;
        tracing::info!(
            "Upstream mode: {} serving {}",
            engine.base_url,
            engine
                .models
                .iter()
                .map(|m| if m.grid == m.upstream {
                    m.grid.clone()
                } else {
                    format!("{} (as {})", m.grid, m.upstream)
                })
                .collect::<Vec<_>>()
                .join(", ")
        );
        match engine.probe().await {
            Probe::Up => tracing::info!("Upstream reachable"),
            Probe::Down => tracing::warn!(
                "Upstream not reachable yet: the node will not take jobs until it answers"
            ),
            Probe::KeyRejected => {
                return Err(format!(
                    "{KEY_REJECTED}: check the key in {} and the --upstream URL",
                    display_var(&engine.key_env)
                ))
            }
        }
        Ok(engine)
    }

    pub fn grid_models(&self) -> Vec<String> {
        self.models.iter().map(|m| m.grid.clone()).collect()
    }

    pub fn key_rejected(&self) -> bool {
        self.key_rejected.load(Ordering::Relaxed)
    }

    /// Pick the route for a job's model. None (an internal probe) uses the first model.
    fn route(&self, grid_model: Option<&str>) -> Result<&ModelRoute, String> {
        match grid_model.map(str::trim).filter(|m| !m.is_empty()) {
            None => self
                .models
                .first()
                .ok_or_else(|| "no model configured".to_string()),
            Some(m) => self
                .models
                .iter()
                .find(|r| r.grid.eq_ignore_ascii_case(m))
                .ok_or_else(|| "model not served by this upstream node".to_string()),
        }
    }

    /// Record a status from ANY upstream call. 401/403 stops the node taking jobs, for good:
    /// the key comes from the environment at start, so only a restart can bring a new one.
    fn note_status(&self, status: StatusCode) {
        if matches!(status.as_u16(), 401 | 403) && !self.key_rejected.swap(true, Ordering::SeqCst) {
            tracing::error!(
                "{KEY_REJECTED} (HTTP {}): this node stopped taking jobs. Fix the key in {} and restart `sgl start --upstream`.",
                status.as_u16(),
                display_var(&self.key_env)
            );
        }
    }

    async fn probe(&self) -> Probe {
        let models_url = format!("{}/models", self.base_url);
        match self
            .client
            .get(&models_url)
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => return Probe::Up,
            Ok(r) if matches!(r.status().as_u16(), 401 | 403) => {
                self.note_status(r.status());
                return Probe::KeyRejected;
            }
            Ok(r) if r.status() == StatusCode::TOO_MANY_REQUESTS => return Probe::Up,
            _ => {}
        }
        // Some providers have no /models. Fall back to the smallest real call: a 1-token chat.
        let Ok(route) = self.route(None) else {
            return Probe::Down;
        };
        let body = serde_json::json!({
            "model": route.upstream,
            "messages": [{"role": "user", "content": "ping"}],
            "max_tokens": 1,
            "stream": false,
        });
        match self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(&body)
            .timeout(HEALTH_TIMEOUT)
            .send()
            .await
        {
            Ok(r) if r.status().is_success() => Probe::Up,
            Ok(r) if r.status() == StatusCode::TOO_MANY_REQUESTS => Probe::Up,
            Ok(r) if matches!(r.status().as_u16(), 401 | 403) => {
                self.note_status(r.status());
                Probe::KeyRejected
            }
            Ok(r) => {
                tracing::warn!(
                    "upstream health check failed (HTTP {})",
                    r.status().as_u16()
                );
                Probe::Down
            }
            Err(e) => {
                tracing::warn!("upstream health check failed: {}", e.without_url());
                Probe::Down
            }
        }
    }

    fn remember(&self, healthy: bool) {
        *self.health.lock().unwrap_or_else(|p| p.into_inner()) = Some((Instant::now(), healthy));
    }

    /// Heartbeat health. A rejected key is permanently unhealthy (no models advertised, so the
    /// orchestrator sends no jobs). Otherwise the last answer is reused for HEALTH_TTL.
    pub async fn is_healthy(&self) -> bool {
        if self.key_rejected() {
            return false;
        }
        let cached = *self.health.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((at, healthy)) = cached {
            if at.elapsed() < HEALTH_TTL {
                return healthy;
            }
        }
        let healthy = self.probe().await == Probe::Up;
        self.remember(healthy);
        healthy
    }

    /// "Restart" for the heartbeat supervisor: there is no process to bounce, so re-probe now.
    pub async fn restart(&self) -> Result<(), String> {
        if self.key_rejected() {
            return Err(KEY_REJECTED.into());
        }
        let healthy = self.probe().await == Probe::Up;
        self.remember(healthy);
        if healthy {
            Ok(())
        } else {
            Err("upstream still not reachable".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn request_body(
        &self,
        route: &ModelRoute,
        messages: serde_json::Value,
        temperature: f64,
        max_tokens: i32,
        stream: bool,
        tools: Option<serde_json::Value>,
        tool_choice: Option<serde_json::Value>,
    ) -> serde_json::Value {
        let mut body = serde_json::json!({
            "model": route.upstream,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        });
        if stream {
            body["stream_options"] = serde_json::json!({ "include_usage": true });
        }
        if let Some(t) = tools {
            body["tools"] = t;
        }
        if let Some(tc) = tool_choice {
            body["tool_choice"] = tc;
        }
        body
    }

    /// POST one chat request and check the status. Errors carry a status code at most.
    async fn send(&self, body: &serde_json::Value) -> Result<reqwest::Response, String> {
        if self.key_rejected() {
            return Err(KEY_REJECTED.into());
        }
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base_url))
            .json(body)
            .send()
            .await
            .map_err(|e| {
                let transient = e.is_timeout() || e.is_connect();
                tracing::warn!("upstream request failed: {}", e.without_url());
                if transient {
                    "upstream unavailable; retry shortly".to_string()
                } else {
                    "upstream request failed".to_string()
                }
            })?;
        let status = resp.status();
        if status.is_success() {
            return Ok(resp);
        }
        self.note_status(status);
        if status.is_server_error() {
            tracing::warn!(
                "upstream returned HTTP {}: failing this job only",
                status.as_u16()
            );
        }
        Err(status_error(status))
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion(
        &self,
        grid_model: Option<&str>,
        messages: serde_json::Value,
        temperature: f64,
        max_tokens: i32,
        tools: Option<serde_json::Value>,
        tool_choice: Option<serde_json::Value>,
    ) -> Result<InferenceResult, String> {
        let route = self.route(grid_model)?;
        let cap = UsageCap::new(&messages, tools.as_ref(), max_tokens);
        let body = self.request_body(
            route,
            messages,
            temperature,
            max_tokens,
            false,
            tools,
            tool_choice,
        );
        let resp = self.send(&body).await?;
        let mut out = crate::chat_wire::read_completion(resp, route.grid.clone())
            .await
            .map_err(|_| "upstream returned an unreadable completion".to_string())?;
        out.prompt_tokens = cap.prompt(out.prompt_tokens);
        out.completion_tokens = cap.completion(out.completion_tokens);
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn chat_completion_stream(
        &self,
        grid_model: Option<&str>,
        messages: serde_json::Value,
        tools: Option<serde_json::Value>,
        tool_choice: Option<serde_json::Value>,
        temperature: f64,
        max_tokens: i32,
        tx: tokio::sync::mpsc::Sender<StreamEvent>,
    ) -> Result<(), String> {
        let route = self.route(grid_model)?;
        let cap = UsageCap::new(&messages, tools.as_ref(), max_tokens);
        let body = self.request_body(
            route,
            messages,
            temperature,
            max_tokens,
            true,
            tools,
            tool_choice,
        );
        let resp = self.send(&body).await?;
        // Relay through a clamp: the same events, with token counts capped (see UsageCap).
        let (inner_tx, mut inner_rx) = tokio::sync::mpsc::channel::<StreamEvent>(64);
        let relay = crate::chat_wire::relay_stream(resp, inner_tx);
        let forward = async move {
            let mut delta_tokens: u32 = 0;
            while let Some(ev) = inner_rx.recv().await {
                let ev = match ev {
                    StreamEvent::Delta { text, tokens } => {
                        let allowed = cap.completion(delta_tokens.saturating_add(tokens));
                        let tokens = allowed.saturating_sub(delta_tokens);
                        delta_tokens = allowed;
                        StreamEvent::Delta { text, tokens }
                    }
                    StreamEvent::Done {
                        prompt_tokens,
                        completion_tokens,
                    } => StreamEvent::Done {
                        prompt_tokens: cap.prompt(prompt_tokens),
                        completion_tokens: cap.completion(completion_tokens),
                    },
                    other => other,
                };
                if tx.send(ev).await.is_err() {
                    // Consumer gone: dropping inner_rx makes the relay stop reading too.
                    return;
                }
            }
        };
        let (relayed, ()) = tokio::join!(relay, forward);
        // Stream errors reach the orchestrator; a reqwest error text carries the provider URL.
        relayed.map_err(|e| {
            tracing::warn!("upstream stream failed: {e}");
            "upstream stream failed".to_string()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_flag_maps_grid_id_to_upstream_name() {
        assert_eq!(
            parse_model_arg("gpt-oss-120b=openai/gpt-oss-120b").unwrap(),
            ModelRoute {
                grid: "gpt-oss-120b".into(),
                upstream: "openai/gpt-oss-120b".into()
            }
        );
        // No `=`: the provider uses the Grid id.
        let same = parse_model_arg("llama-3.3-70b").unwrap();
        assert_eq!(same.grid, "llama-3.3-70b");
        assert_eq!(same.upstream, "llama-3.3-70b");
        // Only the first `=` splits.
        assert_eq!(parse_model_arg("a=b=c").unwrap().upstream, "b=c");
        for bad in ["", "=x", "x=", "a b", "x=a b", " = "] {
            assert!(parse_model_arg(bad).is_err(), "{bad:?} must be refused");
        }
    }

    #[test]
    fn model_list_needs_one_caps_at_eight_and_refuses_duplicates() {
        assert!(parse_models(&[]).is_err());
        let nine: Vec<String> = (0..9).map(|i| format!("m{i}")).collect();
        assert!(parse_models(&nine).is_err());
        assert_eq!(parse_models(&nine[..8]).unwrap().len(), 8);
        assert!(parse_models(&["a".into(), "A=b".into()]).is_err());
    }

    #[test]
    fn url_guard_allows_https_and_loopback_http_only() {
        assert_eq!(
            validate_base_url("https://api.example.com/v1/").unwrap(),
            "https://api.example.com/v1"
        );
        assert!(validate_base_url("http://127.0.0.1:9000/v1").is_ok());
        assert!(validate_base_url("http://localhost:9000/v1").is_ok());
        assert!(validate_base_url("http://[::1]:9000/v1").is_ok());
        for bad in [
            "http://api.example.com/v1",
            "http://10.0.0.5/v1",
            "http://127.0.0.1.example.com/v1",
            "ftp://api.example.com",
            "https://user:pass@api.example.com/v1",
            "https://api.example.com/v1?key=abc",
            "https://api.example.com/v1#frag",
            "not a url",
            "",
        ] {
            assert!(validate_base_url(bad).is_err(), "{bad:?} must be refused");
        }
        let long = format!("https://a.example.com/{}", "x".repeat(MAX_URL_LEN));
        assert!(validate_base_url(&long).is_err());
    }

    const SECRET: &str = "sk-test-DO-NOT-LEAK-1234567890";

    #[test]
    fn key_never_shows_in_debug_output() {
        let key = UpstreamKey::from_value(Some(SECRET.into()), "PROVIDER_KEY").unwrap();
        assert!(!format!("{key:?}").contains(SECRET));
        let cfg = UpstreamConfig {
            base_url: "https://api.example.com/v1".into(),
            key_env: "PROVIDER_KEY".into(),
            key,
            models: parse_models(&["m".into()]).unwrap(),
        };
        let cfg_dbg = format!("{cfg:?} {cfg:#?}");
        assert!(!cfg_dbg.contains(SECRET), "{cfg_dbg}");
        let engine = UpstreamEngine::new(cfg).unwrap();
        let dbg = format!("{engine:?} {engine:#?} {:?}", engine.client);
        assert!(!dbg.contains(SECRET), "{dbg}");
        assert!(!dbg.contains("sk-test"), "{dbg}");
    }

    #[test]
    fn key_env_takes_a_name_and_errors_never_echo_a_value() {
        // A key pasted where the NAME goes is refused without echoing it.
        let err = UpstreamKey::from_env("sk-abc.def-123").unwrap_err();
        assert!(!err.contains("sk-abc"));
        let err = UpstreamKey::from_value(None, "MISSING_VAR").unwrap_err();
        assert!(err.contains("MISSING_VAR"));
        let err = UpstreamKey::from_value(Some("bad\nkey".into()), "V").unwrap_err();
        assert!(!err.contains("bad"));
        assert!(UpstreamKey::from_value(Some("  ".into()), "V").is_err());
    }

    #[test]
    fn provider_usage_is_capped_to_what_the_request_allows() {
        let msgs = serde_json::json!([{"role": "user", "content": "hi"}]);
        let cap = UsageCap::new(&msgs, None, 16);
        assert_eq!(cap.completion(10), 10);
        assert_eq!(cap.completion(1_000_000), 16);
        assert_eq!(cap.prompt(3), 3);
        let prompt_cap = msgs.to_string().len() as u32 + 512;
        assert_eq!(cap.prompt(u32::MAX), prompt_cap);
        // No max_tokens (0 / negative): completion is not capped here.
        assert_eq!(UsageCap::new(&msgs, None, 0).completion(500), 500);
        // Tools count toward the prompt size.
        let tools =
            serde_json::json!([{"type": "function", "function": {"name": "x".repeat(2000)}}]);
        assert!(UsageCap::new(&msgs, Some(&tools), 16).prompt(u32::MAX) > prompt_cap + 2000);
    }

    #[test]
    fn a_key_pasted_as_the_env_name_is_never_echoed() {
        assert_eq!(display_var("OPENAI_API_KEY"), "$OPENAI_API_KEY");
        assert!(!display_var("gsk_live1234567890abcdef").contains("gsk"));
        let err = UpstreamKey::from_value(None, "gsk_live1234567890abcdef").unwrap_err();
        assert!(!err.contains("gsk_live"), "{err}");
    }

    #[test]
    fn job_errors_carry_a_status_never_a_body() {
        assert_eq!(status_error(StatusCode::UNAUTHORIZED), KEY_REJECTED);
        assert_eq!(status_error(StatusCode::FORBIDDEN), KEY_REJECTED);
        assert_eq!(
            status_error(StatusCode::TOO_MANY_REQUESTS),
            "upstream rate limited (429)"
        );
        assert_eq!(
            status_error(StatusCode::BAD_GATEWAY),
            "upstream error (502)"
        );
        assert_eq!(
            status_error(StatusCode::FOUND),
            "upstream redirect refused (302)"
        );
        assert_eq!(
            status_error(StatusCode::BAD_REQUEST),
            "upstream rejected the request (400)"
        );
    }

    #[test]
    fn routes_by_grid_id_and_maps_the_request_model() {
        let engine = UpstreamEngine::new(UpstreamConfig {
            base_url: "https://api.example.com/v1".into(),
            key_env: "K".into(),
            key: UpstreamKey::from_value(Some("k".into()), "K").unwrap(),
            models: parse_models(&["grid-a=prov/a".into(), "grid-b".into()]).unwrap(),
        })
        .unwrap();
        assert_eq!(engine.route(None).unwrap().grid, "grid-a");
        assert_eq!(engine.route(Some("GRID-B")).unwrap().upstream, "grid-b");
        assert!(engine.route(Some("other")).is_err());
        let route = engine.route(Some("grid-a")).unwrap();
        let body = engine.request_body(route, serde_json::json!([]), 0.5, 16, true, None, None);
        assert_eq!(body["model"], "prov/a");
        assert_eq!(body["stream"], true);
        assert_eq!(body["stream_options"]["include_usage"], true);
        assert!(body.get("tools").is_none());
        let plain = engine.request_body(route, serde_json::json!([]), 0.5, 16, false, None, None);
        assert!(plain.get("stream_options").is_none());
    }
}
