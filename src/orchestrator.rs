use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::sync::RwLock;
use std::time::Duration;

use crate::tee::TeeCapabilities;

/// Percent-encode a value used as a single URL path segment. node_id/job_id come
/// from the orchestrator, but we never want a stray '/', '?', or '#' to silently
/// reshape the request path.
/// True only if the URL's HOST (not a substring) is loopback. Parses the authority
/// so `http://localhost.evil.test` or `http://x/?u=localhost` are NOT treated as local.
fn is_loopback_url(url: &str) -> bool {
    let after = match url.split_once("://") {
        Some((_, rest)) => rest,
        None => return false,
    };
    // authority = up to the first '/', '?', or '#'
    let authority = after.split(['/', '?', '#']).next().unwrap_or("");
    // strip any userinfo ("user:pass@")
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    // strip port, handling bracketed IPv6 ([::1]:port)
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host == "localhost" || host == "127.0.0.1" || host == "::1"
}

fn enc_seg(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

pub struct OrchestratorClient {
    client: Client,
    base_url: String,
    auth_token: RwLock<Option<String>>,
}

#[derive(Serialize)]
struct RegisterRequest {
    wallet_address: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    registration_code: Option<String>,
    tee_type: String,
    available_models: Vec<String>,
    public_key: String,
    cpu_cores: u32,
    ram_gb: f64,
    gpu_model: String,
    supported_runtimes: Vec<String>,
    /// "upstream" for `sgl start --upstream`; omitted for a normal node (byte-identical body).
    #[serde(skip_serializing_if = "Option::is_none")]
    node_kind: Option<String>,
}

#[derive(Serialize)]
struct DeviceStartRequest {}

#[derive(Deserialize)]
pub struct DeviceStartResponse {
    pub device_code: String,
    pub user_code: String,
    pub verify_url: String,
    #[serde(default = "default_interval")]
    pub interval: u64,
    #[serde(default)]
    pub expires_in: u64,
}

fn default_interval() -> u64 {
    3
}

#[derive(Serialize)]
struct DevicePollRequest {
    device_code: String,
}

#[derive(Deserialize)]
pub struct DevicePollResponse {
    pub status: String,
    #[serde(default)]
    pub registration_code: Option<String>,
    #[serde(default)]
    pub wallet_address: Option<String>,
}

#[derive(Deserialize)]
pub struct RegisterResponse {
    pub node_id: String,
    pub auth_token: String,
}

#[derive(Serialize)]
struct HeartbeatRequest {
    current_load: f64,
    available_models: Vec<String>,
    // Node's X25519 key for E2E-encrypted prompts (sent every heartbeat so the
    // orchestrator always has the current key without a separate attest step).
    #[serde(skip_serializing_if = "Option::is_none")]
    encryption_public_key: Option<String>,
    // #94: ed25519 signature binding the X25519 key above to this node's identity
    // (node_id + ed25519 + x25519 + key_version). The orchestrator stores + relays it
    // so clients can verify they're sealing to the genuine node (anti-MITM).
    #[serde(skip_serializing_if = "Option::is_none")]
    encryption_public_key_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    key_version: Option<u32>,
    // E2E v3: ML-KEM-768 public key (base64) + keybind v2 signature. Absent on nodes
    // without the key (or SGL_E2E_V3=0), which the orchestrator reads as "v2 only".
    #[serde(skip_serializing_if = "Option::is_none")]
    encryption_kem_public_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    encryption_kem_key_signature: Option<String>,
    // Feature capabilities the orchestrator uses for routing (e.g. only route
    // streaming requests to nodes that advertise `streaming: true`).
    capabilities: NodeCapabilities,
    // #119: ids of jobs this node is ACTUALLY processing right now. The orchestrator
    // terminalizes any dispatched job NOT in this set (a ghost) and frees the slot.
    // Always sent (even empty) so an idle node clears its ghosts.
    active_job_ids: Vec<String>,
    // sha256 of the running sgl binary. Sent every heartbeat so the orchestrator
    // always knows which build is ACTUALLY serving (the attest-time hash goes stale
    // the moment `sgl update` swaps the binary out from under a live process). The
    // orchestrator refreshes node metadata + re-gates against the allowlist on this.
    #[serde(skip_serializing_if = "Option::is_none")]
    binary_hash: Option<String>,
    // Continuous-batching capacity: how many requests this node serves in parallel
    // (llama-server --parallel N). The orchestrator persists this to max_concurrent_jobs
    // so its capacity gate dispatches up to N concurrent jobs to this node.
    max_concurrent_jobs: u32,
    // Routing telemetry (runtime, accelerator, engine state, slot use, recent speed). ONE
    // additive top-level object so an orchestrator that doesn't know it ignores it entirely.
    // Deliberately NOT inside `capabilities` (persisted wholesale into metadata on change, so
    // volatile values would be stored stale) and NOT in `current_load` (compared for heartbeat
    // coalescing, so a changing value would force a DB write every beat). See telemetry.rs.
    #[serde(skip_serializing_if = "Option::is_none")]
    telemetry: Option<crate::telemetry::HeartbeatTelemetry>,
    // Mac step 1 (2026-10-30): Secure Enclave identity key + its two bind signatures (see
    // se_identity.rs). Record-only on the orchestrator; omitted entirely when absent, so an
    // orchestrator that does not know these fields ignores them.
    #[serde(skip_serializing_if = "Option::is_none")]
    se_public_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    se_bind_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    se_bind_ed25519_signature: Option<String>,
}

#[derive(Serialize)]
struct NodeCapabilities {
    #[serde(flatten, skip_serializing_if = "Option::is_none")]
    embedding: Option<crate::eg2::Capabilities>,
    #[serde(rename = "transcription", skip_serializing_if = "Option::is_none")]
    stt: Option<crate::stt::Capabilities>,
    #[serde(rename = "speech", skip_serializing_if = "Option::is_none")]
    tts: Option<crate::tts::Capabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    image: Option<crate::image::Capabilities>,
    #[serde(skip_serializing_if = "Option::is_none")]
    video: Option<crate::video::Capabilities>,
    streaming: bool,
    // This build forwards `tools` on the STREAM path and emits tool-call deltas. A routing
    // hint only — correctness comes from the per-chunk `fmt` tag, so a stale value here can
    // never corrupt a stream (worst case: a pre-commit fallback to the buffered path).
    streaming_tools: bool,
    // Context window this node serves with (llama-server -c). The grid uses it to
    // size the pre-dispatch prompt check per node instead of assuming a default.
    context_size: u32,
    // Modality this node serves: "chat" (default, omitted) or "embedding" (#231). Lets the
    // orchestrator split embedding vs chat routing + surface embeddings separately in /v1/models.
    #[serde(skip_serializing_if = "Option::is_none")]
    kind: Option<String>,
    // Native embedding dimension when kind == "embedding" (else omitted).
    #[serde(skip_serializing_if = "Option::is_none")]
    dim: Option<u32>,
    // Vision (multimodal): Some(true) when this node serves an mmproj model and can accept
    // image inputs. Omitted for text/embedding nodes so the orchestrator only routes image
    // requests to a vision-capable node.
    #[serde(skip_serializing_if = "Option::is_none")]
    vision: Option<bool>,
    // Which inference engine is actually running: "inprocess" (plaintext never leaves this
    // process) or "server" (plaintext crosses an unauthenticated 127.0.0.1 socket to a
    // llama-server child, where the OPERATOR can read it). The orchestrator needs this to
    // avoid routing confidential traffic onto the exposed path — it has no other way to know.
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<String>,
}

fn eg2_capabilities(embedding: Option<crate::eg2::Capabilities>) -> NodeCapabilities {
    let ready = embedding.is_some();
    NodeCapabilities {
        embedding,
        stt: None,
        tts: None,
        image: None,
        video: None,
        streaming: false,
        streaming_tools: false,
        context_size: 8192,
        kind: ready.then(|| "embedding".into()),
        dim: ready.then_some(768),
        vision: None,
        engine: Some("embedding-worker".into()),
    }
}

/// Both heartbeat transports use one manifest and remove it immediately on worker death.
pub fn eg2_capability_wire(embedding: Option<crate::eg2::Capabilities>) -> serde_json::Value {
    serde_json::to_value(eg2_capabilities(embedding)).expect("finite capability manifest")
}

fn stt_node_capabilities(stt: Option<crate::stt::Capabilities>) -> NodeCapabilities {
    let ready = stt.is_some();
    NodeCapabilities {
        embedding: None,
        stt,
        tts: None,
        image: None,
        video: None,
        streaming: false,
        streaming_tools: false,
        context_size: 0,
        kind: ready.then(|| "transcription".into()),
        dim: None,
        vision: None,
        engine: Some("stt-worker".into()),
    }
}

fn tts_node_capabilities(tts: Option<crate::tts::Capabilities>) -> NodeCapabilities {
    let ready = tts.is_some();
    NodeCapabilities {
        embedding: None,
        stt: None,
        tts,
        image: None,
        video: None,
        streaming: false,
        streaming_tools: false,
        context_size: 0,
        kind: ready.then(|| "speech".into()),
        dim: None,
        vision: None,
        engine: Some("tts-worker".into()),
    }
}

fn image_node_capabilities(image: Option<crate::image::Capabilities>) -> NodeCapabilities {
    let ready = image.is_some();
    NodeCapabilities {
        embedding: None,
        stt: None,
        tts: None,
        image,
        video: None,
        streaming: false,
        streaming_tools: false,
        context_size: 0,
        kind: ready.then(|| "image".into()),
        dim: None,
        vision: None,
        engine: Some(crate::image::ENGINE_LABEL.into()),
    }
}

fn video_node_capabilities(video: Option<crate::video::Capabilities>) -> NodeCapabilities {
    let ready = video.is_some();
    NodeCapabilities {
        embedding: None,
        stt: None,
        tts: None,
        image: None,
        video,
        streaming: false,
        streaming_tools: false,
        context_size: 0,
        kind: ready.then(|| "video".into()),
        dim: None,
        vision: None,
        engine: Some(crate::video::ENGINE_LABEL.into()),
    }
}

/// Video (Grid text-to-video) manifest, nested under `capabilities.video`; gone the moment the
/// engine is unhealthy.
pub fn video_capability_wire(video: Option<crate::video::Capabilities>) -> serde_json::Value {
    serde_json::to_value(video_node_capabilities(video)).expect("finite capability manifest")
}

/// Image (Grid text-to-image) manifest, nested under `capabilities.image`; gone the moment the
/// worker dies.
pub fn image_capability_wire(image: Option<crate::image::Capabilities>) -> serde_json::Value {
    serde_json::to_value(image_node_capabilities(image)).expect("finite capability manifest")
}

/// Speech (Grid TTS) manifest, nested under `capabilities.speech`; gone the moment the worker dies.
pub fn tts_capability_wire(tts: Option<crate::tts::Capabilities>) -> serde_json::Value {
    serde_json::to_value(tts_node_capabilities(tts)).expect("finite capability manifest")
}

/// Both heartbeat transports use one manifest and remove it immediately on worker death.
pub fn stt_capability_wire(stt: Option<crate::stt::Capabilities>) -> serde_json::Value {
    serde_json::to_value(stt_node_capabilities(stt)).expect("finite capability manifest")
}

/// Outcome of one completion attempt that did not succeed.
#[derive(Debug)]
pub enum CompletionAttemptError {
    /// Network error, timeout, 5xx, 408 or 429: worth another attempt before the deadline.
    Retryable(String),
    /// The orchestrator refused this completion for good.
    Permanent(String),
}

/// Progress statuses that mean the job is no longer this node's to run (spec 5.3).
pub fn progress_status_stops(status: u16) -> bool {
    matches!(status, 404 | 409 | 410)
}

/// A request body read from a file in 256 KiB frames, never the whole file in memory. It ends
/// with an error if the file is shorter than the Content-Length it was sent with.
struct FileBody {
    file: tokio::fs::File,
    remaining: u64,
    buf: Vec<u8>,
}

impl http_body::Body for FileBody {
    type Data = bytes::Bytes;
    type Error = std::io::Error;

    fn poll_frame(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        use std::task::Poll;
        use tokio::io::AsyncRead;
        let this = self.get_mut();
        if this.remaining == 0 {
            return Poll::Ready(None);
        }
        let want = this.buf.len().min(this.remaining as usize);
        let mut read = tokio::io::ReadBuf::new(&mut this.buf[..want]);
        match std::pin::Pin::new(&mut this.file).poll_read(cx, &mut read) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Err(e)) => Poll::Ready(Some(Err(e))),
            Poll::Ready(Ok(())) if read.filled().is_empty() => {
                Poll::Ready(Some(Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "artifact shorter than its Content-Length",
                ))))
            }
            Poll::Ready(Ok(())) => {
                this.remaining -= read.filled().len() as u64;
                let chunk = bytes::Bytes::copy_from_slice(read.filled());
                Poll::Ready(Some(Ok(http_body::Frame::data(chunk))))
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        self.remaining == 0
    }

    fn size_hint(&self) -> http_body::SizeHint {
        http_body::SizeHint::with_exact(self.remaining)
    }
}

#[derive(Deserialize)]
pub struct HeartbeatResponse {
    pub status: String,
    #[serde(default)]
    pub pending_jobs: Vec<PendingJob>,
    pub new_auth_token: Option<String>,
    pub token_expires_at: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
pub struct PendingJob {
    pub id: String,
    pub job_type: String,
    #[allow(dead_code)] // part of the dispatch payload; model selection is server-side
    pub model: Option<String>,
    pub input_payload: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub struct ChallengeResponse {
    pub challenge: String,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default)]
    pub expires_in_seconds: Option<u64>,
}

#[derive(Serialize)]
struct VerifyAttestationRequest {
    signature: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    encryption_public_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hardware_report: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub struct AttestationResponse {
    pub verified: bool,
    pub status: String,
}

#[derive(Deserialize)]
#[serde(default)]
pub struct NodeStatusResponse {
    pub status: String,
    pub attestation_verified: bool,
    pub reputation_score: Option<f64>,
    #[serde(alias = "total_jobs_completed")]
    pub jobs_completed: Option<u64>,
    #[serde(alias = "total_jobs_failed")]
    pub jobs_failed: Option<u64>,
}

impl Default for NodeStatusResponse {
    fn default() -> Self {
        Self {
            status: "unknown".to_string(),
            attestation_verified: false,
            reputation_score: None,
            jobs_completed: None,
            jobs_failed: None,
        }
    }
}

#[derive(Deserialize)]
struct ErrorBody {
    error: String,
}

/// The /grid/nodes/register body. A normal node's body is unchanged (no `node_kind`,
/// runtime "llama.cpp"); an upstream node adds `node_kind: "upstream"` and runtime "upstream".
fn register_request(
    wallet: &str,
    code: Option<&str>,
    tee_type: &str,
    models: &[String],
    public_key: &str,
    caps: &TeeCapabilities,
    node_kind: Option<&str>,
) -> RegisterRequest {
    let runtime = if node_kind == Some("upstream") {
        "upstream"
    } else {
        "llama.cpp"
    };
    RegisterRequest {
        wallet_address: wallet.to_string(),
        registration_code: code.map(|s| s.to_string()),
        tee_type: tee_type.to_string(),
        available_models: models.to_vec(),
        public_key: public_key.to_string(),
        cpu_cores: caps.cpu_cores,
        ram_gb: caps.memory_gb,
        gpu_model: caps.gpu.clone(),
        supported_runtimes: vec![runtime.to_string()],
        node_kind: node_kind.map(str::to_string),
    }
}

/// Register refused an upstream node whose wallet is not on the invite list.
pub fn is_upstream_invite_only(status: u16, body: &str) -> bool {
    status == 403
        && serde_json::from_str::<serde_json::Value>(body)
            .ok()
            .and_then(|v| v.get("code").and_then(|c| c.as_str()).map(str::to_string))
            .as_deref()
            == Some("upstream_invite_only")
}

impl OrchestratorClient {
    pub fn new(base_url: &str, auth_token: Option<String>) -> Self {
        // Refuse to send the node auth token over plaintext: require https except
        // for an explicit loopback HOST (local dev). Fail fast on a misconfigured URL.
        if !base_url.starts_with("https://") && !is_loopback_url(base_url) {
            panic!(
                "Refusing insecure orchestrator URL '{base_url}': use https:// \
                 (only http://localhost is allowed for local dev)."
            );
        }
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(30))
            .build()
            .expect("Failed to build HTTP client");
        Self {
            client,
            base_url: base_url.trim_end_matches('/').to_string(),
            auth_token: RwLock::new(auth_token),
        }
    }

    /// Read a response body with a hard byte cap, streaming chunk-by-chunk so an
    /// unbounded/chunked (no Content-Length) hostile response can't exhaust memory.
    async fn read_body_capped(mut resp: reqwest::Response) -> Result<Vec<u8>, String> {
        const MAX_RESPONSE_BYTES: usize = 36 * 1024 * 1024; // 24 MiB clear input plus sealed base64 overhead
                                                            // Reject early if the advertised length is already too large.
        if let Some(len) = resp.content_length() {
            if len as usize > MAX_RESPONSE_BYTES {
                return Err(format!("orchestrator response too large ({len} bytes)"));
            }
        }
        let mut buf: Vec<u8> = Vec::new();
        while let Some(chunk) = resp
            .chunk()
            .await
            .map_err(|e| format!("response read failed: {e}"))?
        {
            if buf.len() + chunk.len() > MAX_RESPONSE_BYTES {
                return Err("orchestrator response exceeded maximum size".to_string());
            }
            buf.extend_from_slice(&chunk);
        }
        Ok(buf)
    }

    pub fn update_auth_token(&self, token: String) {
        let mut guard = self.auth_token.write().unwrap();
        *guard = Some(token);
    }

    fn get_token(&self) -> Result<String, String> {
        let guard = self.auth_token.read().unwrap();
        guard
            .clone()
            .ok_or_else(|| "No auth token configured".to_string())
    }

    /// Current auth token (for the WS client to read fresh on each reconnect).
    pub fn current_token(&self) -> Option<String> {
        self.auth_token.read().unwrap().clone()
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn register(
        &self,
        wallet: &str,
        code: Option<&str>,
        tee_type: &str,
        models: &[String],
        public_key: &str,
        caps: &TeeCapabilities,
        node_kind: Option<&str>,
    ) -> Result<RegisterResponse, String> {
        let url = format!("{}/grid/nodes/register", self.base_url);

        let body = register_request(wallet, code, tee_type, models, public_key, caps, node_kind);

        let resp = self
            .client
            .post(&url)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Registration request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            if is_upstream_invite_only(status.as_u16(), &text) {
                return Err(crate::upstream::INVITE_ONLY_MESSAGE.to_string());
            }
            if let Ok(err) = serde_json::from_str::<ErrorBody>(&text) {
                return Err(format!("Registration failed ({status}): {}", err.error));
            }
            return Err(format!("Registration failed ({status}): {text}"));
        }

        resp.json::<RegisterResponse>()
            .await
            .map_err(|e| format!("Failed to parse registration response: {e}"))
    }

    /// Start a device-authorization session for `sgl login`.
    pub async fn device_start(&self) -> Result<DeviceStartResponse, String> {
        let url = format!("{}/grid/auth/device/start", self.base_url);
        let resp = self
            .client
            .post(&url)
            .json(&DeviceStartRequest {})
            .send()
            .await
            .map_err(|e| format!("device/start failed: {e}"))?;
        if !resp.status().is_success() {
            let s = resp.status();
            return Err(format!(
                "device/start failed ({s}): {}",
                resp.text().await.unwrap_or_default()
            ));
        }
        resp.json::<DeviceStartResponse>()
            .await
            .map_err(|e| format!("Failed to parse device/start: {e}"))
    }

    /// Poll a device-authorization session for approval.
    pub async fn device_poll(&self, device_code: &str) -> Result<DevicePollResponse, String> {
        let url = format!("{}/grid/auth/device/poll", self.base_url);
        let resp = self
            .client
            .post(&url)
            .json(&DevicePollRequest {
                device_code: device_code.to_string(),
            })
            .send()
            .await
            .map_err(|e| format!("device/poll failed: {e}"))?;
        if !resp.status().is_success() {
            let s = resp.status();
            return Err(format!(
                "device/poll failed ({s}): {}",
                resp.text().await.unwrap_or_default()
            ));
        }
        resp.json::<DevicePollResponse>()
            .await
            .map_err(|e| format!("Failed to parse device/poll: {e}"))
    }

    pub async fn heartbeat(
        &self,
        node_id: &str,
        models: &[String],
        current_load: f64,
        encryption_public_key: Option<&str>,
        encryption_public_key_signature: Option<&str>,
        key_version: Option<u32>,
        streaming: bool,
        context_size: u32,
        active_job_ids: Vec<String>,
        binary_hash: Option<String>,
        max_concurrent_jobs: u32,
        // #231: "embedding" for an embedding node (else None → chat), + its native output dim.
        kind: Option<&str>,
        dim: Option<u32>,
        // Vision: Some(true) when serving an mmproj (multimodal) model, else None.
        vision: Option<bool>,
        // "inprocess" | "server" — see NodeCapabilities::engine.
        engine: Option<&str>,
        // Whether this node can actually SERVE tool calls right now: the server engine always
        // can (llama-server does it), the in-process engine only if the loaded model's chat
        // template can express a call.
        tools_capable: bool,
        // Additive routing telemetry; None (kill switch) omits the key entirely.
        telemetry: Option<crate::telemetry::HeartbeatTelemetry>,
        embedding: Option<crate::eg2::Capabilities>,
        stt: Option<crate::stt::Capabilities>,
        tts: Option<crate::tts::Capabilities>,
        image: Option<crate::image::Capabilities>,
        video: Option<crate::video::Capabilities>,
        se: Option<&crate::se_identity::SeIdentity>,
    ) -> Result<HeartbeatResponse, String> {
        let url = format!("{}/grid/nodes/heartbeat", self.base_url);
        let token = self.get_token()?;

        let body = HeartbeatRequest {
            current_load,
            available_models: models.to_vec(),
            encryption_public_key: encryption_public_key.map(|s| s.to_string()),
            encryption_public_key_signature: encryption_public_key_signature.map(|s| s.to_string()),
            key_version,
            // Only alongside the X25519 key it is bound to.
            encryption_kem_public_key: encryption_public_key
                .and(crate::e2e_v3::published())
                .map(|p| p.0.clone()),
            encryption_kem_key_signature: encryption_public_key
                .and(crate::e2e_v3::published())
                .map(|p| p.1.clone()),
            capabilities: if engine == Some("embedding-worker") {
                eg2_capabilities(embedding)
            } else if engine == Some("stt-worker") {
                stt_node_capabilities(stt)
            } else if engine == Some("tts-worker") {
                tts_node_capabilities(tts)
            } else if engine == Some(crate::image::ENGINE_LABEL) {
                image_node_capabilities(image)
            } else if engine == Some(crate::video::ENGINE_LABEL) {
                video_node_capabilities(video)
            } else {
                NodeCapabilities {
                    embedding,
                    stt: None,
                    tts: None,
                    image: None,
                    video: None,
                    streaming,
                    // Honest capability, passed in by the caller from the ENGINE'S OWN answer.
                    // It was briefly hardcoded false for in-process (which then could not do tool
                    // calls at all); in-process now can, and leaving that stale would starve those
                    // nodes of every tool request. It was hardcoded TRUE before that, which routed
                    // tool jobs to nodes that failed them. Neither hardcoding survives contact.
                    streaming_tools: tools_capable,
                    context_size,
                    kind: kind.map(|s| s.to_string()),
                    dim,
                    vision,
                    engine: engine.map(|s| s.to_string()),
                }
            },
            active_job_ids,
            binary_hash,
            max_concurrent_jobs,
            telemetry,
            se_public_key: se.map(|s| s.public_key.clone()),
            se_bind_signature: se.map(|s| s.bind_signature.clone()),
            se_bind_ed25519_signature: se.map(|s| s.bind_ed25519_signature.clone()),
        };

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .header("X-Node-Id", node_id)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Heartbeat failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Heartbeat failed ({status}): {text}"));
        }

        let body = Self::read_body_capped(resp).await?;
        serde_json::from_slice::<HeartbeatResponse>(&body)
            .map_err(|e| format!("Failed to parse heartbeat response: {e}"))
    }

    pub async fn request_challenge(&self, node_id: &str) -> Result<ChallengeResponse, String> {
        let url = format!(
            "{}/grid/nodes/{}/challenge",
            self.base_url,
            enc_seg(node_id)
        );
        let token = self.get_token()?;

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .send()
            .await
            .map_err(|e| format!("Challenge request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Challenge request failed ({status}): {text}"));
        }

        resp.json::<ChallengeResponse>()
            .await
            .map_err(|e| format!("Failed to parse challenge response: {e}"))
    }

    /// Toggle off-grid (maintenance) mode for this node. When off-grid the node
    /// is excluded from job dispatch (planned downtime) and is not penalized for
    /// being offline. Tamper slashing is unaffected.
    pub async fn set_off_grid(&self, node_id: &str, off_grid: bool) -> Result<(), String> {
        let url = format!("{}/grid/nodes/{}/status", self.base_url, enc_seg(node_id));
        let token = self.get_token()?;

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&serde_json::json!({ "off_grid": off_grid }))
            .send()
            .await
            .map_err(|e| format!("Status update failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Status update failed ({status}): {text}"));
        }
        Ok(())
    }

    /// Fetch this node's per-model prices + the allowed band (public endpoint).
    pub async fn get_prices(&self, node_id: &str) -> Result<serde_json::Value, String> {
        let url = format!("{}/grid/nodes/{}/prices", self.base_url, enc_seg(node_id));
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("Price fetch failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Price fetch failed ({status}): {text}"));
        }
        resp.json()
            .await
            .map_err(|e| format!("Bad price response: {e}"))
    }

    /// Set a custom per-token price for a model this node serves (X-Node-Auth; the
    /// orchestrator enforces the allowed band). Prices are USD per 1M tokens.
    pub async fn set_price(
        &self,
        node_id: &str,
        model: &str,
        input_per_m: f64,
        output_per_m: f64,
    ) -> Result<(), String> {
        let url = format!("{}/grid/nodes/{}/prices", self.base_url, enc_seg(node_id));
        let token = self.get_token()?;
        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&serde_json::json!({ "model": model, "input_per_m": input_per_m, "output_per_m": output_per_m }))
            .send()
            .await
            .map_err(|e| format!("Set price failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Set price failed ({status}): {text}"));
        }
        Ok(())
    }

    /// Reset a model's price back to the platform suggested rate.
    pub async fn reset_price(&self, node_id: &str, model: &str) -> Result<(), String> {
        let url = format!("{}/grid/nodes/{}/prices", self.base_url, enc_seg(node_id));
        let token = self.get_token()?;
        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&serde_json::json!({ "model": model, "reset": true }))
            .send()
            .await
            .map_err(|e| format!("Reset price failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Reset price failed ({status}): {text}"));
        }
        Ok(())
    }

    /// Fetch this node's media-model prices (public endpoint).
    pub async fn get_media_prices(&self, node_id: &str) -> Result<serde_json::Value, String> {
        let url = format!(
            "{}/grid/nodes/{}/media-prices",
            self.base_url,
            enc_seg(node_id)
        );
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("Media price fetch failed: {e}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Media price fetch failed ({status}): {text}"));
        }
        resp.json()
            .await
            .map_err(|e| format!("Bad media price response: {e}"))
    }

    /// Set (`price_mult_ppm`) or reset a media model's price multiplier (X-Node-Auth).
    pub async fn post_media_price(
        &self,
        node_id: &str,
        model: &str,
        price_mult_ppm: Option<i64>,
    ) -> Result<serde_json::Value, String> {
        let url = format!(
            "{}/grid/nodes/{}/media-prices",
            self.base_url,
            enc_seg(node_id)
        );
        let token = self.get_token()?;
        let body = match price_mult_ppm {
            Some(ppm) => serde_json::json!({ "model": model, "price_mult_ppm": ppm }),
            None => serde_json::json!({ "model": model, "reset": true }),
        };
        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Media price update failed: {e}"))?;
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_media_price_error(status.as_u16(), &text));
        }
        serde_json::from_str(&text).map_err(|e| format!("Bad media price response: {e}"))
    }

    pub async fn verify_attestation(
        &self,
        node_id: &str,
        signature: &str,
        encryption_public_key: Option<String>,
        hardware_report: Option<serde_json::Value>,
    ) -> Result<AttestationResponse, String> {
        let url = format!(
            "{}/grid/nodes/{}/verify-attestation",
            self.base_url,
            enc_seg(node_id)
        );
        let token = self.get_token()?;

        let body = VerifyAttestationRequest {
            signature: signature.to_string(),
            encryption_public_key,
            hardware_report,
        };

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Attestation verification failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Attestation failed ({status}): {text}"));
        }

        resp.json::<AttestationResponse>()
            .await
            .map_err(|e| format!("Failed to parse attestation response: {e}"))
    }

    pub async fn get_node_status(&self, node_id: &str) -> Result<NodeStatusResponse, String> {
        let url = format!("{}/grid/nodes/{}", self.base_url, enc_seg(node_id));
        let token = self.get_token()?;

        let resp = self
            .client
            .get(&url)
            .header("X-Node-Auth", token)
            .send()
            .await
            .map_err(|e| format!("Status request failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Status request failed ({status}): {text}"));
        }

        resp.json::<NodeStatusResponse>()
            .await
            .map_err(|e| format!("Failed to parse status response: {e}"))
    }

    pub async fn complete_job(
        &self,
        job_id: &str,
        result: &serde_json::Value,
        envelope_signature: Option<String>,
    ) -> Result<(), String> {
        let mut body = serde_json::json!({ "encrypted_result": result.to_string() });
        if let Some(sig) = envelope_signature {
            body["result_envelope_signature"] = serde_json::Value::String(sig);
            body["result_envelope_version"] = serde_json::Value::String("v1".to_string());
        }
        self.post_complete(job_id, body).await
    }

    /// Complete a sealed (E2E) job: result sealed to caller's key, usage cleartext.
    pub async fn complete_job_sealed(
        &self,
        job_id: &str,
        sealed_result: serde_json::Value,
        usage: Option<serde_json::Value>,
        envelope_signature: Option<String>,
    ) -> Result<(), String> {
        let mut body = serde_json::json!({ "sealed_result": sealed_result });
        if let Some(u) = usage {
            body["usage"] = u;
        }
        if let Some(sig) = envelope_signature {
            body["result_envelope_signature"] = serde_json::Value::String(sig);
            body["result_envelope_version"] = serde_json::Value::String("v1".to_string());
        }
        self.post_complete(job_id, body).await
    }

    /// One image completion attempt (`image_job.rs` drives the retries). The body carries the
    /// sealed PNG (up to ~8.4 MB), so the per-request `timeout` replaces the client's 30 s
    /// default. Server-side the completion is one idempotent transaction, so repeating an
    /// attempt whose response was lost is safe.
    pub async fn complete_image_attempt(
        &self,
        job_id: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Result<(), CompletionAttemptError> {
        let url = format!("{}/grid/jobs/{}/complete", self.base_url, enc_seg(job_id));
        let token = self
            .get_token()
            .map_err(CompletionAttemptError::Permanent)?;
        let resp = self
            .client
            .post(&url)
            .timeout(timeout)
            .header("X-Node-Auth", token)
            .json(body)
            .send()
            .await
            .map_err(|e| {
                CompletionAttemptError::Retryable(format!("Job completion failed: {e}"))
            })?;
        let status = resp.status();
        if status.is_success() {
            return Ok(());
        }
        let text = resp.text().await.unwrap_or_default();
        let message = format!("Job completion failed ({status}): {text}");
        if crate::image::completion_status_retryable(status.as_u16()) {
            Err(CompletionAttemptError::Retryable(message))
        } else {
            Err(CompletionAttemptError::Permanent(message))
        }
    }

    /// One video completion attempt (`video_job.rs` drives the retries). Same endpoint, timeout
    /// handling and 5xx/4xx split as the image completion; the body only carries hashes.
    pub async fn complete_video_attempt(
        &self,
        job_id: &str,
        body: &serde_json::Value,
        timeout: Duration,
    ) -> Result<(), CompletionAttemptError> {
        self.complete_image_attempt(job_id, body, timeout).await
    }

    /// `POST /grid/jobs/<id>/progress` (spec 5.3). Ok(false) only for an explicit
    /// `{"continue":false}` or a 404/409/410 (the job is gone or not this node's). Every other
    /// status, a network error or an unreadable body is Err: the caller logs it and keeps going.
    pub async fn report_video_progress(
        &self,
        job_id: &str,
        stage: &str,
        step: u32,
        total: u32,
    ) -> Result<bool, String> {
        let url = format!("{}/grid/jobs/{}/progress", self.base_url, enc_seg(job_id));
        let token = self.get_token()?;
        let resp = self
            .client
            .post(&url)
            .timeout(Duration::from_secs(10))
            .header("X-Node-Auth", token)
            .json(&serde_json::json!({ "stage": stage, "step": step, "total": total }))
            .send()
            .await
            .map_err(|e| format!("progress report failed: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            // Only "this job is gone" statuses stop the work. Anything else (401 during a token
            // rotation, 5xx, 429) is logged by the caller and the job keeps going; completion
            // settles it.
            if progress_status_stops(status.as_u16()) {
                return Ok(false);
            }
            return Err(format!("progress report failed ({status})"));
        }
        let body = Self::read_body_capped(resp).await?;
        let value: serde_json::Value = serde_json::from_slice(&body)
            .map_err(|_| "progress response is not JSON".to_string())?;
        value
            .get("continue")
            .and_then(|v| v.as_bool())
            .ok_or_else(|| "progress response has no continue flag".to_string())
    }

    /// `PUT /grid/jobs/<id>/video?variant=video|thumbnail` (spec 5.4), streamed from the file
    /// with an exact Content-Length and the sha256 header. 5xx, 408, 429 and network errors are
    /// retryable; any other 4xx is permanent.
    #[allow(clippy::too_many_arguments)]
    pub async fn upload_video_artifact(
        &self,
        job_id: &str,
        variant: &str,
        path: &std::path::Path,
        content_type: &str,
        bytes: u64,
        sha256: &str,
        timeout: Duration,
    ) -> Result<(), CompletionAttemptError> {
        let url = format!(
            "{}/grid/jobs/{}/video?variant={}",
            self.base_url,
            enc_seg(job_id),
            enc_seg(variant)
        );
        let token = self
            .get_token()
            .map_err(CompletionAttemptError::Permanent)?;
        let file = tokio::fs::File::open(path).await.map_err(|e| {
            CompletionAttemptError::Permanent(format!("artifact unavailable: {}", e.kind()))
        })?;
        let body = reqwest::Body::wrap(FileBody {
            file,
            remaining: bytes,
            buf: vec![0u8; 256 * 1024],
        });
        let resp = self
            .client
            .put(&url)
            .timeout(timeout)
            .header("X-Node-Auth", token)
            .header(reqwest::header::CONTENT_TYPE, content_type)
            .header(reqwest::header::CONTENT_LENGTH, bytes)
            .header("X-Content-SHA256", sha256)
            .body(body)
            .send()
            .await
            .map_err(|e| CompletionAttemptError::Retryable(format!("upload failed: {e}")))?;
        let status = resp.status();
        if status.is_success() {
            return Ok(());
        }
        let text: String = resp
            .text()
            .await
            .unwrap_or_default()
            .chars()
            .take(300)
            .collect();
        let message = format!("upload failed ({status}): {text}");
        if crate::image::completion_status_retryable(status.as_u16()) {
            Err(CompletionAttemptError::Retryable(message))
        } else {
            Err(CompletionAttemptError::Permanent(message))
        }
    }

    /// Post one sealed stream chunk to the orchestrator, which relays it to the
    /// waiting client over SSE. `ephemeral_public_key` is sent only on seq 0 (the
    /// client derives the stream output key from it). On the final chunk, `usage`
    /// carries the token counts the orchestrator uses to bill.
    /// Returns `Ok(true)` when the orchestrator reports the client stream is closed
    /// (the browser went away) so the node can stop generating early; `Ok(false)`
    /// to keep going. `Err` on a real failure (e.g. signature rejected).
    #[allow(clippy::too_many_arguments)]
    pub async fn post_chunk(
        &self,
        job_id: &str,
        seq: u64,
        is_final: bool,
        ephemeral_public_key: Option<&str>,
        ciphertext_b58: &str,
        usage: Option<serde_json::Value>,
        envelope_signature: Option<String>,
        // Sealed-payload format. None = raw UTF-8 text (every pre-existing node and every
        // plain-chat stream). Some("json") = plaintext is {"c":text} or {"tc":[delta]}.
        // The WRITER declares this per chunk, so a reader never infers it from a capability
        // flag — stale capabilities then cannot cause a misparse.
        fmt: Option<&str>,
    ) -> Result<bool, String> {
        let url = format!("{}/grid/jobs/{}/chunk", self.base_url, enc_seg(job_id));
        let token = self.get_token()?;

        let mut body = serde_json::json!({
            "seq": seq,
            "final": is_final,
            "ciphertext": ciphertext_b58,
            "algorithm": crate::encryption::ALGO_V2_STREAM,
        });
        if let Some(eph) = ephemeral_public_key {
            body["ephemeral_public_key"] = serde_json::Value::String(eph.to_string());
        }
        // Declare the sealed payload's format so the reader never has to infer it from a
        // capability flag. Absent = raw text (every previous release).
        if let Some(f) = fmt {
            body["fmt"] = serde_json::Value::String(f.to_string());
        }
        if let Some(u) = usage {
            body["usage"] = u;
        }
        if let Some(sig) = envelope_signature {
            body["result_envelope_signature"] = serde_json::Value::String(sig);
            body["result_envelope_version"] = serde_json::Value::String("v1".to_string());
        }
        // Mac step 2: countersign only the FINAL chunk, so streaming speed is untouched.
        if is_final {
            crate::se_identity::attach_countersign(&mut body).await;
        }

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("chunk post failed: {e}"))?;

        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("chunk post failed ({status}): {text}"));
        }
        // 200 body: { ok, closed }. `closed` means the client is gone.
        let parsed: serde_json::Value =
            serde_json::from_slice(&Self::read_body_capped(resp).await?)
                .unwrap_or(serde_json::Value::Null);
        Ok(parsed
            .get("closed")
            .and_then(|v| v.as_bool())
            .unwrap_or(false))
    }

    /// Tell the orchestrator a streaming job failed to generate (e.g. the model
    /// truncated). It aborts the client's SSE stream and fails the job — no billing.
    pub async fn report_stream_error(&self, job_id: &str) -> Result<(), String> {
        let url = format!("{}/grid/jobs/{}/chunk", self.base_url, enc_seg(job_id));
        let token = self.get_token()?;
        let body = serde_json::json!({ "error": true });
        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("stream error report failed: {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("stream error report failed ({})", resp.status()));
        }
        Ok(())
    }

    async fn post_complete(&self, job_id: &str, mut body: serde_json::Value) -> Result<(), String> {
        // Mac step 2: shadow-only enclave countersignature (no-op without an enclave).
        crate::se_identity::attach_countersign(&mut body).await;
        let url = format!("{}/grid/jobs/{}/complete", self.base_url, enc_seg(job_id));
        let token = self.get_token()?;

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Job completion failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Job completion failed ({status}): {text}"));
        }

        Ok(())
    }

    pub async fn fail_job(&self, job_id: &str, reason: &str) -> Result<(), String> {
        let url = format!("{}/grid/jobs/{}/fail", self.base_url, enc_seg(job_id));
        let token = self.get_token()?;

        let body = serde_json::json!({ "reason": reason });

        let resp = self
            .client
            .post(&url)
            .header("X-Node-Auth", token)
            .json(&body)
            .send()
            .await
            .map_err(|e| format!("Job failure report failed: {e}"))?;

        if !resp.status().is_success() {
            let status = resp.status();
            let text = resp.text().await.unwrap_or_default();
            return Err(format!("Job failure report failed ({status}): {text}"));
        }

        Ok(())
    }
}

#[cfg(test)]
mod heartbeat_wire_tests {
    use super::*;

    fn body(telemetry: Option<crate::telemetry::HeartbeatTelemetry>) -> serde_json::Value {
        serde_json::to_value(HeartbeatRequest {
            current_load: 0.5,
            available_models: vec!["m".into()],
            encryption_public_key: None,
            encryption_public_key_signature: None,
            key_version: None,
            encryption_kem_public_key: None,
            encryption_kem_key_signature: None,
            capabilities: NodeCapabilities {
                embedding: None,
                stt: None,
                tts: None,
                image: None,
                video: None,
                streaming: true,
                streaming_tools: true,
                context_size: 4096,
                kind: None,
                dim: None,
                vision: None,
                engine: Some("inprocess".into()),
            },
            active_job_ids: vec![],
            binary_hash: None,
            max_concurrent_jobs: 2,
            telemetry,
            // None: the key list below also proves these are omitted when absent.
            se_public_key: None,
            se_bind_signature: None,
            se_bind_ed25519_signature: None,
        })
        .unwrap()
    }

    #[test]
    fn telemetry_off_sends_exactly_the_pre_telemetry_keys() {
        let v = body(None);
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "active_job_ids",
                "available_models",
                "capabilities",
                "current_load",
                "max_concurrent_jobs"
            ]
        );
    }

    #[test]
    fn telemetry_is_one_top_level_key_and_leaves_capabilities_alone() {
        let t = crate::telemetry::Telemetry::new();
        let models = vec!["m".to_string()];
        let snap = t.snapshot(crate::telemetry::SnapshotInputs {
            has_engine: true,
            has_sidecar: false,
            unhealthy_streak: 0,
            quarantined: false,
            accelerator: Some("metal"),
            models: &models,
            slots_busy: 0,
            slots_total: 2,
        });
        let (with, without) = (body(snap), body(None));
        assert_eq!(with["telemetry"]["schema"], 1);
        assert_eq!(
            with["telemetry"]["slots_total"],
            with["max_concurrent_jobs"]
        );
        assert_eq!(with["capabilities"], without["capabilities"]);
        assert_eq!(with["current_load"], without["current_load"]);
        let mut stripped = with.clone();
        stripped.as_object_mut().unwrap().remove("telemetry");
        assert_eq!(stripped, without);
    }
}

#[cfg(test)]
mod embedding_capability_tests {
    use super::*;
    #[test]
    fn both_transports_use_one_manifest_and_remove_worker_capabilities_on_death() {
        let cap = crate::eg2::Capabilities {
            embedding_dim: 768,
            embedding_ready: true,
            input_envelope_encodings: vec!["base64".into()],
            embedding_protocol: crate::eg2::PROTOCOL.into(),
            embedding_modalities: vec![
                "text".into(),
                "image".into(),
                "audio".into(),
                "video".into(),
            ],
            embedding_dimensions: crate::eg2::DIMENSIONS.to_vec(),
            embedding_runtime: "mlx-vlm".into(),
            processor_revision: crate::eg2::MLX_VLM_REVISION.into(),
            media_transport: vec!["inline-base64".into()],
        };
        assert_eq!(
            eg2_capability_wire(Some(cap.clone())),
            serde_json::to_value(eg2_capabilities(Some(cap))).unwrap()
        );
        let dead = eg2_capability_wire(None);
        for key in [
            "embedding_dim",
            "embedding_ready",
            "embedding_protocol",
            "embedding_modalities",
            "embedding_dimensions",
            "embedding_runtime",
            "processor_revision",
            "media_transport",
            "input_envelope_encodings",
            "kind",
            "dim",
        ] {
            assert!(dead.get(key).is_none(), "stale field {key}");
        }
        assert_eq!(dead["streaming"], false);
        assert!(dead.get("vision").is_none());
    }
    #[test]
    fn transcription_heartbeat_is_nested_and_clears_when_worker_dies() {
        let cap = crate::stt::Capabilities {
            transcription_ready: true,
            transcription_protocol: crate::stt::PROTOCOL.into(),
            transcription_models: vec![crate::stt::MODEL_ID.into()],
            transcription_runtime: crate::stt::RUNTIME.into(),
            runtime_revision: crate::stt::RUNTIME_REVISION.into(),
            model_revision: crate::stt::MODEL_REVISION.into(),
            model_sha256: crate::stt::MODEL_SHA256.into(),
            model_repository: crate::stt::MODEL_REPOSITORY.into(),
            model_bytes: crate::stt::MODEL_BYTES,
            runtime_binary_sha256: "11".repeat(32),
            runtime_binary_bytes: 1,
            os: "macos".into(),
            architecture: "aarch64".into(),
            model_license: "MIT".into(),
            runtime_license: "MIT".into(),
            audio_format: "pcm_s16le_16k_mono".into(),
            max_duration_seconds: 60,
            languages: vec!["auto".into(), "en".into()],
            input_envelope_encodings: vec!["base64".into()],
            media_transport: vec!["inline-base64".into()],
            transcription_streaming: false,
            free_slots: 1,
            key_binding: None,
        }
        .bind_heartbeat(0, "encryption-key", Some("signature"), Some(1));
        let wire = stt_capability_wire(Some(cap.clone()));
        assert_eq!(
            wire,
            serde_json::to_value(stt_node_capabilities(Some(cap))).unwrap()
        );
        assert_eq!(wire["kind"], "transcription");
        assert!(wire.get("transcription_ready").is_none());
        assert_eq!(wire["transcription"]["free_slots"], 0);
        assert_eq!(
            wire["transcription"]["key_binding"]["encryption_public_key"],
            "encryption-key"
        );
        assert!(stt_capability_wire(None).get("transcription").is_none());
        assert!(stt_capability_wire(None).get("kind").is_none());
    }

    #[test]
    fn speech_manifest_is_nested_and_dropped_when_unready() {
        let cap = crate::tts::Capabilities {
            kind: "speech".into(),
            speech_ready: true,
            speech_protocol: crate::tts::PROTOCOL.into(),
            speech_models: vec![crate::tts::MODEL_ID.into()],
            speech_runtime: crate::tts::RUNTIME.into(),
            runtime_revision: crate::tts::RUNTIME_REVISION.into(),
            model_revision: crate::tts::MODEL_REVISION.into(),
            model_sha256: crate::tts::MODEL_SHA256.into(),
            model_repository: crate::tts::MODEL_REPOSITORY.into(),
            os: "macos".into(),
            architecture: "aarch64".into(),
            model_license: "Apache-2.0".into(),
            voices: crate::tts::VOICES.iter().map(|v| v.to_string()).collect(),
            max_input_bytes: crate::tts::MAX_INPUT_BYTES,
            max_audio_seconds: crate::tts::MAX_AUDIO_SECONDS,
            output_format: crate::tts::OUTPUT_FORMAT.into(),
            input_envelope_encodings: vec!["base64".into()],
            media_transport: vec!["inline-base64".into()],
            free_slots: 1,
            key_binding: None,
        }
        .bind_heartbeat(1, "encryption-key", Some("signature"), Some(1));
        let wire = tts_capability_wire(Some(cap));
        assert_eq!(wire["kind"], "speech");
        assert_eq!(wire["engine"], "tts-worker");
        assert_eq!(wire["speech"]["speech_ready"], true);
        assert_eq!(wire["speech"]["free_slots"], 1);
        assert!(wire.get("transcription").is_none());
        assert!(tts_capability_wire(None).get("speech").is_none());
        assert!(tts_capability_wire(None).get("kind").is_none());
    }

    #[test]
    fn image_manifest_is_nested_and_dropped_when_unready() {
        let cap = crate::image::base_capabilities(crate::image::RUNTIME_REVISION.into())
            .bind_heartbeat(1, "encryption-key", Some("signature"), Some(1));
        let wire = image_capability_wire(Some(cap));
        assert_eq!(wire["kind"], "image");
        assert_eq!(wire["engine"], "image-worker");
        assert_eq!(wire["image"]["kind"], "image");
        assert_eq!(wire["image"]["engine"], "image-worker");
        assert_eq!(wire["image"]["image_ready"], true);
        assert_eq!(wire["image"]["image_models"][0], crate::image::MODEL_ID);
        assert_eq!(wire["image"]["free_slots"], 1);
        assert_eq!(wire["streaming"], false);
        assert!(wire.get("speech").is_none() && wire.get("transcription").is_none());
        let gone = image_capability_wire(None);
        assert!(gone.get("image").is_none());
        assert!(gone.get("kind").is_none());
        assert_eq!(gone["engine"], "image-worker");
    }
}

/// Turn a media-price POST failure into a short human message.
fn map_media_price_error(status: u16, body: &str) -> String {
    let v: serde_json::Value = serde_json::from_str(body).unwrap_or_default();
    let code = v.get("code").and_then(|c| c.as_str()).unwrap_or("");
    match (status, code) {
        (403, "provider_price_disabled") => {
            "Provider prices are not switched on yet for this model.".to_string()
        }
        (429, "cooldown") => "Changed too recently, try again in a minute.".to_string(),
        _ => {
            let msg = v.get("error").and_then(|e| e.as_str()).unwrap_or(body);
            format!("Media price update failed ({status}): {msg}")
        }
    }
}

#[cfg(test)]
mod media_price_tests {
    use super::*;

    #[test]
    fn maps_disabled_and_cooldown() {
        assert_eq!(
            map_media_price_error(403, r#"{"code":"provider_price_disabled","error":"x"}"#),
            "Provider prices are not switched on yet for this model."
        );
        assert_eq!(
            map_media_price_error(429, r#"{"code":"cooldown"}"#),
            "Changed too recently, try again in a minute."
        );
    }

    #[test]
    fn maps_other_errors_with_message_or_raw_body() {
        assert_eq!(
            map_media_price_error(400, r#"{"error":"out of band"}"#),
            "Media price update failed (400): out of band"
        );
        assert_eq!(
            map_media_price_error(401, "nope"),
            "Media price update failed (401): nope"
        );
        // 403 without the disabled code is an auth failure, not the lane message.
        assert!(map_media_price_error(403, r#"{"error":"bad token"}"#).contains("bad token"));
    }
}

#[cfg(test)]
mod register_wire_tests {
    use super::*;

    fn caps() -> TeeCapabilities {
        TeeCapabilities {
            tee_type: "none".into(),
            secure_enclave_available: false,
            chip: "x".into(),
            cpu_cores: 8,
            memory_gb: 16.0,
            gpu: "none".into(),
            metal_support: false,
        }
    }

    #[test]
    fn a_normal_register_body_is_unchanged() {
        let body = register_request("W", Some("C"), "apple_se", &["m".into()], "PK", &caps(), None);
        let v = serde_json::to_value(&body).unwrap();
        assert!(v.get("node_kind").is_none());
        assert_eq!(v["supported_runtimes"], serde_json::json!(["llama.cpp"]));
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(keys.len(), 9, "{keys:?}");
    }

    #[test]
    fn an_upstream_register_body_says_so() {
        let models = vec!["grid-a".to_string(), "grid-b".to_string()];
        let body = register_request("W", Some("C"), "none", &models, "PK", &caps(), Some("upstream"));
        let v = serde_json::to_value(&body).unwrap();
        assert_eq!(v["node_kind"], "upstream");
        assert_eq!(v["tee_type"], "none");
        assert_eq!(v["available_models"], serde_json::json!(["grid-a", "grid-b"]));
        assert_eq!(v["supported_runtimes"], serde_json::json!(["upstream"]));
    }

    #[test]
    fn invite_only_is_recognised_by_its_code() {
        let body = r#"{"code":"upstream_invite_only","error":"x"}"#;
        assert!(is_upstream_invite_only(403, body));
        assert!(!is_upstream_invite_only(401, body));
        assert!(!is_upstream_invite_only(403, r#"{"error":"forbidden"}"#));
        assert!(!is_upstream_invite_only(403, "not json"));
    }
}
