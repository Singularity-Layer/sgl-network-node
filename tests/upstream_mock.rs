//! `sgl start --upstream` engine against a local mock provider (loopback only, no Grid).
//! Covers a normal chat, a streaming chat, a 401 (stop taking jobs), a 429 and a 5xx (fail that
//! job only) and an unreadable reply (an error, never a panic). Also checks the key is sent to
//! the provider and never appears in an error.

use sgl_node::inference::StreamEvent;
use sgl_node::upstream::{UpstreamConfig, UpstreamEngine};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const GOOD_KEY: &str = "sk-mock-GOOD-0123456789";
const BAD_KEY: &str = "sk-mock-REVOKED-9876543210";

#[derive(Default)]
struct Seen {
    auth: Vec<String>,
    bodies: Vec<serde_json::Value>,
}

/// Behaviour switch for chat calls, picked from the request's `messages[0].content`.
fn chat_reply(prompt: &str, stream: bool, auth_ok: bool) -> (u16, &'static str, String) {
    if !auth_ok {
        // Like some real providers, echo part of the key. It must never reach an error string.
        return (
            401,
            "application/json",
            format!(r#"{{"error":"invalid key {BAD_KEY}"}}"#),
        );
    }
    match prompt {
        "rate" => (429, "application/json", r#"{"error":"slow down"}"#.into()),
        "boom" => (502, "application/json", r#"{"error":"bad gateway"}"#.into()),
        "garbage" => (200, "application/json", "{not json".into()),
        _ if stream => {
            let mut sse = String::new();
            for word in ["Hello", " from", " the", " mock", " provider", " today", "!"] {
                sse.push_str(&format!(
                    "data: {}\n\n",
                    serde_json::json!({"choices":[{"delta":{"content": word}}]})
                ));
            }
            sse.push_str("data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":7}}\n\n");
            sse.push_str("data: [DONE]\n\n");
            (200, "text/event-stream", sse)
        }
        _ => (
            200,
            "application/json",
            serde_json::json!({
                "choices":[{"message":{"role":"assistant","content":"Hi there"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}
            })
            .to_string(),
        ),
    }
}

async fn serve(seen: Arc<Mutex<Seen>>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                return;
            };
            let seen = seen.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let head_end = loop {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        break p + 4;
                    }
                };
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let mut lines = head.lines();
                let request_line = lines.next().unwrap_or_default().to_string();
                let mut content_len = 0usize;
                let mut auth = String::new();
                for l in lines {
                    if let Some((k, v)) = l.split_once(':') {
                        match k.trim().to_ascii_lowercase().as_str() {
                            "content-length" => content_len = v.trim().parse().unwrap_or(0),
                            "authorization" => auth = v.trim().to_string(),
                            _ => {}
                        }
                    }
                }
                while buf.len() < head_end + content_len {
                    let n = sock.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let body: serde_json::Value =
                    serde_json::from_slice(&buf[head_end..]).unwrap_or(serde_json::Value::Null);
                let auth_ok = auth == format!("Bearer {GOOD_KEY}");
                {
                    let mut s = seen.lock().unwrap();
                    s.auth.push(auth.clone());
                    if !body.is_null() {
                        s.bodies.push(body.clone());
                    }
                }
                let (status, ctype, payload) = if request_line.starts_with("GET /v1/models ") {
                    if auth_ok {
                        (200, "application/json", r#"{"data":[]}"#.to_string())
                    } else {
                        (401, "application/json", r#"{"error":"no"}"#.to_string())
                    }
                } else if request_line.starts_with("POST /v1/chat/completions ") {
                    let prompt = body["messages"][0]["content"].as_str().unwrap_or("");
                    let stream = body["stream"].as_bool().unwrap_or(false);
                    chat_reply(prompt, stream, auth_ok)
                } else {
                    (404, "text/plain", "not found".to_string())
                };
                let resp = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
                let _ = sock.shutdown().await;
            });
        }
    });
    format!("http://127.0.0.1:{}/v1", addr.port())
}

fn config(base: &str, env_var: &str, key: &str) -> UpstreamConfig {
    // Each test uses its own variable name, so parallel tests never race on one.
    std::env::set_var(env_var, key);
    UpstreamConfig::from_flags(
        base,
        env_var,
        &["grid-a=provider/model-a".into(), "grid-b".into()],
    )
    .unwrap()
}

fn fail_of<T>(r: Result<T, String>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e,
    }
}

fn user(text: &str) -> serde_json::Value {
    serde_json::json!([{ "role": "user", "content": text }])
}

#[tokio::test]
async fn normal_chat_maps_the_model_and_sends_the_key_only_to_the_provider() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let base = serve(seen.clone()).await;
    let engine = UpstreamEngine::start(config(&base, "SGL_TEST_UPSTREAM_KEY_A", GOOD_KEY))
        .await
        .unwrap();
    assert!(engine.is_healthy().await);

    let out = engine
        .chat_completion(Some("grid-a"), user("hi"), 0.2, 32, None, None)
        .await
        .unwrap();
    assert_eq!(out.content, "Hi there");
    assert_eq!(
        out.model, "grid-a",
        "the Grid id is reported back, not the provider's name"
    );
    assert_eq!((out.prompt_tokens, out.completion_tokens), (4, 2));

    {
        let s = seen.lock().unwrap();
        let chat = s.bodies.last().unwrap();
        assert_eq!(chat["model"], "provider/model-a");
        assert_eq!(chat["stream"], false);
        assert!(s.auth.iter().all(|a| a == &format!("Bearer {GOOD_KEY}")));
    }

    // A model this node does not serve is refused without calling the provider.
    let calls_before = seen.lock().unwrap().bodies.len();
    assert!(engine
        .chat_completion(Some("other"), user("hi"), 0.2, 8, None, None)
        .await
        .is_err());
    assert_eq!(seen.lock().unwrap().bodies.len(), calls_before);
}

#[tokio::test]
async fn streaming_chat_relays_every_token_then_done() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let base = serve(seen.clone()).await;
    let engine = UpstreamEngine::start(config(&base, "SGL_TEST_UPSTREAM_KEY_B", GOOD_KEY))
        .await
        .unwrap();

    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    engine
        .chat_completion_stream(Some("grid-b"), user("hi"), None, None, 0.2, 32, tx)
        .await
        .unwrap();
    let mut text = String::new();
    let mut done = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta { text: t, .. } => text.push_str(&t),
            StreamEvent::Done {
                prompt_tokens,
                completion_tokens,
            } => done = Some((prompt_tokens, completion_tokens)),
            StreamEvent::ToolCalls { .. } => panic!("no tool calls expected"),
        }
    }
    assert_eq!(text, "Hello from the mock provider today!");
    assert_eq!(
        done,
        Some((5, 7)),
        "usage from the provider settles the stream"
    );
    let s = seen.lock().unwrap();
    let body = s.bodies.last().unwrap();
    assert_eq!(body["model"], "grid-b");
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn a_rejected_key_stops_jobs_and_never_leaks_into_errors() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let base = serve(seen.clone()).await;

    // Rejected at start: the node does not start (and so never registers).
    let err = UpstreamEngine::start(config(&base, "SGL_TEST_UPSTREAM_KEY_C", BAD_KEY))
        .await
        .unwrap_err();
    assert!(err.contains("upstream key rejected"), "{err}");
    assert!(!err.contains(BAD_KEY) && !err.contains("REVOKED"), "{err}");

    // Rejected mid-run (key revoked after start): that job fails, the node stops taking jobs.
    let engine = UpstreamEngine::new(config(&base, "SGL_TEST_UPSTREAM_KEY_D", BAD_KEY)).unwrap();
    let err = fail_of(
        engine
            .chat_completion(Some("grid-a"), user("hi"), 0.2, 8, None, None)
            .await,
    );
    assert_eq!(err, "upstream key rejected");
    assert!(engine.key_rejected());
    assert!(
        !engine.is_healthy().await,
        "no models are advertised after a 401"
    );
    let calls = seen.lock().unwrap().bodies.len();
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    let err = engine
        .chat_completion_stream(Some("grid-a"), user("hi"), None, None, 0.2, 8, tx)
        .await
        .unwrap_err();
    assert_eq!(err, "upstream key rejected");
    assert_eq!(
        seen.lock().unwrap().bodies.len(),
        calls,
        "no further calls with a dead key"
    );
}

#[tokio::test]
async fn rate_limits_server_errors_and_bad_json_fail_only_that_job() {
    let seen = Arc::new(Mutex::new(Seen::default()));
    let base = serve(seen.clone()).await;
    let engine = UpstreamEngine::start(config(&base, "SGL_TEST_UPSTREAM_KEY_E", GOOD_KEY))
        .await
        .unwrap();

    let err = fail_of(
        engine
            .chat_completion(None, user("rate"), 0.2, 8, None, None)
            .await,
    );
    assert_eq!(err, "upstream rate limited (429)");
    let err = fail_of(
        engine
            .chat_completion(None, user("boom"), 0.2, 8, None, None)
            .await,
    );
    assert_eq!(err, "upstream error (502)");
    let (tx, _rx) = tokio::sync::mpsc::channel(4);
    let err = engine
        .chat_completion_stream(None, user("boom"), None, None, 0.2, 8, tx)
        .await
        .unwrap_err();
    assert_eq!(err, "upstream error (502)");
    let err = fail_of(
        engine
            .chat_completion(None, user("garbage"), 0.2, 8, None, None)
            .await,
    );
    assert_eq!(err, "upstream returned an unreadable completion");

    assert!(!engine.key_rejected());
    assert!(
        engine.is_healthy().await,
        "a failed job does not take the node down"
    );
    assert!(engine
        .chat_completion(None, user("hi"), 0.2, 8, None, None)
        .await
        .is_ok());
}
