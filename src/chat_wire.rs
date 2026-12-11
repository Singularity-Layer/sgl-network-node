//! OpenAI chat-completions wire parsing shared by every HTTP chat engine: the loopback
//! llama-server engine (`inference::ServerEngine`) and the upstream provider engine
//! (`upstream::UpstreamEngine`). Moved here verbatim from inference.rs so both read a reply
//! and relay a stream the same way; the default engine's behaviour is unchanged.

use crate::inference::{InferenceResult, StreamEvent};
use serde::Deserialize;

#[derive(Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
    usage: Option<UsageInfo>,
}

#[derive(Deserialize)]
struct ChatChoice {
    message: RespMessage,
    #[serde(default)]
    finish_reason: Option<String>,
}

/// Assistant reply from llama-server. `content` is Option because a tool-call-only reply sets
/// it to null; `tool_calls` carries the OpenAI function-call array verbatim when the model
/// invokes a tool (populated only when the server ran with `--jinja`).
#[derive(Deserialize)]
struct RespMessage {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tool_calls: Option<serde_json::Value>,
}

#[derive(Deserialize)]
#[allow(dead_code)] // total_tokens is part of the llama.cpp response shape
struct UsageInfo {
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<StreamChoice>,
    #[serde(default)]
    usage: Option<UsageInfo>,
}

#[derive(Deserialize)]
struct StreamChoice {
    #[serde(default)]
    delta: StreamDelta,
}

#[derive(Deserialize, Default)]
struct StreamDelta {
    #[serde(default)]
    content: Option<String>,
    /// llama.cpp emits OpenAI-shaped tool-call deltas while streaming
    /// (server-chat.cpp `server_chat_msg_diff_to_json_oaicompat`): each carries an
    /// `index`, optionally `id`/`type`, and PARTIAL `function.arguments` fragments the
    /// client concatenates. Forwarded verbatim rather than re-modelled, so we can't
    /// drift from the upstream shape.
    #[serde(default)]
    tool_calls: Option<serde_json::Value>,
}

/// Read a non-streaming chat completion. `model_name` is the id reported back to the Grid.
pub async fn read_completion(
    resp: reqwest::Response,
    model_name: String,
) -> Result<InferenceResult, String> {
    let result: ChatCompletionResponse = resp
        .json()
        .await
        .map_err(|e| format!("Failed to parse inference response: {e}"))?;

    let choice = result.choices.first().ok_or("No completion returned")?;

    Ok(InferenceResult {
        // A tool-call-only reply has null content — normalise to "" so downstream stays simple.
        content: choice.message.content.clone().unwrap_or_default(),
        model: model_name,
        prompt_tokens: result
            .usage
            .as_ref()
            .and_then(|u| u.prompt_tokens)
            .unwrap_or(0),
        completion_tokens: result
            .usage
            .as_ref()
            .and_then(|u| u.completion_tokens)
            .unwrap_or(0),
        tool_calls: choice.message.tool_calls.clone(),
        finish_reason: choice.finish_reason.clone(),
    })
}

/// Read an OpenAI SSE chat stream incrementally (via `resp.chunk()`, no extra deps), batch
/// decoded tokens, and forward them over `tx` as `StreamEvent`s. Ends with a `Done` carrying
/// token counts. Returns early (Ok) if the receiver is dropped: the consumer (and ultimately
/// the browser) went away, so we stop reading.
pub async fn relay_stream(
    mut resp: reqwest::Response,
    tx: tokio::sync::mpsc::Sender<StreamEvent>,
) -> Result<(), String> {
    // Flush a batch every N decoded deltas. Keeps the POST count bounded
    // (~tokens/N requests) while still feeling live. Time-based flushing is a
    // later refinement; count-based is enough for current model speeds.
    const FLUSH_EVERY: u32 = 6;
    const MAX_SSE_BUF: usize = 2 * 1024 * 1024;

    let mut buf: Vec<u8> = Vec::new();
    let mut pending = String::new();
    let mut batched: u32 = 0; // tokens accumulated in `pending`
    let mut emitted: u32 = 0; // total content deltas seen (fallback count)
    let mut prompt_tokens: u32 = 0;
    let mut completion_tokens: u32 = 0;

    while let Some(chunk) = resp
        .chunk()
        .await
        .map_err(|e| format!("stream read failed: {e}"))?
    {
        if buf.len() + chunk.len() > MAX_SSE_BUF {
            return Err("SSE buffer exceeded maximum size".to_string());
        }
        buf.extend_from_slice(&chunk);

        // Drain complete newline-delimited lines from the buffer.
        while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = buf.drain(..=nl).collect();
            let line = String::from_utf8_lossy(&line_bytes);
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let data = match line.strip_prefix("data:") {
                Some(d) => d.trim(),
                None => continue,
            };
            if data == "[DONE]" {
                // Clean end of stream → flush the tail, then the terminal Done.
                if !pending.is_empty() {
                    let _ = tx
                        .send(StreamEvent::Delta {
                            text: std::mem::take(&mut pending),
                            tokens: batched,
                        })
                        .await;
                }
                let c = if completion_tokens > 0 {
                    completion_tokens
                } else {
                    emitted
                };
                let _ = tx
                    .send(StreamEvent::Done {
                        prompt_tokens,
                        completion_tokens: c,
                    })
                    .await;
                return Ok(());
            }
            let parsed: StreamChunk = match serde_json::from_str(data) {
                Ok(p) => p,
                Err(_) => continue, // ignore keep-alives / non-JSON lines
            };
            if let Some(u) = parsed.usage {
                prompt_tokens = u.prompt_tokens.unwrap_or(prompt_tokens);
                completion_tokens = u.completion_tokens.unwrap_or(completion_tokens);
            }
            for ch in parsed.choices {
                // Tool-call deltas: flush any pending TEXT first so the client sees
                // deltas in the order the model produced them, then forward the
                // tool delta verbatim. Ordering matters — a tool call emitted before
                // buffered prose would otherwise arrive after it.
                if let Some(tc) = ch.delta.tool_calls {
                    if !pending.is_empty()
                        && tx
                            .send(StreamEvent::Delta {
                                text: std::mem::take(&mut pending),
                                tokens: batched,
                            })
                            .await
                            .is_err()
                    {
                        return Ok(());
                    }
                    batched = 0;
                    emitted += 1;
                    if tx.send(StreamEvent::ToolCalls { delta: tc }).await.is_err() {
                        return Ok(());
                    }
                }
                if let Some(c) = ch.delta.content {
                    if !c.is_empty() {
                        pending.push_str(&c);
                        batched += 1;
                        emitted += 1;
                        if batched >= FLUSH_EVERY {
                            if tx
                                .send(StreamEvent::Delta {
                                    text: std::mem::take(&mut pending),
                                    tokens: batched,
                                })
                                .await
                                .is_err()
                            {
                                // Consumer dropped (client aborted). Stop
                                // generating; the node settles the partial.
                                return Ok(());
                            }
                            batched = 0;
                        }
                    }
                }
            }
        }
    }

    // Upstream ended WITHOUT a `[DONE]` sentinel → treat as a generation failure
    // (truncation), NOT a successful completion. The caller fails the job and
    // aborts the client stream; the client never sees a forged `final`.
    Err("inference stream ended without [DONE] (truncated)".to_string())
}
