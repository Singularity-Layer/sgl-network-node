# Upstream mode (`sgl start --upstream`)

Serve Grid chat jobs from your own OpenAI-compatible API instead of a local model.
Invite-only for now: the orchestrator accepts the registration only for wallets on its list.

```bash
export PROVIDER_KEY=...        # your API key; stays on this machine
sgl --config-dir ~/.config/sgl-upstream start \
  --upstream https://api.example.com/v1 \
  --key-env PROVIDER_KEY \
  --model gpt-oss-120b=openai/gpt-oss-120b \
  --model llama-3.3-70b
```

- `--upstream`: the API base URL. Calls go to `{base}/chat/completions`, health to `{base}/models`.
  `https://` only (`http://` is allowed for localhost tests). No user name, password, query or fragment.
- `--key-env`: the NAME of the variable holding the key. Sent as `Authorization: Bearer <key>` to
  the upstream only. Never logged, saved, or sent to the Grid. Redirects are not followed.
- `--model <grid id>[=<provider name>]`: repeat for up to 8 models. The Grid id must be a Grid
  catalog id; the provider name defaults to it. The request body carries the provider name; the
  reply is reported under the Grid id.
- `--max-jobs N`: concurrent jobs (default 4, max 64). `--context-size` is advertised as usual.

## What it does

- First run in an empty config folder: links the node in the browser (like `sgl login`),
  registers it with `node_kind: "upstream"`, `tee_type: "none"`, `supported_runtimes: ["upstream"]`
  and the Grid model ids, then attests. A folder that holds a normal node is refused (use its own
  `--config-dir`), and an upstream folder is refused by a plain `sgl start`.
- The provider is probed before registering, so a wrong key or URL never uses up a registration.
- No model download, no llama-server or MLX. Chat only: embeddings, images, video, speech,
  transcription and System One are off. Never TEE or confidential: the provider can read prompts.
- Streaming jobs call the upstream with `stream: true` and `stream_options.include_usage`.

## Failures

- 401/403 from the upstream: the node logs "upstream key rejected", stops advertising its models
  and refuses every job until restarted with a working key.
- 429 or 5xx: that job fails (reason carries the status only, never the response body).
- Health: `GET {base}/models` at most once a minute; if that fails, one 1-token chat. An
  unreachable upstream makes the node unhealthy (no models advertised), never a crash.
- Billing: reported usage is capped to the request (completion at `max_tokens`, prompt at the
  request size in bytes + 512), so an inflated count from the upstream cannot overbill.
- Register 403 `{code:'upstream_invite_only'}`: prints "Upstream mode is invite-only for now. Ask
  the Singularity Layer team to enable your wallet." and exits non-zero.
