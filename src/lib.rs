//! Library surface for the sgl-node crate. The node itself runs as the `sgl` binary
//! (src/main.rs); this lib exposes the inference engines so examples + integration tests
//! can drive them directly (e.g. examples/inproc_batch_test.rs). The binary keeps its own
//! `mod` declarations and does not depend on this lib.

pub mod eg2;
pub mod embedding_input;
pub mod image;
pub mod stt;
pub mod tts;
pub mod video;

#[cfg(feature = "inprocess")]
pub mod embed;
pub mod embed_catalog;
// Exposed for examples/seal_b64_check.rs (cross-language sealed-encoding proof).
pub mod encryption;
// E2E v3 (hybrid X25519 + ML-KEM-768); encryption.rs negotiates it. Its key file helpers
// live in crypto.rs.
pub mod crypto;
pub mod e2e_v3;
pub mod chat_wire;
pub mod inference;
// Engine installer — inference.rs drives the crash-loop auto-swap through it.
#[cfg(feature = "inprocess")]
pub mod inprocess;
pub mod multimodal;
pub mod setup;
// inference.rs labels its backend through it (heartbeat telemetry).
pub mod telemetry;
pub mod toolcall;
// `sgl start --upstream`: serve a provider's OpenAI-compatible API (tests/upstream_mock.rs).
pub mod upstream;
