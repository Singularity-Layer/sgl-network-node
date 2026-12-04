use chacha20poly1305::{
    aead::{Aead, KeyInit, OsRng, Payload},
    XChaCha20Poly1305, XNonce,
};
use hkdf::Hkdf;
use rand::RngCore;
use sha2::{Digest, Sha256};
use x25519_dalek::{EphemeralSecret, PublicKey, StaticSecret};

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct TranscriptionEnvelope {
    ciphertext: String,
    client_ephemeral_pubkey: String,
    client_response_pubkey: String,
    algorithm: String,
    encoding: String,
}

/// Hard cap on a sealed prompt blob (base58 chars) from an untrusted orchestrator,
/// so a malicious/huge payload can't force an unbounded base58-decode + allocation
/// before we ever look at it. 8 MiB of base58 is far more than any real prompt.
const MAX_SEALED_B58_LEN: usize = 8 * 1024 * 1024;

/// Wire algorithm tags.
const ALGO_V1: &str = "x25519-xchacha20poly1305";
pub const ALGO_V2: &str = "x25519-xchacha20poly1305-hkdf-v2";
/// Streaming output: same primitives as v2, but one stream ephemeral key + one
/// derived output key for the whole stream, and a per-chunk AAD that binds the
/// chunk's sequence number and final-flag (so a relay can't drop/reorder/truncate).
pub const ALGO_V2_STREAM: &str = "x25519-xchacha20poly1305-hkdf-v2-stream";

// v2 HKDF domain separation. Must match the orchestrator + cloud e2e.ts byte-for-byte.
const HKDF_SALT: &[u8] = b"sgl-e2e-v2-salt";
const HKDF_INFO_INPUT: &[u8] = b"sgl-e2e-v2-input";
const HKDF_INFO_OUTPUT: &[u8] = b"sgl-e2e-v2-output";

/// Which E2E scheme a payload used. The node replies in the same version it received.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncVersion {
    V1,
    V2,
    /// Hybrid post-quantum (X25519 + ML-KEM-768), see `crate::e2e_v3`.
    V3,
}

/// A decrypted job payload plus everything needed to seal the reply in the same version.
pub struct Unsealed {
    pub inner: serde_json::Value,
    pub response_pub: Option<[u8; 32]>,
    /// v3 only: the caller's ML-KEM-768 reply key (validated, 1184 bytes).
    pub response_kem: Option<Vec<u8>>,
    pub version: EncVersion,
}

/// v2 key derivation: HKDF-SHA256 over the raw X25519 shared secret with a
/// domain-separating `info`. Replaces v1's bare SHA256(shared).
fn hkdf_key(shared: &[u8; 32], info: &[u8]) -> [u8; 32] {
    let hk = Hkdf::<Sha256>::new(Some(HKDF_SALT), shared);
    let mut okm = [0u8; 32];
    hk.expand(info, &mut okm)
        .expect("hkdf expand 32 bytes is valid");
    okm
}

/// AAD bound into a v2 *input* (client → node): the recipient node key, the
/// sender's ephemeral key, and — critically — the response key. Binding the
/// response key means a relay (orchestrator) that swaps it to redirect the reply
/// breaks input decryption instead of silently succeeding.
fn aad_input(node_b58: &str, eph_b58: &str, resp_b58: &str) -> Vec<u8> {
    format!("sgl-aad/v2/input|node={node_b58}|eph={eph_b58}|resp={resp_b58}").into_bytes()
}

/// AAD bound into a v2 *output* (node → caller): the recipient response key and
/// the node's ephemeral key.
fn aad_output(resp_b58: &str, eph_b58: &str) -> Vec<u8> {
    format!("sgl-aad/v2/output|resp={resp_b58}|eph={eph_b58}").into_bytes()
}

/// AAD bound into a v2 *stream* chunk (node → caller, one of many): the response
/// key, the (fixed) stream ephemeral key, a per-request `nonce` chosen by the
/// client (binds the whole stream to this specific request), the chunk sequence
/// number, and whether this is the final chunk. Binding seq+final makes
/// drop/reorder/truncate/inject detectable client-side — the client enforces seq
/// 0,1,2… ending in final=1; binding the nonce defeats any cross-request splice.
fn aad_stream(resp_b58: &str, eph_b58: &str, nonce_b58: &str, seq: u64, is_final: bool) -> Vec<u8> {
    let f = if is_final { 1 } else { 0 };
    format!("sgl-aad/v2/stream|resp={resp_b58}|eph={eph_b58}|nonce={nonce_b58}|seq={seq}|final={f}")
        .into_bytes()
}

fn bs58_to_32(s: &str) -> Result<[u8; 32], String> {
    let v = bs58::decode(s)
        .into_vec()
        .map_err(|e| format!("bad base58: {e}"))?;
    if v.len() != 32 {
        return Err(format!("expected 32 bytes, got {}", v.len()));
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&v);
    Ok(out)
}

/// If the job payload is sealed (`enc` object present), decrypt it with the node's
/// X25519 key and return (plaintext_payload, response_pubkey, version). Otherwise
/// return the payload unchanged (the plaintext path). Supports both v1 (legacy
/// SHA256 KDF, no AAD) and v2 (HKDF + AAD) by the `enc.algorithm` tag.
pub fn unseal_input(
    payload: &serde_json::Value,
    node_ed25519_secret: &[u8; 32],
) -> Result<(serde_json::Value, Option<[u8; 32]>, EncVersion), String> {
    unseal_input_full(payload, node_ed25519_secret).map(|u| (u.inner, u.response_pub, u.version))
}

/// `unseal_input` plus the v3 reply KEM key. Accepts v1 (legacy), v2 and v3 (hybrid PQ,
/// generic lane only: every media/multimodal lane below still requires exactly v2).
pub fn unseal_input_full(
    payload: &serde_json::Value,
    node_ed25519_secret: &[u8; 32],
) -> Result<Unsealed, String> {
    let enc = match payload.get("enc") {
        Some(e) if e.is_object() => e,
        _ => {
            return Ok(Unsealed {
                inner: payload.clone(),
                response_pub: None,
                response_kem: None,
                version: EncVersion::V1,
            })
        }
    };

    let ciphertext_b58 = enc
        .get("ciphertext")
        .and_then(|v| v.as_str())
        .ok_or("enc.ciphertext missing")?;
    let multimodal = enc.get("embedding_protocol").is_some();
    if multimodal
        && (enc.get("embedding_protocol").and_then(|v| v.as_str()) != Some(crate::eg2::PROTOCOL)
            || enc.get("encoding").and_then(|v| v.as_str()) != Some("base64")
            || enc.get("payload_encoding").and_then(|v| v.as_str()) != Some("utf-8")
            || enc.get("algorithm").and_then(|v| v.as_str()) != Some(ALGO_V2))
    {
        return Err("invalid multimodal input envelope".into());
    }
    // Transcription audio uses the same sealed v2 envelope discipline: base64, utf-8,
    // v2 only, with the protocol authenticated inside the envelope.
    let transcription = payload.get("transcription_reservation").is_some();
    if transcription {
        let parsed: TranscriptionEnvelope = serde_json::from_value(enc.clone())
            .map_err(|_| "invalid transcription input envelope")?;
        if parsed.algorithm != ALGO_V2 || parsed.encoding != "base64" {
            return Err("invalid transcription input envelope".into());
        }
        // Parsing above rejects unknown fields and proves these exact values exist. The
        // generic decrypt path below reads the same object and keeps one crypto implementation.
        let _ = (
            parsed.ciphertext,
            parsed.client_ephemeral_pubkey,
            parsed.client_response_pubkey,
        );
    }
    // Speech text: same strict v2/base64 envelope, a much smaller cap, and never both lanes.
    let speech = payload.get("speech_reservation").is_some();
    if speech {
        if transcription {
            return Err("ambiguous sealed media lane".into());
        }
        let parsed: TranscriptionEnvelope =
            serde_json::from_value(enc.clone()).map_err(|_| "invalid speech input envelope")?;
        if parsed.algorithm != ALGO_V2 || parsed.encoding != "base64" {
            return Err("invalid speech input envelope".into());
        }
        let _ = (
            parsed.ciphertext,
            parsed.client_ephemeral_pubkey,
            parsed.client_response_pubkey,
        );
    }
    // Image prompts: the same strict v2/base64 envelope, their own small cap, one lane only.
    let image = payload.get("image_reservation").is_some();
    if image {
        if transcription || speech || multimodal {
            return Err("ambiguous sealed media lane".into());
        }
        let parsed: TranscriptionEnvelope =
            serde_json::from_value(enc.clone()).map_err(|_| "invalid image input envelope")?;
        if parsed.algorithm != ALGO_V2 || parsed.encoding != "base64" {
            return Err("invalid image input envelope".into());
        }
        let _ = (
            parsed.ciphertext,
            parsed.client_ephemeral_pubkey,
            parsed.client_response_pubkey,
        );
    }
    let encoded_cap = if multimodal {
        32 * 1024 * 1024 + 256
    } else if transcription {
        // 60 s PCM (1,920,000 bytes) plus canonical JSON and AEAD overhead.
        8 * 1024 * 1024 + 4096
    } else if speech {
        crate::tts::MAX_SEALED_INPUT.div_ceil(3) * 4
    } else if image {
        crate::image::MAX_SEALED_INPUT.div_ceil(3) * 4
    } else {
        MAX_SEALED_B58_LEN
    };
    if ciphertext_b58.len() > encoded_cap {
        return Err("sealed ciphertext exceeds maximum size".to_string());
    }
    let ephemeral_b58 = enc
        .get("client_ephemeral_pubkey")
        .and_then(|v| v.as_str())
        .ok_or("enc.client_ephemeral_pubkey missing")?;
    let response_b58 = enc
        .get("client_response_pubkey")
        .and_then(|v| v.as_str())
        .ok_or("enc.client_response_pubkey missing")?;

    // Encoding negotiation (mirrors the fail-closed algorithm negotiation below):
    // `encoding: "base64"` = linear-time base64 for large payloads; ABSENT = legacy
    // base58; anything else is rejected rather than guessed. Pubkeys stay base58
    // always (32 bytes — base58 is fine there and they feed the AAD strings verbatim).
    // Match on the raw value so a PRESENT-but-non-string `encoding` (null, 123, {})
    // is rejected too — only a truly ABSENT field means legacy base58 (Codex caveat:
    // `.and_then(as_str)` would have silently treated `encoding: null` as absent).
    let ciphertext = match enc.get("encoding") {
        Some(v) => match v.as_str() {
            Some("base64") => {
                use base64::Engine as _;
                base64::engine::general_purpose::STANDARD
                    .decode(ciphertext_b58)
                    .map_err(|e| format!("bad ciphertext base64: {e}"))?
            }
            _ => return Err(format!("unsupported enc.encoding: {v}")),
        },
        None => bs58::decode(ciphertext_b58)
            .into_vec()
            .map_err(|e| format!("bad ciphertext base58: {e}"))?,
    };
    if multimodal && ciphertext.len() > crate::embedding_input::MAX_ENCODED_BODY + 40 {
        return Err("multimodal ciphertext exceeds decoded limit".into());
    }
    if transcription && ciphertext.len() > crate::stt::MAX_INPUT_FRAME {
        return Err("transcription ciphertext exceeds decoded limit".into());
    }
    if speech && ciphertext.len() > crate::tts::MAX_SEALED_INPUT {
        return Err("speech ciphertext exceeds decoded limit".into());
    }
    if image && ciphertext.len() > crate::image::MAX_SEALED_INPUT {
        return Err("image ciphertext exceeds decoded limit".into());
    }
    let ephemeral = bs58_to_32(ephemeral_b58)?;
    let response_pub = bs58_to_32(response_b58)?;

    let kp = EncryptionKeypair::from_ed25519_seed(node_ed25519_secret);

    // Fail-closed algorithm negotiation: v3 (hybrid PQ), v2, explicit/absent v1 (legacy,
    // accepted during rollout), and ANYTHING ELSE is rejected rather than silently
    // downgraded to v1.
    let mut response_kem: Option<Vec<u8>> = None;
    let (plaintext, version) = match enc.get("algorithm").and_then(|v| v.as_str()) {
        Some(a) if a == crate::e2e_v3::ALGO_V3 => {
            // Never on a media/multimodal lane (they require exactly v2 above), always base64.
            if multimodal || transcription || speech || image {
                return Err("e2e v3 is not supported on this lane".into());
            }
            if enc.get("encoding").and_then(|v| v.as_str()) != Some("base64") {
                return Err("e2e v3 requires base64 encoding".into());
            }
            let kem = crate::e2e_v3::node_kem().ok_or("this node has no ML-KEM key (e2e v3 unavailable)")?;
            let kem_ct = enc
                .get("kem_ciphertext")
                .and_then(|v| v.as_str())
                .ok_or("enc.kem_ciphertext missing")?;
            let resp_kem = enc
                .get("client_response_kem_pubkey")
                .and_then(|v| v.as_str())
                .ok_or("enc.client_response_kem_pubkey missing")?;
            let (pt, resp_kem_bytes) = crate::e2e_v3::open_input(
                &kp.secret,
                kem,
                &crate::e2e_v3::InputV3 {
                    node_x_b58: &kp.public_key_bs58(),
                    eph_b58: ephemeral_b58,
                    eph: ephemeral,
                    kem_ct_b64: kem_ct,
                    resp_b58: response_b58,
                    resp_kem_b64: resp_kem,
                    ciphertext: &ciphertext,
                },
            )?;
            response_kem = Some(resp_kem_bytes);
            (pt, EncVersion::V3)
        }
        Some(a) if a == ALGO_V2 => {
            let aad = aad_input(&kp.public_key_bs58(), ephemeral_b58, response_b58);
            (
                kp.decrypt_v2(&ephemeral, &ciphertext, &aad)?,
                EncVersion::V2,
            )
        }
        Some(a) if a == ALGO_V1 => (kp.decrypt(&ephemeral, &ciphertext)?, EncVersion::V1),
        None => (kp.decrypt(&ephemeral, &ciphertext)?, EncVersion::V1),
        Some(other) => return Err(format!("unsupported enc.algorithm: {other}")),
    };

    let inner: serde_json::Value = serde_json::from_slice(&plaintext)
        .map_err(|e| format!("decrypted payload is not valid JSON: {e}"))?;

    if multimodal
        && inner.get("embedding_protocol").and_then(|v| v.as_str()) != Some(crate::eg2::PROTOCOL)
    {
        return Err("sealed multimodal protocol mismatch".into());
    }
    if transcription && inner.get("protocol").and_then(|v| v.as_str()) != Some(crate::stt::PROTOCOL)
    {
        return Err("sealed transcription protocol mismatch".into());
    }
    if speech && inner.get("protocol").and_then(|v| v.as_str()) != Some(crate::tts::PROTOCOL) {
        return Err("sealed speech protocol mismatch".into());
    }
    if image && inner.get("protocol").and_then(|v| v.as_str()) != Some(crate::image::PROTOCOL) {
        return Err("sealed image protocol mismatch".into());
    }
    Ok(Unsealed {
        inner,
        response_pub: Some(response_pub),
        response_kem,
        version,
    })
}

pub struct EncryptionKeypair {
    secret: StaticSecret,
    public: PublicKey,
}

impl EncryptionKeypair {
    pub fn from_ed25519_seed(ed25519_secret: &[u8; 32]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(b"sgl-x25519-derive:");
        hasher.update(ed25519_secret);
        let derived: [u8; 32] = hasher.finalize().into();

        let secret = StaticSecret::from(derived);
        let public = PublicKey::from(&secret);
        Self { secret, public }
    }

    pub fn public_key_bs58(&self) -> String {
        bs58::encode(self.public.as_bytes()).into_string()
    }

    /// Raw 32-byte X25519 public key (for the #94 keybind signature blob).
    pub fn public_key_bytes(&self) -> [u8; 32] {
        *self.public.as_bytes()
    }

    fn shared_with(&self, sender_public: &[u8; 32]) -> Result<[u8; 32], String> {
        let sender_pk = PublicKey::from(*sender_public);
        let shared = self.secret.diffie_hellman(&sender_pk);
        // Reject low-order/contributory-failure points (all-zero shared secret).
        if !shared.was_contributory() {
            return Err("invalid peer key (non-contributory shared secret)".to_string());
        }
        Ok(*shared.as_bytes())
    }

    /// v1 decrypt: bare SHA256(shared) key, no AAD.
    pub fn decrypt(&self, sender_public: &[u8; 32], ciphertext: &[u8]) -> Result<Vec<u8>, String> {
        if ciphertext.len() < 24 {
            return Err("Ciphertext too short".to_string());
        }
        let shared = self.shared_with(sender_public)?;
        let symmetric_key: [u8; 32] = Sha256::digest(shared).into();

        let nonce = XNonce::from_slice(&ciphertext[..24]);
        let cipher = XChaCha20Poly1305::new_from_slice(&symmetric_key)
            .map_err(|e| format!("Cipher init failed: {e}"))?;
        cipher
            .decrypt(nonce, &ciphertext[24..])
            .map_err(|e| format!("Decryption failed: {e}"))
    }

    /// v2 decrypt: HKDF-SHA256 key + AEAD AAD.
    pub fn decrypt_v2(
        &self,
        sender_public: &[u8; 32],
        ciphertext: &[u8],
        aad: &[u8],
    ) -> Result<Vec<u8>, String> {
        if ciphertext.len() < 24 {
            return Err("Ciphertext too short".to_string());
        }
        let shared = self.shared_with(sender_public)?;
        let symmetric_key = hkdf_key(&shared, HKDF_INFO_INPUT);

        let nonce = XNonce::from_slice(&ciphertext[..24]);
        let cipher = XChaCha20Poly1305::new_from_slice(&symmetric_key)
            .map_err(|e| format!("Cipher init failed: {e}"))?;
        cipher
            .decrypt(
                nonce,
                Payload {
                    msg: &ciphertext[24..],
                    aad,
                },
            )
            .map_err(|e| format!("Decryption failed: {e}"))
    }
}

/// v1 seal to a recipient X25519 key: bare SHA256(shared) key, no AAD.
pub fn encrypt_for_recipient(
    recipient_public: &[u8; 32],
    plaintext: &[u8],
) -> Result<(Vec<u8>, [u8; 32]), String> {
    seal_common(recipient_public, plaintext, None)
}

/// v2 seal to a recipient X25519 key: HKDF-SHA256 key + AEAD AAD binding the
/// recipient (response) key and the node ephemeral key.
pub fn encrypt_for_recipient_v2(
    recipient_public: &[u8; 32],
    plaintext: &[u8],
) -> Result<(Vec<u8>, [u8; 32]), String> {
    let recipient_b58 = bs58::encode(recipient_public).into_string();
    seal_common(recipient_public, plaintext, Some(recipient_b58))
}

/// Shared seal path. `v2_recipient_b58 = Some(..)` selects v2 (HKDF + AAD); `None`
/// is v1 (SHA256, no AAD).
fn seal_common(
    recipient_public: &[u8; 32],
    plaintext: &[u8],
    v2_recipient_b58: Option<String>,
) -> Result<(Vec<u8>, [u8; 32]), String> {
    let ephemeral_secret = EphemeralSecret::random_from_rng(OsRng);
    let ephemeral_public = PublicKey::from(&ephemeral_secret);

    let recipient_pk = PublicKey::from(*recipient_public);
    let shared = ephemeral_secret.diffie_hellman(&recipient_pk);
    if !shared.was_contributory() {
        return Err("invalid recipient key (non-contributory shared secret)".to_string());
    }

    let mut nonce_bytes = [0u8; 24];
    OsRng.fill_bytes(&mut nonce_bytes);
    let nonce = XNonce::from_slice(&nonce_bytes);

    let (symmetric_key, aad): ([u8; 32], Option<Vec<u8>>) = match &v2_recipient_b58 {
        Some(resp_b58) => {
            let eph_b58 = bs58::encode(ephemeral_public.as_bytes()).into_string();
            (
                hkdf_key(shared.as_bytes(), HKDF_INFO_OUTPUT),
                Some(aad_output(resp_b58, &eph_b58)),
            )
        }
        None => (Sha256::digest(shared.as_bytes()).into(), None),
    };

    let cipher = XChaCha20Poly1305::new_from_slice(&symmetric_key)
        .map_err(|e| format!("Cipher init failed: {e}"))?;
    let ciphertext = match &aad {
        Some(a) => cipher.encrypt(
            nonce,
            Payload {
                msg: plaintext,
                aad: a,
            },
        ),
        None => cipher.encrypt(nonce, plaintext),
    }
    .map_err(|e| format!("Encryption failed: {e}"))?;

    let mut output = Vec::with_capacity(24 + ciphertext.len());
    output.extend_from_slice(&nonce_bytes);
    output.extend_from_slice(&ciphertext);
    Ok((output, *ephemeral_public.as_bytes()))
}

/// Seals a sequence of output chunks for one streaming response. One stream
/// ephemeral key is generated and one output key derived for the whole stream;
/// each chunk gets a fresh nonce and an AAD that binds its `seq` and `final` flag.
/// The client derives the same output key once (from the stream ephemeral carried
/// on chunk 0) and opens each chunk, enforcing ordering + termination.
pub struct StreamSealer {
    out_key: [u8; 32],
    eph_pub_b58: String,
    resp_b58: String,
    req_nonce_b58: String,
}

impl StreamSealer {
    /// `recipient_response_public` is the caller's X25519 response key (same key
    /// the non-stream v2 reply is sealed to). `req_nonce_b58` is the client's
    /// per-request nonce (taken from the sealed prompt), bound into every chunk AAD.
    pub fn new(recipient_response_public: &[u8; 32], req_nonce_b58: &str) -> Result<Self, String> {
        let ephemeral_secret = EphemeralSecret::random_from_rng(OsRng);
        let ephemeral_public = PublicKey::from(&ephemeral_secret);

        let recipient_pk = PublicKey::from(*recipient_response_public);
        let shared = ephemeral_secret.diffie_hellman(&recipient_pk);
        if !shared.was_contributory() {
            return Err("invalid recipient key (non-contributory shared secret)".to_string());
        }

        Ok(Self {
            out_key: hkdf_key(shared.as_bytes(), HKDF_INFO_OUTPUT),
            eph_pub_b58: bs58::encode(ephemeral_public.as_bytes()).into_string(),
            resp_b58: bs58::encode(recipient_response_public).into_string(),
            req_nonce_b58: req_nonce_b58.to_string(),
        })
    }

    /// The stream ephemeral public key (base58). Sent to the client on chunk 0;
    /// the client derives the output key from it and binds it into every AAD.
    pub fn ephemeral_public_b58(&self) -> &str {
        &self.eph_pub_b58
    }

    /// Seal one chunk. Returns base58(`nonce || ciphertext`).
    pub fn seal_chunk(&self, plaintext: &[u8], seq: u64, is_final: bool) -> Result<String, String> {
        let mut nonce_bytes = [0u8; 24];
        OsRng.fill_bytes(&mut nonce_bytes);
        let nonce = XNonce::from_slice(&nonce_bytes);

        let aad = aad_stream(
            &self.resp_b58,
            &self.eph_pub_b58,
            &self.req_nonce_b58,
            seq,
            is_final,
        );
        let cipher = XChaCha20Poly1305::new_from_slice(&self.out_key)
            .map_err(|e| format!("Cipher init failed: {e}"))?;
        let ciphertext = cipher
            .encrypt(
                nonce,
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .map_err(|e| format!("Encryption failed: {e}"))?;

        let mut out = Vec::with_capacity(24 + ciphertext.len());
        out.extend_from_slice(&nonce_bytes);
        out.extend_from_slice(&ciphertext);
        Ok(bs58::encode(&out).into_string())
    }
}

/// Test-only client half of the v2 protocol (what SDKs/the cloud do), so node-level tests can
/// drive a sealed job end to end without duplicating private crypto.
#[cfg(test)]
pub(crate) mod test_client {
    use super::*;

    /// Seal `plaintext` to a node as a v2 base64 input envelope. Returns the `enc` object.
    pub fn seal_input_v2(
        node_public_b58: &str,
        ephemeral_secret: [u8; 32],
        response_public: &[u8; 32],
        plaintext: &[u8],
    ) -> serde_json::Value {
        use base64::Engine;
        let eph = StaticSecret::from(ephemeral_secret);
        let eph_pub = PublicKey::from(&eph);
        let node_pub = bs58_to_32(node_public_b58).unwrap();
        let shared = eph.diffie_hellman(&PublicKey::from(node_pub));
        let key = hkdf_key(shared.as_bytes(), HKDF_INFO_INPUT);
        let eph_b58 = bs58::encode(eph_pub.as_bytes()).into_string();
        let resp_b58 = bs58::encode(response_public).into_string();
        let aad = aad_input(node_public_b58, &eph_b58, &resp_b58);
        let nonce = [0x31u8; 24];
        let sealed = XChaCha20Poly1305::new_from_slice(&key)
            .unwrap()
            .encrypt(XNonce::from_slice(&nonce), Payload { msg: plaintext, aad: &aad })
            .unwrap();
        let mut blob = nonce.to_vec();
        blob.extend(sealed);
        serde_json::json!({
            "ciphertext": base64::engine::general_purpose::STANDARD.encode(blob),
            "client_ephemeral_pubkey": eph_b58,
            "client_response_pubkey": resp_b58,
            "algorithm": ALGO_V2,
            "encoding": "base64",
        })
    }

    /// Open a v2 sealed result with the client's response secret.
    pub fn open_result_v2(
        response_secret: [u8; 32],
        node_ephemeral_public: &[u8; 32],
        sealed: &[u8],
    ) -> Vec<u8> {
        let resp = StaticSecret::from(response_secret);
        let resp_b58 = bs58::encode(PublicKey::from(&resp).as_bytes()).into_string();
        let eph_b58 = bs58::encode(node_ephemeral_public).into_string();
        let shared = resp.diffie_hellman(&PublicKey::from(*node_ephemeral_public));
        let key = hkdf_key(shared.as_bytes(), HKDF_INFO_OUTPUT);
        let aad = aad_output(&resp_b58, &eph_b58);
        XChaCha20Poly1305::new_from_slice(&key)
            .unwrap()
            .decrypt(XNonce::from_slice(&sealed[..24]), Payload { msg: &sealed[24..], aad: &aad })
            .unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Vector produced by the cloud/orchestrator TS (sgl-network-cloud/src/lib/e2e.ts)
    // sealInputV2 with node ed25519 secret = [0x42;32]. Proves browser-seal →
    // node-decrypt is byte-compatible across Rust + TS (HKDF + AAD + base58).
    #[test]
    fn ts_v2_input_vector_decrypts() {
        let node_secret = [0x42u8; 32];
        let payload = serde_json::json!({
            "enc": {
                "ciphertext": "gbEA6dFFVPxdar6e8QsjPKWj7xHcBo32nAqweQC5arnt4M5LmHhjREKoUTdVZsU6mmkxKu1XmvEo4oG8EUySndq2ytTyzDgyfMjyBSmPE2fqjdPDzKYtdrC2kZbAfCXv227GczHgmtQBqchA5qMB5ydxgxYnk9V8jb8sifTjHM61iEQkisdwYCqna",
                "client_ephemeral_pubkey": "DQFdwcBsqukJEBn9UNfQruaTHKHxHFMVRA2B5qZuFdfB",
                "client_response_pubkey": "2L54SXdEHm5mraF2X2GPid3m4PSkwVehEvhk487mWTx8",
                "algorithm": "x25519-xchacha20poly1305-hkdf-v2"
            }
        });
        let (inner, resp, ver) = unseal_input(&payload, &node_secret).expect("v2 decrypt");
        assert_eq!(ver, EncVersion::V2);
        assert!(resp.is_some());
        let expected: serde_json::Value = serde_json::from_str(
            "{\"messages\":[{\"role\":\"user\",\"content\":\"cross-lang v2 test\"}],\"temperature\":0.7,\"max_tokens\":512}"
        ).unwrap();
        assert_eq!(inner, expected);
    }

    // Tampering with the response key (as a malicious relay would) must break
    // input decryption, because it's bound into the AAD.
    #[test]
    fn v2_response_key_swap_is_rejected() {
        let node_secret = [0x42u8; 32];
        let payload = serde_json::json!({
            "enc": {
                "ciphertext": "gbEA6dFFVPxdar6e8QsjPKWj7xHcBo32nAqweQC5arnt4M5LmHhjREKoUTdVZsU6mmkxKu1XmvEo4oG8EUySndq2ytTyzDgyfMjyBSmPE2fqjdPDzKYtdrC2kZbAfCXv227GczHgmtQBqchA5qMB5ydxgxYnk9V8jb8sifTjHM61iEQkisdwYCqna",
                "client_ephemeral_pubkey": "DQFdwcBsqukJEBn9UNfQruaTHKHxHFMVRA2B5qZuFdfB",
                "client_response_pubkey": "11111111111111111111111111111111", // swapped
                "algorithm": "x25519-xchacha20poly1305-hkdf-v2"
            }
        });
        assert!(unseal_input(&payload, &node_secret).is_err());
    }

    // Stream sealer: a recipient derives the output key once from chunk 0's
    // ephemeral, then opens each chunk with the seq/final-bound AAD. Proves the
    // exact contract the browser client implements.
    #[test]
    fn v2_stream_roundtrip_and_integrity() {
        let resp_secret = StaticSecret::from([0x09u8; 32]);
        let resp_pub = PublicKey::from(&resp_secret);
        let req_nonce = "ReqNonceTestVector11111";
        let sealer = StreamSealer::new(resp_pub.as_bytes(), req_nonce).unwrap();
        let eph_b58 = sealer.ephemeral_public_b58().to_string();
        let resp_b58 = bs58::encode(resp_pub.as_bytes()).into_string();

        // Recipient derives the output key once from the stream ephemeral (chunk 0).
        let node_eph = bs58_to_32(&eph_b58).unwrap();
        let shared = resp_secret.diffie_hellman(&PublicKey::from(node_eph));
        let key = hkdf_key(shared.as_bytes(), HKDF_INFO_OUTPUT);
        let cipher = XChaCha20Poly1305::new_from_slice(&key).unwrap();

        let open = |b58: &str, seq: u64, is_final: bool| -> Result<Vec<u8>, ()> {
            let blob = bs58::decode(b58).into_vec().map_err(|_| ())?;
            let aad = aad_stream(&resp_b58, &eph_b58, req_nonce, seq, is_final);
            cipher
                .decrypt(
                    XNonce::from_slice(&blob[..24]),
                    Payload {
                        msg: &blob[24..],
                        aad: &aad,
                    },
                )
                .map_err(|_| ())
        };

        let c0 = sealer.seal_chunk(b"Hello, ", 0, false).unwrap();
        let c1 = sealer.seal_chunk(b"world", 1, false).unwrap();
        let c2 = sealer.seal_chunk(b"", 2, true).unwrap();

        assert_eq!(open(&c0, 0, false).unwrap(), b"Hello, ");
        assert_eq!(open(&c1, 1, false).unwrap(), b"world");
        assert_eq!(open(&c2, 2, true).unwrap(), b"");

        // Wrong seq (reorder/replay) must fail — AAD binds the sequence number.
        assert!(open(&c1, 0, false).is_err());
        // A non-final chunk presented as final (truncation forgery) must fail.
        assert!(open(&c1, 1, true).is_err());
    }

    // Rust v2 seal → Rust v2 open round-trip (output direction self-consistency).
    #[test]
    fn v2_output_roundtrip() {
        let resp_secret = StaticSecret::from([0x07u8; 32]);
        let resp_pub = PublicKey::from(&resp_secret);
        let msg = b"hello v2 output";
        let (blob, node_eph) = encrypt_for_recipient_v2(resp_pub.as_bytes(), msg).unwrap();
        // Recompute the way a recipient would: shared = resp_secret * node_eph.
        let shared = resp_secret.diffie_hellman(&PublicKey::from(node_eph));
        let key = hkdf_key(shared.as_bytes(), HKDF_INFO_OUTPUT);
        let aad = aad_output(
            &bs58::encode(resp_pub.as_bytes()).into_string(),
            &bs58::encode(node_eph).into_string(),
        );
        let cipher = XChaCha20Poly1305::new_from_slice(&key).unwrap();
        let nonce = XNonce::from_slice(&blob[..24]);
        let pt = cipher
            .decrypt(
                nonce,
                Payload {
                    msg: &blob[24..],
                    aad: &aad,
                },
            )
            .unwrap();
        assert_eq!(pt, msg);
    }
    #[test]
    fn speech_v2_seal_is_strict_and_lane_exclusive() {
        use base64::Engine;
        let node_seed = [0x42; 32];
        let node = EncryptionKeypair::from_ed25519_seed(&node_seed);
        let ephemeral = StaticSecret::from([0x14; 32]);
        let ephemeral_pub = PublicKey::from(&ephemeral);
        let response_pub = PublicKey::from(&StaticSecret::from([0x1a; 32]));
        let eph_b58 = bs58::encode(ephemeral_pub.as_bytes()).into_string();
        let resp_b58 = bs58::encode(response_pub.as_bytes()).into_string();
        let seal = |inner: &serde_json::Value| {
            let shared = ephemeral.diffie_hellman(&node.public);
            let key = hkdf_key(shared.as_bytes(), HKDF_INFO_INPUT);
            let cipher = XChaCha20Poly1305::new_from_slice(&key).unwrap();
            let aad = aad_input(&node.public_key_bs58(), &eph_b58, &resp_b58);
            let nonce = [0x28; 24];
            let encrypted = cipher
                .encrypt(
                    XNonce::from_slice(&nonce),
                    Payload {
                        msg: inner.to_string().as_bytes(),
                        aad: &aad,
                    },
                )
                .unwrap();
            let mut blob = nonce.to_vec();
            blob.extend(encrypted);
            serde_json::json!({
                "enc":{"ciphertext":base64::engine::general_purpose::STANDARD.encode(blob),"algorithm":ALGO_V2,"encoding":"base64","client_ephemeral_pubkey":eph_b58,"client_response_pubkey":resp_b58},
                "speech_reservation":{}
            })
        };
        let inner =
            serde_json::json!({"protocol": crate::tts::PROTOCOL, "input": {"data": "aGk="}});
        let payload = seal(&inner);
        let (opened, resp, version) = unseal_input(&payload, &node_seed).unwrap();
        assert_eq!((opened, version), (inner, EncVersion::V2));
        assert_eq!(resp.unwrap(), *response_pub.as_bytes());
        for (field, value) in [
            ("encoding", serde_json::json!("base58")),
            ("algorithm", serde_json::json!(ALGO_V1)),
            ("extra", serde_json::json!(true)),
        ] {
            let mut changed = payload.clone();
            changed["enc"][field] = value;
            assert!(unseal_input(&changed, &node_seed).is_err(), "{field}");
        }
        let mut both = payload.clone();
        both["transcription_reservation"] = serde_json::json!({});
        assert!(unseal_input(&both, &node_seed).is_err(), "never both lanes");
        let wrong = seal(&serde_json::json!({"protocol": crate::stt::PROTOCOL}));
        assert!(
            unseal_input(&wrong, &node_seed).is_err(),
            "inner protocol must be speech-v1"
        );
        let mut huge = payload.clone();
        huge["enc"]["ciphertext"] = serde_json::json!("A".repeat(64 * 1024));
        assert!(
            unseal_input(&huge, &node_seed).is_err(),
            "speech cap is small"
        );
    }

    #[test]
    fn transcription_v2_seal_rejects_downgrades_and_response_key_swap() {
        use base64::Engine;
        let node_seed = [0x42; 32];
        let node = EncryptionKeypair::from_ed25519_seed(&node_seed);
        let ephemeral = StaticSecret::from([0x13; 32]);
        let ephemeral_pub = PublicKey::from(&ephemeral);
        let response_pub = PublicKey::from(&StaticSecret::from([0x19; 32]));
        let eph_b58 = bs58::encode(ephemeral_pub.as_bytes()).into_string();
        let resp_b58 = bs58::encode(response_pub.as_bytes()).into_string();
        let shared = ephemeral.diffie_hellman(&node.public);
        let key = hkdf_key(shared.as_bytes(), HKDF_INFO_INPUT);
        let cipher = XChaCha20Poly1305::new_from_slice(&key).unwrap();
        let inner = serde_json::json!({
            "protocol": crate::stt::PROTOCOL, "request_id":"00000000-0000-4000-8000-000000000001",
            "model":crate::stt::MODEL_ID,"model_revision":crate::stt::MODEL_REVISION,
            "model_sha256":crate::stt::MODEL_SHA256,"language":"auto",
            "audio":{"format":"pcm_s16le","sample_rate":16000,"channels":1,"bits_per_sample":16,"sample_count":1,"data":"AAA="}
        });
        let aad = aad_input(&node.public_key_bs58(), &eph_b58, &resp_b58);
        let nonce = [0x27; 24];
        let encrypted = cipher
            .encrypt(
                XNonce::from_slice(&nonce),
                Payload {
                    msg: inner.to_string().as_bytes(),
                    aad: &aad,
                },
            )
            .unwrap();
        let mut blob = nonce.to_vec();
        blob.extend(encrypted);
        let payload = serde_json::json!({
            "enc":{"ciphertext":base64::engine::general_purpose::STANDARD.encode(blob),"algorithm":ALGO_V2,"encoding":"base64", "client_ephemeral_pubkey":eph_b58,"client_response_pubkey":resp_b58},
            "transcription_reservation":{}
        });
        let (opened, _, version) = unseal_input(&payload, &node_seed).unwrap();
        assert_eq!(version, EncVersion::V2);
        assert_eq!(opened, inner);
        for (field, value) in [
            ("encoding", serde_json::json!("base58")),
            ("algorithm", serde_json::json!(ALGO_V1)),
            (
                "client_response_pubkey",
                serde_json::json!("11111111111111111111111111111111"),
            ),
            ("extra", serde_json::json!(true)),
        ] {
            let mut changed = payload.clone();
            changed["enc"][field] = value;
            assert!(unseal_input(&changed, &node_seed).is_err(), "{field}");
        }
    }
}
