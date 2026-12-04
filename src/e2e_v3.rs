//! Grid E2E v3: hybrid post-quantum key exchange (X25519 + ML-KEM-768).
//!
//! MUST match SGLNetwork_Orchestrator/src/lib/e2e-v3.ts byte-for-byte. The fixed
//! vectors in `tests/vectors/e2e-v3.json` (an identical copy lives in the orchestrator
//! repo) prove it: these tests re-derive every ciphertext from the listed inputs and
//! open the TypeScript-sealed blobs.
//!
//! ```text
//! ss_x    = X25519(eph_secret, recipient_x25519)              (non-contributory rejected)
//! ct,ss_k = ML-KEM-768.Encaps(recipient_mlkem_pk)
//! th      = SHA256("sgl-e2e-v3-transcript" 0x00 label 0x00
//!                  eph_x25519_pub(32) recipient_x25519(32)
//!                  SHA256(recipient_mlkem_pk)(32) ct(1088))
//! key     = HKDF-SHA256(salt = "sgl-e2e-v3-salt", ikm = ss_k || ss_x,
//!                       info = label 0x00 th, L = 32)
//! ```
//! label = "sgl-e2e-v3-input" (client -> node) or "sgl-e2e-v3-output" (node -> client).
//! An attacker has to break BOTH X25519 and ML-KEM-768 to recover the key. The AEAD
//! (XChaCha20-Poly1305, nonce||ct) is the same as v2.
//!
//! The node's ML-KEM-768 key is independent of its ed25519 identity: a random 64-byte
//! FIPS 203 seed stored next to keypair.json (0600), bound to the identity by the
//! keybind v2 signature (`crypto::sign_keybind_v2`).
//!
//! Library: RustCrypto `ml-kem` (pure Rust, FIPS 203). Not independently audited yet;
//! the hybrid construction means a flaw in it alone does not expose plaintext.

use chacha20poly1305::{
    aead::{Aead, KeyInit as _, OsRng, Payload},
    XChaCha20Poly1305, XNonce,
};
use hkdf::Hkdf;
use ml_kem::ml_kem_768::{Ciphertext, DecapsulationKey, EncapsulationKey};
use ml_kem::{Decapsulate, KeyExport, B32};
use rand::RngCore;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::OnceLock;
use x25519_dalek::{PublicKey, StaticSecret};

/// A sealed v3 reply: (nonce||ct, node X25519 ephemeral public key, ML-KEM ciphertext).
pub type SealedV3 = (Vec<u8>, [u8; 32], Vec<u8>);

pub const ALGO_V3: &str = "x25519mlkem768-xchacha20poly1305-hkdf-v3";
pub const MLKEM768_PUBLIC_KEY_BYTES: usize = 1184;
pub const MLKEM768_CIPHERTEXT_BYTES: usize = 1088;
pub const MLKEM768_SEED_BYTES: usize = 64;

/// File (next to keypair.json) holding the node's ML-KEM-768 seed.
pub const KEM_KEY_FILE: &str = "e2e_mlkem768.json";

const HKDF_SALT: &[u8] = b"sgl-e2e-v3-salt";
const LABEL_INPUT: &str = "sgl-e2e-v3-input";
const LABEL_OUTPUT: &str = "sgl-e2e-v3-output";
const TRANSCRIPT_PREFIX: &[u8] = b"sgl-e2e-v3-transcript";

fn b64() -> base64::engine::GeneralPurpose {
    base64::engine::general_purpose::STANDARD
}

pub fn b64_decode_exact(s: &str, len: usize, what: &str) -> Result<Vec<u8>, String> {
    use base64::Engine as _;
    let v = b64().decode(s).map_err(|_| format!("bad {what} base64"))?;
    if v.len() != len {
        return Err(format!("{what}: expected {len} bytes, got {}", v.len()));
    }
    Ok(v)
}

fn b64_encode(b: &[u8]) -> String {
    use base64::Engine as _;
    b64().encode(b)
}

fn sha256_hex(b: &[u8]) -> String {
    hex::encode(Sha256::digest(b))
}

/// The hybrid combiner. Both shared secrets go into HKDF; both public keys and the KEM
/// ciphertext are bound into the transcript (X-Wing style).
fn v3_key(
    label: &str,
    ss_kem: &[u8],
    ss_x: &[u8; 32],
    eph_x_pub: &[u8; 32],
    recip_x_pub: &[u8; 32],
    recip_kem_pk: &[u8],
    kem_ct: &[u8],
) -> Result<[u8; 32], String> {
    if ss_kem.len() != 32 {
        return Err("invalid ML-KEM shared secret length".into());
    }
    if recip_kem_pk.len() != MLKEM768_PUBLIC_KEY_BYTES || kem_ct.len() != MLKEM768_CIPHERTEXT_BYTES
    {
        return Err("invalid ML-KEM key or ciphertext length".into());
    }
    let mut th = Sha256::new();
    th.update(TRANSCRIPT_PREFIX);
    th.update([0u8]);
    th.update(label.as_bytes());
    th.update([0u8]);
    th.update(eph_x_pub);
    th.update(recip_x_pub);
    th.update(Sha256::digest(recip_kem_pk));
    th.update(kem_ct);
    let th = th.finalize();

    let mut ikm = [0u8; 64];
    ikm[..32].copy_from_slice(ss_kem);
    ikm[32..].copy_from_slice(ss_x);
    let mut info = Vec::with_capacity(label.len() + 1 + 32);
    info.extend_from_slice(label.as_bytes());
    info.push(0);
    info.extend_from_slice(&th);
    let hk = Hkdf::<Sha256>::new(Some(HKDF_SALT), &ikm);
    let mut okm = [0u8; 32];
    hk.expand(&info, &mut okm)
        .expect("hkdf expand 32 bytes is valid");
    ikm.iter_mut().for_each(|b| *b = 0);
    Ok(okm)
}

fn aad_input(
    node_b58: &str,
    node_kem_pk: &[u8],
    eph_b58: &str,
    kem_ct: &[u8],
    resp_b58: &str,
    resp_kem_pk: &[u8],
) -> Vec<u8> {
    format!(
        "sgl-aad/v3/input|node={node_b58}|nodekem={}|eph={eph_b58}|kemct={}|resp={resp_b58}|respkem={}",
        sha256_hex(node_kem_pk),
        sha256_hex(kem_ct),
        sha256_hex(resp_kem_pk)
    )
    .into_bytes()
}

fn aad_output(resp_b58: &str, resp_kem_pk: &[u8], eph_b58: &str, kem_ct: &[u8]) -> Vec<u8> {
    format!(
        "sgl-aad/v3/output|resp={resp_b58}|respkem={}|eph={eph_b58}|kemct={}",
        sha256_hex(resp_kem_pk),
        sha256_hex(kem_ct)
    )
    .into_bytes()
}

fn x25519_shared(secret: &StaticSecret, peer: &[u8; 32]) -> Result<[u8; 32], String> {
    let shared = secret.diffie_hellman(&PublicKey::from(*peer));
    if !shared.was_contributory() {
        return Err("invalid peer key (non-contributory shared secret)".into());
    }
    Ok(*shared.as_bytes())
}

fn encapsulation_key(pk: &[u8]) -> Result<EncapsulationKey, String> {
    let arr = pk
        .try_into()
        .map_err(|_| "invalid ML-KEM-768 public key length".to_string())?;
    EncapsulationKey::new(arr).map_err(|_| "invalid ML-KEM-768 public key".to_string())
}

// ─── node ML-KEM key ────────────────────────────────────────────────────────

pub struct NodeKem {
    dk: DecapsulationKey,
    pk: Vec<u8>,
}

impl NodeKem {
    pub fn from_seed(seed: &[u8; MLKEM768_SEED_BYTES]) -> Self {
        let dk = DecapsulationKey::from_seed((*seed).into());
        let pk = dk.encapsulation_key().to_bytes().to_vec();
        Self { dk, pk }
    }

    pub fn public_key_bytes(&self) -> &[u8] {
        &self.pk
    }

    pub fn public_key_b64(&self) -> String {
        b64_encode(&self.pk)
    }

    /// Load the seed file, or create it (random, 0600, atomic) when absent. A corrupt
    /// file is an error, never silently replaced: replacing it would rotate the key
    /// under clients that just fetched the old one.
    pub fn load_or_create(path: &Path) -> Result<Self, String> {
        if path.exists() {
            crate::crypto::check_file_permissions(path)?;
            let mut raw =
                std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            let parsed = serde_json::from_slice::<serde_json::Value>(&raw);
            raw.fill(0);
            let v = parsed.map_err(|e| format!("parse {}: {e}", path.display()))?;
            if v.get("version").and_then(|x| x.as_u64()) != Some(1)
                || v.get("alg").and_then(|x| x.as_str()) != Some("ml-kem-768")
            {
                return Err(format!(
                    "{}: unsupported key file version/alg",
                    path.display()
                ));
            }
            let seed_b64 = v
                .get("seed_b64")
                .and_then(|x| x.as_str())
                .ok_or("seed_b64 missing")?;
            let mut seed_vec = b64_decode_exact(seed_b64, MLKEM768_SEED_BYTES, "ML-KEM seed")?;
            let mut seed = [0u8; MLKEM768_SEED_BYTES];
            seed.copy_from_slice(&seed_vec);
            let kem = Self::from_seed(&seed);
            seed.iter_mut().for_each(|b| *b = 0);
            seed_vec.iter_mut().for_each(|b| *b = 0);
            return Ok(kem);
        }
        let mut seed = [0u8; MLKEM768_SEED_BYTES];
        OsRng.fill_bytes(&mut seed);
        let mut body =
            serde_json::json!({ "version": 1, "alg": "ml-kem-768", "seed_b64": b64_encode(&seed) })
                .to_string()
                .into_bytes();
        let kem = Self::from_seed(&seed);
        seed.iter_mut().for_each(|b| *b = 0);
        let written = write_new_key_file(path, &body);
        body.fill(0);
        written?;
        Ok(kem)
    }
}

/// Create the key file atomically: a fresh, exclusively-created temp file (0600 on unix),
/// fsync, then rename over the final path. A crash leaves either no key file or a complete one.
fn write_new_key_file(path: &Path, body: &[u8]) -> Result<(), String> {
    use std::io::Write;
    if let Some(parent) = path.parent() {
        crate::crypto::create_secure_dir(parent)?;
    }
    let mut suffix = [0u8; 8];
    OsRng.fill_bytes(&mut suffix);
    let tmp = path.with_extension(format!("json.{}.tmp", hex::encode(suffix)));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let result = (|| {
        let mut f = opts
            .open(&tmp)
            .map_err(|e| format!("create {}: {e}", tmp.display()))?;
        f.write_all(body)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("fsync {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

static NODE_KEM: OnceLock<NodeKem> = OnceLock::new();

/// Install the node's ML-KEM key once at startup. Without it v3 inputs are rejected.
pub fn install_node_kem(kem: NodeKem) -> &'static NodeKem {
    NODE_KEM.get_or_init(|| kem)
}

pub fn node_kem() -> Option<&'static NodeKem> {
    NODE_KEM.get()
}

/// (ML-KEM public key base64, keybind v2 signature) published on every REST heartbeat.
static PUBLISHED: OnceLock<(String, String)> = OnceLock::new();

/// Load (or create) the node's ML-KEM key, sign keybind v2 and arm v3. Returns false
/// (v3 stays off, the node serves v1/v2 exactly as before) on any failure, when the
/// node_id is not a UUID, or when the operator set SGL_E2E_V3=0.
pub fn init_node_kem(
    config_dir: &Path,
    node_secret: &[u8; 32],
    node_id: &str,
    x25519_pub: &[u8; 32],
    key_version: u32,
) -> bool {
    if std::env::var("SGL_E2E_V3")
        .map(|v| v == "0")
        .unwrap_or(false)
    {
        tracing::info!("E2E v3 (hybrid post-quantum) disabled by SGL_E2E_V3=0");
        return false;
    }
    let kem = match NodeKem::load_or_create(&config_dir.join(KEM_KEY_FILE)) {
        Ok(k) => k,
        Err(e) => {
            tracing::warn!("E2E v3 unavailable (ML-KEM key): {e}");
            return false;
        }
    };
    let Some(sig) = crate::crypto::sign_keybind_v2(
        node_secret,
        node_id,
        x25519_pub,
        kem.public_key_bytes(),
        key_version,
    ) else {
        tracing::warn!("E2E v3 unavailable: could not sign keybind v2 (node_id not a UUID?)");
        return false;
    };
    let kem = install_node_kem(kem);
    let _ = PUBLISHED.set((kem.public_key_b64(), sig));
    tracing::info!("E2E v3 armed: hybrid X25519 + ML-KEM-768 key published (keybind v2, key_version={key_version})");
    true
}

pub fn published() -> Option<&'static (String, String)> {
    PUBLISHED.get()
}

// ─── node side ──────────────────────────────────────────────────────────────

/// Fields of a v3 input envelope (already decoded/validated by the caller where noted).
pub struct InputV3<'a> {
    pub node_x_b58: &'a str,
    pub eph_b58: &'a str,
    pub eph: [u8; 32],
    pub kem_ct_b64: &'a str,
    pub resp_b58: &'a str,
    pub resp_kem_b64: &'a str,
    pub ciphertext: &'a [u8], // nonce(24) || ct
}

/// Open a v3 input. Returns (plaintext, reply ML-KEM public key bytes).
pub fn open_input(
    node_x: &StaticSecret,
    kem: &NodeKem,
    i: &InputV3,
) -> Result<(Vec<u8>, Vec<u8>), String> {
    if i.ciphertext.len() < 24 + 16 {
        return Err("Ciphertext too short".into());
    }
    let kem_ct = b64_decode_exact(i.kem_ct_b64, MLKEM768_CIPHERTEXT_BYTES, "kem_ciphertext")?;
    let resp_kem = b64_decode_exact(
        i.resp_kem_b64,
        MLKEM768_PUBLIC_KEY_BYTES,
        "client_response_kem_pubkey",
    )?;
    // Validate the reply key now (FIPS 203 modulus check) so a bad one fails the job
    // before inference, not after.
    encapsulation_key(&resp_kem)?;
    let node_x_pub = *PublicKey::from(node_x).as_bytes();
    let ss_x = x25519_shared(node_x, &i.eph)?;
    let ct: Ciphertext = kem_ct
        .as_slice()
        .try_into()
        .map_err(|_| "invalid kem_ciphertext length".to_string())?;
    let ss_k = kem.dk.decapsulate(&ct);
    let key = v3_key(
        LABEL_INPUT,
        ss_k.as_slice(),
        &ss_x,
        &i.eph,
        &node_x_pub,
        &kem.pk,
        &kem_ct,
    )?;
    let aad = aad_input(
        i.node_x_b58,
        &kem.pk,
        i.eph_b58,
        &kem_ct,
        i.resp_b58,
        &resp_kem,
    );
    let pt = XChaCha20Poly1305::new_from_slice(&key)
        .map_err(|e| format!("Cipher init failed: {e}"))?
        .decrypt(
            XNonce::from_slice(&i.ciphertext[..24]),
            Payload {
                msg: &i.ciphertext[24..],
                aad: &aad,
            },
        )
        .map_err(|e| format!("Decryption failed: {e}"))?;
    Ok((pt, resp_kem))
}

/// Seal a v3 reply. Returns (nonce||ct, node X25519 ephemeral public key, KEM ciphertext).
pub fn seal_output(
    resp_x: &[u8; 32],
    resp_kem_pk: &[u8],
    plaintext: &[u8],
) -> Result<SealedV3, String> {
    let mut eph = [0u8; 32];
    let mut m = [0u8; 32];
    let mut nonce = [0u8; 24];
    OsRng.fill_bytes(&mut eph);
    OsRng.fill_bytes(&mut m);
    OsRng.fill_bytes(&mut nonce);
    let out = seal_output_with(resp_x, resp_kem_pk, plaintext, eph, m, nonce);
    eph.iter_mut().for_each(|b| *b = 0);
    m.iter_mut().for_each(|b| *b = 0);
    out
}

/// Deterministic core of `seal_output` (explicit randomness: fixed test vectors only).
pub(crate) fn seal_output_with(
    resp_x: &[u8; 32],
    resp_kem_pk: &[u8],
    plaintext: &[u8],
    eph_secret: [u8; 32],
    kem_m: [u8; 32],
    nonce: [u8; 24],
) -> Result<SealedV3, String> {
    let ek = encapsulation_key(resp_kem_pk)?;
    let eph = StaticSecret::from(eph_secret);
    let eph_pub = *PublicKey::from(&eph).as_bytes();
    let ss_x = x25519_shared(&eph, resp_x)?;
    let (ct, ss_k) = ek.encapsulate_deterministic(&B32::from(kem_m));
    let key = v3_key(
        LABEL_OUTPUT,
        ss_k.as_slice(),
        &ss_x,
        &eph_pub,
        resp_x,
        resp_kem_pk,
        ct.as_slice(),
    )?;
    let resp_b58 = bs58::encode(resp_x).into_string();
    let eph_b58 = bs58::encode(eph_pub).into_string();
    let aad = aad_output(&resp_b58, resp_kem_pk, &eph_b58, ct.as_slice());
    let sealed = XChaCha20Poly1305::new_from_slice(&key)
        .map_err(|e| format!("Cipher init failed: {e}"))?
        .encrypt(
            XNonce::from_slice(&nonce),
            Payload {
                msg: plaintext,
                aad: &aad,
            },
        )
        .map_err(|e| format!("Encryption failed: {e}"))?;
    let mut out = Vec::with_capacity(24 + sealed.len());
    out.extend_from_slice(&nonce);
    out.extend_from_slice(&sealed);
    Ok((out, eph_pub, ct.to_vec()))
}

/// The JSON result envelope for a v3 reply, field-for-field what node.rs posts as
/// `sealed_result` (it builds it inline because it signs `ciphertext` first). Test-only.
#[cfg(test)]
pub(crate) fn output_envelope(
    sealed: &[u8],
    eph_pub: &[u8; 32],
    kem_ct: &[u8],
) -> serde_json::Value {
    serde_json::json!({
        "ciphertext": b64_encode(sealed),
        "encoding": "base64",
        "ephemeral_public_key": bs58::encode(eph_pub).into_string(),
        "kem_ciphertext": b64_encode(kem_ct),
        "algorithm": ALGO_V3,
    })
}

// ─── test-only client half (what the orchestrator/SDKs do) ───────────────────

#[cfg(test)]
pub(crate) mod test_client {
    use super::*;

    /// Seal an input exactly like `sealToNodeV3` in e2e-v3.ts, with fixed randomness.
    #[allow(clippy::too_many_arguments)]
    pub fn seal_input_with(
        node_x_b58: &str,
        node_kem_pk: &[u8],
        resp_x_b58: &str,
        resp_kem_pk: &[u8],
        plaintext: &[u8],
        eph_secret: [u8; 32],
        kem_m: [u8; 32],
        nonce: [u8; 24],
    ) -> serde_json::Value {
        let node_x: [u8; 32] = bs58::decode(node_x_b58)
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap();
        let ek = encapsulation_key(node_kem_pk).unwrap();
        let eph = StaticSecret::from(eph_secret);
        let eph_pub = *PublicKey::from(&eph).as_bytes();
        let ss_x = x25519_shared(&eph, &node_x).unwrap();
        let (ct, ss_k) = ek.encapsulate_deterministic(&B32::from(kem_m));
        let key = v3_key(
            LABEL_INPUT,
            ss_k.as_slice(),
            &ss_x,
            &eph_pub,
            &node_x,
            node_kem_pk,
            ct.as_slice(),
        )
        .unwrap();
        let eph_b58 = bs58::encode(eph_pub).into_string();
        let aad = aad_input(
            node_x_b58,
            node_kem_pk,
            &eph_b58,
            ct.as_slice(),
            resp_x_b58,
            resp_kem_pk,
        );
        let sealed = XChaCha20Poly1305::new_from_slice(&key)
            .unwrap()
            .encrypt(
                XNonce::from_slice(&nonce),
                Payload {
                    msg: plaintext,
                    aad: &aad,
                },
            )
            .unwrap();
        let mut blob = nonce.to_vec();
        blob.extend(sealed);
        serde_json::json!({
            "algorithm": ALGO_V3,
            "encoding": "base64",
            "ciphertext": b64_encode(&blob),
            "client_ephemeral_pubkey": eph_b58,
            "kem_ciphertext": b64_encode(ct.as_slice()),
            "client_response_pubkey": resp_x_b58,
            "client_response_kem_pubkey": b64_encode(resp_kem_pk),
        })
    }

    /// Open a v3 result envelope with the client's reply keys.
    pub fn open_output(
        resp_x_secret: [u8; 32],
        resp_kem: &NodeKem,
        env: &serde_json::Value,
    ) -> Result<Vec<u8>, String> {
        if env["algorithm"] != ALGO_V3 || env["encoding"] != "base64" {
            return Err("not a v3 envelope".into());
        }
        let resp = StaticSecret::from(resp_x_secret);
        let resp_pub = *PublicKey::from(&resp).as_bytes();
        let eph_b58 = env["ephemeral_public_key"].as_str().ok_or("eph")?;
        let eph: [u8; 32] = bs58::decode(eph_b58)
            .into_vec()
            .map_err(|_| "eph")?
            .try_into()
            .map_err(|_| "eph")?;
        let kem_ct = b64_decode_exact(
            env["kem_ciphertext"].as_str().ok_or("kemct")?,
            MLKEM768_CIPHERTEXT_BYTES,
            "kem_ciphertext",
        )?;
        let blob = {
            use base64::Engine as _;
            b64()
                .decode(env["ciphertext"].as_str().ok_or("ct")?)
                .map_err(|_| "ct b64")?
        };
        let ss_x = x25519_shared(&resp, &eph)?;
        let ct: Ciphertext = kem_ct.as_slice().try_into().map_err(|_| "ct len")?;
        let ss_k = resp_kem.dk.decapsulate(&ct);
        let key = v3_key(
            LABEL_OUTPUT,
            ss_k.as_slice(),
            &ss_x,
            &eph,
            &resp_pub,
            &resp_kem.pk,
            &kem_ct,
        )?;
        let aad = aad_output(
            &bs58::encode(resp_pub).into_string(),
            &resp_kem.pk,
            eph_b58,
            &kem_ct,
        );
        XChaCha20Poly1305::new_from_slice(&key)
            .unwrap()
            .decrypt(
                XNonce::from_slice(&blob[..24]),
                Payload {
                    msg: &blob[24..],
                    aad: &aad,
                },
            )
            .map_err(|_| "decrypt failed".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Byte-identical copy of SGLNetwork_Orchestrator/test-vectors/e2e-v3.json (generated by
    // the TS implementation). Every assertion here is a cross-language check.
    const FIXTURE: &str = include_str!("../tests/vectors/e2e-v3.json");

    fn fx() -> serde_json::Value {
        serde_json::from_str(FIXTURE).unwrap()
    }
    fn h<const N: usize>(v: &serde_json::Value) -> [u8; N] {
        hex::decode(v.as_str().unwrap())
            .unwrap()
            .try_into()
            .unwrap()
    }

    /// Pins the fixture: the orchestrator test asserts the same hash, so the two copies
    /// cannot drift silently. Change both (and both hashes) or neither.
    #[test]
    fn fixture_is_the_shared_copy() {
        assert_eq!(
            hex::encode(Sha256::digest(FIXTURE.as_bytes())),
            "ea791f354859ceff70d4668263b5eb4a560243dfbb0748e930dc8aa0b95d8b91"
        );
    }

    #[test]
    fn fixture_keys_rederive() {
        let f = fx();
        let node = crate::encryption::EncryptionKeypair::from_ed25519_seed(&h(
            &f["node"]["ed25519_seed_hex"]
        ));
        assert_eq!(node.public_key_bs58(), f["node"]["x25519_public_b58"]);
        let kem = NodeKem::from_seed(&h(&f["node"]["mlkem768_seed_hex"]));
        assert_eq!(kem.public_key_b64(), f["node"]["mlkem768_public_b64"]);
        let resp_kem = NodeKem::from_seed(&h(&f["response"]["mlkem768_seed_hex"]));
        assert_eq!(
            resp_kem.public_key_b64(),
            f["response"]["mlkem768_public_b64"]
        );
    }

    #[test]
    fn keybind_v2_signature_matches_ts() {
        // ed25519 is deterministic, so the Rust signature must equal the TS (tweetnacl) one.
        let f = fx();
        let node = crate::encryption::EncryptionKeypair::from_ed25519_seed(&h(
            &f["node"]["ed25519_seed_hex"]
        ));
        let kem = NodeKem::from_seed(&h(&f["node"]["mlkem768_seed_hex"]));
        let sig = crate::crypto::sign_keybind_v2(
            &h(&f["node"]["ed25519_seed_hex"]),
            f["node"]["node_id"].as_str().unwrap(),
            &node.public_key_bytes(),
            kem.public_key_bytes(),
            f["node"]["key_version"].as_u64().unwrap() as u32,
        )
        .unwrap();
        assert_eq!(sig, f["node"]["keybind_v2_signature_b58"]);
        assert!(crate::crypto::sign_keybind_v2(
            &[0u8; 32],
            "not-a-uuid",
            &[0u8; 32],
            kem.public_key_bytes(),
            1
        )
        .is_none());
        assert!(crate::crypto::sign_keybind_v2(
            &[0u8; 32],
            f["node"]["node_id"].as_str().unwrap(),
            &[0u8; 32],
            &[0u8; 10],
            1
        )
        .is_none());
    }

    #[test]
    fn rust_seal_input_is_byte_identical_to_ts() {
        let f = fx();
        let resp_kem = NodeKem::from_seed(&h(&f["response"]["mlkem768_seed_hex"]));
        let kem = NodeKem::from_seed(&h(&f["node"]["mlkem768_seed_hex"]));
        let enc = test_client::seal_input_with(
            f["node"]["x25519_public_b58"].as_str().unwrap(),
            kem.public_key_bytes(),
            f["response"]["x25519_public_b58"].as_str().unwrap(),
            resp_kem.public_key_bytes(),
            f["input"]["plaintext_utf8"].as_str().unwrap().as_bytes(),
            h(&f["input"]["eph_secret_hex"]),
            h(&f["input"]["kem_msg_hex"]),
            h(&f["input"]["nonce_hex"]),
        );
        assert_eq!(enc, f["input"]["enc"]);
    }

    #[test]
    fn rust_seal_output_is_byte_identical_to_ts_and_opens() {
        let f = fx();
        let resp_kem = NodeKem::from_seed(&h(&f["response"]["mlkem768_seed_hex"]));
        let resp_x: [u8; 32] = bs58::decode(f["response"]["x25519_public_b58"].as_str().unwrap())
            .into_vec()
            .unwrap()
            .try_into()
            .unwrap();
        let (sealed, eph, ct) = seal_output_with(
            &resp_x,
            resp_kem.public_key_bytes(),
            f["output"]["plaintext_utf8"].as_str().unwrap().as_bytes(),
            h(&f["output"]["eph_secret_hex"]),
            h(&f["output"]["kem_msg_hex"]),
            h(&f["output"]["nonce_hex"]),
        )
        .unwrap();
        let env = output_envelope(&sealed, &eph, &ct);
        assert_eq!(env, f["output"]["envelope"]);
        // And the TS-sealed envelope opens with the Rust client half.
        let pt = test_client::open_output(
            h(&f["response"]["x25519_secret_hex"]),
            &resp_kem,
            &f["output"]["envelope"],
        )
        .unwrap();
        assert_eq!(
            pt,
            f["output"]["plaintext_utf8"].as_str().unwrap().as_bytes()
        );
    }

    #[test]
    fn node_opens_ts_sealed_input_through_unseal_input_full() {
        let f = fx();
        install_node_kem(NodeKem::from_seed(&h(&f["node"]["mlkem768_seed_hex"])));
        let seed: [u8; 32] = h(&f["node"]["ed25519_seed_hex"]);
        let payload = serde_json::json!({ "enc": f["input"]["enc"] });
        let u = crate::encryption::unseal_input_full(&payload, &seed).expect("v3 unseal");
        assert_eq!(u.version, crate::encryption::EncVersion::V3);
        let expected: serde_json::Value =
            serde_json::from_str(f["input"]["plaintext_utf8"].as_str().unwrap()).unwrap();
        assert_eq!(u.inner, expected);
        let resp_kem = NodeKem::from_seed(&h(&f["response"]["mlkem768_seed_hex"]));
        assert_eq!(u.response_kem.as_deref(), Some(resp_kem.public_key_bytes()));

        // Full node round trip: reply sealed by the node, opened by the client half.
        let (sealed, eph, ct) = seal_output(
            &u.response_pub.unwrap(),
            u.response_kem.as_deref().unwrap(),
            b"reply",
        )
        .unwrap();
        let env = output_envelope(&sealed, &eph, &ct);
        let pt = test_client::open_output(h(&f["response"]["x25519_secret_hex"]), &resp_kem, &env)
            .unwrap();
        assert_eq!(pt, b"reply");
    }

    fn flip_b64(s: &str, at: usize) -> String {
        use base64::Engine as _;
        let mut b = b64().decode(s).unwrap();
        b[at] ^= 1;
        b64().encode(b)
    }

    #[test]
    fn v3_input_tamper_and_downgrade_fail_closed() {
        let f = fx();
        install_node_kem(NodeKem::from_seed(&h(&f["node"]["mlkem768_seed_hex"])));
        let seed: [u8; 32] = h(&f["node"]["ed25519_seed_hex"]);
        let base = f["input"]["enc"].clone();
        let other_kem = NodeKem::from_seed(&[7u8; 64]);
        let mut cases: Vec<(&str, serde_json::Value)> = vec![];
        let mut c = base.clone();
        c["ciphertext"] = flip_b64(base["ciphertext"].as_str().unwrap(), 30).into();
        cases.push(("ciphertext", c));
        let mut c = base.clone();
        c["kem_ciphertext"] = flip_b64(base["kem_ciphertext"].as_str().unwrap(), 100).into();
        cases.push(("kem ciphertext", c));
        let mut c = base.clone();
        c["client_response_kem_pubkey"] = other_kem.public_key_b64().into();
        cases.push(("reply ML-KEM swap", c));
        let mut c = base.clone();
        c["client_response_pubkey"] = "11111111111111111111111111111111".into();
        cases.push(("reply X25519 swap", c));
        let mut c = base.clone();
        c["encoding"] = serde_json::Value::Null;
        cases.push(("encoding removed", c));
        let mut c = base.clone();
        c["algorithm"] = crate::encryption::ALGO_V2.into();
        cases.push(("v2 label on v3 body", c));
        let mut c = base.clone();
        c.as_object_mut().unwrap().remove("kem_ciphertext");
        cases.push(("kem ciphertext missing", c));
        let mut c = base.clone();
        c["client_response_kem_pubkey"] = "AAAA".into();
        cases.push(("short reply key", c));
        for (name, enc) in cases {
            assert!(
                crate::encryption::unseal_input_full(&serde_json::json!({ "enc": enc }), &seed)
                    .is_err(),
                "{name} must be rejected"
            );
        }
        // Never on a media lane, even with a valid body.
        for lane in [
            "transcription_reservation",
            "speech_reservation",
            "image_reservation",
        ] {
            let mut p = serde_json::json!({ "enc": base.clone() });
            p[lane] = serde_json::json!({});
            assert!(
                crate::encryption::unseal_input_full(&p, &seed).is_err(),
                "{lane}"
            );
        }
    }

    #[test]
    fn v3_output_tamper_fails() {
        let f = fx();
        let resp_kem = NodeKem::from_seed(&h(&f["response"]["mlkem768_seed_hex"]));
        let secret = h(&f["response"]["x25519_secret_hex"]);
        let base = f["output"]["envelope"].clone();
        let mut c = base.clone();
        c["kem_ciphertext"] = flip_b64(base["kem_ciphertext"].as_str().unwrap(), 9).into();
        assert!(test_client::open_output(secret, &resp_kem, &c).is_err());
        let mut c = base.clone();
        c["ciphertext"] = flip_b64(base["ciphertext"].as_str().unwrap(), 40).into();
        assert!(test_client::open_output(secret, &resp_kem, &c).is_err());
        let wrong_kem = NodeKem::from_seed(&[1u8; 64]);
        assert!(
            test_client::open_output(secret, &wrong_kem, &base).is_err(),
            "right X25519 + wrong KEM key must fail"
        );
        assert!(
            test_client::open_output([0x55; 32], &resp_kem, &base).is_err(),
            "right KEM + wrong X25519 key must fail"
        );
    }

    #[test]
    fn invalid_reply_kem_key_is_refused_before_sealing() {
        // 1184 bytes of 0xff are not a valid encapsulation key (coefficients >= q).
        assert!(seal_output(&[9u8; 32], &[0xffu8; MLKEM768_PUBLIC_KEY_BYTES], b"x").is_err());
        assert!(seal_output(&[9u8; 32], &[0u8; 10], b"x").is_err());
    }

    #[test]
    fn key_file_create_then_reload_is_stable_and_0600() {
        let dir = std::env::temp_dir().join(format!("sgl-kem-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join(KEM_KEY_FILE);
        let a = NodeKem::load_or_create(&path).unwrap();
        let b = NodeKem::load_or_create(&path).unwrap();
        assert_eq!(a.public_key_bytes(), b.public_key_bytes());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        std::fs::write(&path, "{\"version\":2}").unwrap();
        assert!(
            NodeKem::load_or_create(&path).is_err(),
            "a corrupt/unknown file is an error, never replaced"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
