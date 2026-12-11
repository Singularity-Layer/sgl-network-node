//! Node-side glue for `sgl start --upstream` (registration and mode checks). The engine itself
//! is upstream.rs; this file is binary-only because it uses the node config and login flow.

use crate::config::{self, NodeConfig};
use crate::upstream::{UpstreamConfig, UpstreamEngine};
use std::path::Path;

pub const NODE_KIND: &str = "upstream";
/// An upstream node never claims a TEE: the provider can read prompts.
pub const TEE_TYPE: &str = "none";
/// Default concurrent jobs: the provider's API does the work, so this is a politeness cap,
/// not a RAM limit. `--max-jobs N` overrides it.
const DEFAULT_SLOTS: u32 = 4;
const MAX_SLOTS: u32 = 64;

pub fn slots(max_jobs: u32) -> u32 {
    match max_jobs {
        0 => DEFAULT_SLOTS,
        n => n.min(MAX_SLOTS),
    }
}

/// A config folder holds one node. Refuse to run a normal node's identity in upstream mode
/// (it may have registered a TEE) and an upstream node's identity as a normal node.
pub fn check_kind(cfg: &NodeConfig, upstream: bool) -> Result<(), String> {
    let is_upstream = cfg.node_kind.as_deref() == Some(NODE_KIND);
    match (upstream, is_upstream) {
        (true, true) if cfg.tee_type == TEE_TYPE => Ok(()),
        (true, _) => Err(
            "This config folder belongs to a normal node. Run upstream mode with its own folder: add --config-dir <new folder>.".to_string(),
        ),
        (false, true) => Err(
            "This node was linked for upstream mode. Start it with --upstream, --key-env and --model.".to_string(),
        ),
        (false, false) => Ok(()),
    }
}

/// Everything `sgl start --upstream` does before the normal start: check the flags, read the
/// key from the environment, probe the provider, and make sure this folder holds an upstream
/// node. Probing first means a wrong key or URL never uses up a registration.
pub async fn prepare(
    config_dir: &Path,
    orchestrator_url: &str,
    url: &str,
    key_env: &str,
    models: &[String],
) -> Result<UpstreamEngine, String> {
    let cfg = UpstreamConfig::from_flags(url, key_env, models)?;
    let engine = UpstreamEngine::start(cfg).await?;
    ensure_registered(config_dir, orchestrator_url, &engine.grid_models()).await?;
    Ok(engine)
}

/// Make sure `config_dir` holds an upstream node, linking one (browser approval, then
/// register with `node_kind: "upstream"`, tee "none") if the folder is empty.
pub async fn ensure_registered(
    config_dir: &Path,
    orchestrator_url: &str,
    models: &[String],
) -> Result<(), String> {
    if config::config_path(config_dir).exists() {
        return check_kind(&config::load_config(config_dir)?, true);
    }
    println!("This machine is not linked yet. Linking it as an upstream node.");
    crate::node::login_as(
        config_dir,
        orchestrator_url,
        TEE_TYPE,
        models,
        Some(NODE_KIND),
    )
    .await?;
    if let Err(e) = crate::node::attest(config_dir, orchestrator_url).await {
        tracing::warn!("Attestation failed ({e}); run `sgl attest` before the node can take jobs");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(kind: Option<&str>, tee: &str) -> NodeConfig {
        NodeConfig {
            node_id: "n".into(),
            auth_token: "t".into(),
            wallet_address: "w".into(),
            tee_type: tee.into(),
            orchestrator_url: "https://grid.example".into(),
            keypair_path: "k".into(),
            node_kind: kind.map(str::to_string),
        }
    }

    #[test]
    fn a_config_folder_runs_only_its_own_kind() {
        assert!(check_kind(&cfg(Some("upstream"), "none"), true).is_ok());
        assert!(check_kind(&cfg(None, "apple_se"), false).is_ok());
        // A normal node's identity (maybe a TEE) is never reused for upstream mode.
        assert!(check_kind(&cfg(None, "apple_se"), true).is_err());
        assert!(check_kind(&cfg(None, "none"), true).is_err());
        // An upstream identity that somehow claims a TEE is refused too.
        assert!(check_kind(&cfg(Some("upstream"), "apple_se"), true).is_err());
        assert!(check_kind(&cfg(Some("upstream"), "none"), false).is_err());
    }

    #[test]
    fn a_normal_node_json_is_unchanged_and_kind_round_trips() {
        let normal = serde_json::to_value(cfg(None, "apple_se")).unwrap();
        assert!(normal.get("node_kind").is_none());
        // An old node.json (no node_kind) still loads.
        let old: NodeConfig = serde_json::from_value(normal).unwrap();
        assert!(old.node_kind.is_none());
        let up = serde_json::to_string(&cfg(Some("upstream"), "none")).unwrap();
        let back: NodeConfig = serde_json::from_str(&up).unwrap();
        assert_eq!(back.node_kind.as_deref(), Some("upstream"));
    }

    #[test]
    fn slots_default_to_four_and_are_capped() {
        assert_eq!(slots(0), 4);
        assert_eq!(slots(1), 1);
        assert_eq!(slots(1000), 64);
    }
}
