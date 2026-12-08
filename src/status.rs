//! Node status reporting (`sgl status` and `sgl status --json`).
//!
//! Extracted from `src/node.rs` so machine-readable status output for desktop apps,
//! supervisors, and monitoring scripts lives in a focused, tested module without
//! growing `node.rs`. Never serializes `auth_token` or private keys.

use std::path::Path;

use serde::Serialize;

use crate::config::{self, NodeConfig};
use crate::crypto::NodeKeypair;
use crate::orchestrator::{NodeStatusResponse, OrchestratorClient};
use crate::tee::{self, TeeCapabilities};

/// Machine-readable snapshot printed by `sgl status --json`.
///
/// Intentionally omits `auth_token` and all keypair secret material.
#[derive(Debug, Serialize)]
pub struct StatusReport {
    pub node_id: String,
    pub wallet_address: String,
    pub tee_type: String,
    pub public_key: String,
    pub config_path: String,
    pub orchestrator_url: String,
    pub version: String,
    pub binary_hash: String,
    pub capabilities: TeeCapabilities,
    pub orchestrator: Option<NodeStatusResponse>,
    pub orchestrator_error: Option<String>,
}

impl StatusReport {
    fn build(
        cfg: &NodeConfig,
        public_key: String,
        config_path: &Path,
        orchestrator_url: &str,
        binary_hash: String,
        capabilities: TeeCapabilities,
        orchestrator_result: Result<NodeStatusResponse, String>,
    ) -> Self {
        let (orchestrator, orchestrator_error) = match orchestrator_result {
            Ok(info) => (Some(info), None),
            Err(err) => (None, Some(err)),
        };
        Self {
            node_id: cfg.node_id.clone(),
            wallet_address: cfg.wallet_address.clone(),
            tee_type: cfg.tee_type.clone(),
            public_key,
            config_path: config_path.display().to_string(),
            orchestrator_url: orchestrator_url.to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
            binary_hash,
            capabilities,
            orchestrator,
            orchestrator_error,
        }
    }
}

pub async fn status(config_dir: &Path, orchestrator_url: &str, json: bool) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let keypair = NodeKeypair::load(&config::keypair_path(config_dir))?;
    let caps = tee::detect();
    let cfg_path = config::config_path(config_dir);

    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    let orchestrator_result = client.get_node_status(&cfg.node_id).await;

    if json {
        let report = StatusReport::build(
            &cfg,
            keypair.public_key_bs58(),
            &cfg_path,
            orchestrator_url,
            tee::detect_binary_hash(),
            caps,
            orchestrator_result,
        );
        let rendered = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed to serialize status JSON: {e}"))?;
        println!("{rendered}");
        return Ok(());
    }

    println!("=== SGL Node Status ===");
    println!("Node ID:    {}", cfg.node_id);
    println!("Wallet:     {}", cfg.wallet_address);
    println!("TEE type:   {}", cfg.tee_type);
    println!("Public key: {}", keypair.public_key_bs58());
    println!("Config:     {}", cfg_path.display());
    println!();

    tee::print_capabilities(&caps);
    println!();

    match orchestrator_result {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn sample_config() -> NodeConfig {
        NodeConfig {
            node_id: "node-uuid-123".to_string(),
            auth_token: "super-secret-auth-token-must-never-leak".to_string(),
            wallet_address: "So11111111111111111111111111111111111111112".to_string(),
            tee_type: "apple_se".to_string(),
            orchestrator_url: "https://grid.x402compute.cc".to_string(),
            keypair_path: "/tmp/sgl/keypair.json".to_string(),
        }
    }

    fn sample_caps() -> TeeCapabilities {
        TeeCapabilities {
            tee_type: "apple_se".to_string(),
            secure_enclave_available: true,
            chip: "Apple M4 Max".to_string(),
            cpu_cores: 16,
            memory_gb: 64.0,
            gpu: "apple_metal".to_string(),
            metal_support: true,
        }
    }

    #[test]
    fn json_report_serializes_fields_and_never_leaks_auth_token() {
        let cfg = sample_config();
        let report = StatusReport::build(
            &cfg,
            "PubKeyBase58Example".to_string(),
            &PathBuf::from("/tmp/sgl/node.json"),
            "https://grid.x402compute.cc",
            "a".repeat(64),
            sample_caps(),
            Ok(NodeStatusResponse {
                status: "online".to_string(),
                attestation_verified: true,
                reputation_score: Some(98.5),
                jobs_completed: Some(42),
                jobs_failed: Some(1),
            }),
        );
        let raw = serde_json::to_string(&report).expect("serialize status report");
        assert!(
            !raw.contains(&cfg.auth_token),
            "status --json must never serialize auth_token"
        );
        let v: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
        assert_eq!(v["node_id"], "node-uuid-123");
        assert_eq!(v["wallet_address"], cfg.wallet_address);
        assert_eq!(v["tee_type"], "apple_se");
        assert_eq!(v["public_key"], "PubKeyBase58Example");
        assert_eq!(v["config_path"], "/tmp/sgl/node.json");
        assert_eq!(v["orchestrator_url"], "https://grid.x402compute.cc");
        assert_eq!(v["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(v["binary_hash"], "a".repeat(64));
        assert_eq!(v["capabilities"]["chip"], "Apple M4 Max");
        assert_eq!(v["capabilities"]["metal_support"], true);
        assert_eq!(v["orchestrator"]["status"], "online");
        assert_eq!(v["orchestrator"]["attestation_verified"], true);
        assert_eq!(v["orchestrator"]["reputation_score"], 98.5);
        assert_eq!(v["orchestrator"]["jobs_completed"], 42);
        assert_eq!(v["orchestrator"]["jobs_failed"], 1);
        assert!(v["orchestrator_error"].is_null());
    }

    #[test]
    fn json_report_surfaces_orchestrator_error_without_dropping_local_info() {
        let cfg = sample_config();
        let report = StatusReport::build(
            &cfg,
            "PubKeyBase58Example".to_string(),
            &PathBuf::from("/tmp/sgl/node.json"),
            "https://grid.x402compute.cc",
            String::new(),
            sample_caps(),
            Err("connection refused".to_string()),
        );
        let v: serde_json::Value =
            serde_json::to_value(&report).expect("serialize unreachable status report");
        assert_eq!(v["node_id"], "node-uuid-123");
        assert!(v["orchestrator"].is_null());
        assert_eq!(v["orchestrator_error"], "connection refused");
    }
}
