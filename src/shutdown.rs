//! Graceful shutdown and off-grid lifecycle for `sgl start`.
//!
//! Installs `SIGTERM` (Unix) and `SIGINT` / Ctrl-C (all platforms) handlers once
//! when `Shutdown::new()` is created so signals arriving during an in-flight
//! heartbeat are never lost. On the first signal, marks the node draining so no
//! new jobs are accepted, aborts WebSocket push dispatch, notifies the
//! orchestrator `off_grid: true` with a short bounded timeout (avoiding
//! unnecessary downtime penalties on planned stops), and waits up to a bounded
//! drain deadline for in-flight jobs to finish before returning cleanly so
//! engine handles drop. A second signal forces immediate exit.

use std::future::Future;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::mpsc;

use crate::config;
use crate::orchestrator::OrchestratorClient;

/// Default maximum time to wait for in-flight jobs to finish during graceful shutdown.
const DEFAULT_DRAIN_SECS: u64 = 30;
/// Hard upper cap for `SGL_SHUTDOWN_DRAIN_SECS` so a misconfigured env var cannot hang stops.
const MAX_DRAIN_SECS: u64 = 120;
/// Timeout for the best-effort `off_grid: true` request during shutdown.
const OFF_GRID_TIMEOUT: Duration = Duration::from_secs(3);
/// Poll interval while waiting for `active_jobs` to reach zero.
const DRAIN_POLL_INTERVAL: Duration = Duration::from_millis(100);

/// Result of running the graceful-shutdown drain sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainOutcome {
    pub off_grid_sent: bool,
    pub drained: bool,
    pub remaining_jobs: u32,
}

/// Shared shutdown/draining coordinator for `node::start`.
pub struct Shutdown {
    draining: Arc<AtomicBool>,
    rx: mpsc::UnboundedReceiver<&'static str>,
    listener: tokio::task::JoinHandle<()>,
}

impl Drop for Shutdown {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

impl Shutdown {
    /// Install OS termination signal handlers once and return the coordinator.
    pub fn new() -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let listener = spawn_signal_listener(tx);
        Self {
            draining: Arc::new(AtomicBool::new(false)),
            rx,
            listener,
        }
    }

    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.draining)
    }

    pub fn begin_draining(&self) {
        self.draining.store(true, Ordering::SeqCst);
    }

    #[cfg(test)]
    pub fn is_draining(&self) -> bool {
        self.draining.load(Ordering::Relaxed)
    }

    /// Wait for the next termination signal (`SIGTERM` or `SIGINT`).
    pub async fn recv(&mut self) -> &'static str {
        match self.rx.recv().await {
            Some(sig) => sig,
            None => std::future::pending().await,
        }
    }

    /// Execute the graceful-shutdown sequence after receiving `signal`:
    /// 1. Mark draining (blocks new WS and REST jobs without marking them seen).
    /// 2. Stop the WebSocket push-dispatch task.
    /// 3. Best-effort `set_off_grid(true)` with a bounded timeout.
    /// 4. Wait up to `drain_timeout()` for `active_jobs` to reach 0 (or exit early on a second signal).
    pub async fn finish(
        &mut self,
        signal: &'static str,
        client: &OrchestratorClient,
        node_id: &str,
        active_jobs: &AtomicU32,
        ws_handle: Option<tokio::task::JoinHandle<()>>,
    ) -> DrainOutcome {
        self.begin_draining();
        if let Some(handle) = ws_handle {
            handle.abort();
        }
        let drain_budget = drain_timeout();
        tracing::info!(
            "Received {signal} — going off-grid and draining in-flight jobs (up to {}s)",
            drain_budget.as_secs()
        );
        let rx = &mut self.rx;
        let force_exit = async move {
            match rx.recv().await {
                Some(sig) => sig,
                None => std::future::pending().await,
            }
        };
        let outcome = run_drain(
            || client.set_off_grid(node_id, true),
            active_jobs,
            OFF_GRID_TIMEOUT,
            drain_budget,
            force_exit,
        )
        .await;
        if outcome.off_grid_sent {
            tracing::info!("Node marked off-grid on orchestrator");
        } else {
            tracing::warn!("Could not mark node off-grid before shutdown (continuing exit)");
        }
        if outcome.drained {
            tracing::info!("All in-flight jobs drained — exiting cleanly");
        } else {
            tracing::warn!(
                "Exiting with {} in-flight job(s) still running",
                outcome.remaining_jobs
            );
        }
        outcome
    }
}

/// Resolve drain timeout from `SGL_SHUTDOWN_DRAIN_SECS` (clamped to `0..=120`, default `30`).
pub fn drain_timeout() -> Duration {
    parse_drain_secs(std::env::var("SGL_SHUTDOWN_DRAIN_SECS").ok().as_deref())
}

fn parse_drain_secs(raw: Option<&str>) -> Duration {
    let secs = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|s| s.min(MAX_DRAIN_SECS))
        .unwrap_or(DEFAULT_DRAIN_SECS);
    Duration::from_secs(secs)
}

fn spawn_signal_listener(tx: mpsc::UnboundedSender<&'static str>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{signal, SignalKind};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            let mut sigint = signal(SignalKind::interrupt()).ok();
            loop {
                let sig = match (&mut sigterm, &mut sigint) {
                    (Some(term), Some(int)) => tokio::select! {
                        Some(()) = term.recv() => "SIGTERM",
                        Some(()) = int.recv() => "SIGINT",
                        else => break,
                    },
                    (Some(term), None) => match term.recv().await {
                        Some(()) => "SIGTERM",
                        None => break,
                    },
                    (None, Some(int)) => match int.recv().await {
                        Some(()) => "SIGINT",
                        None => break,
                    },
                    (None, None) => {
                        if tokio::signal::ctrl_c().await.is_ok() {
                            "SIGINT"
                        } else {
                            break;
                        }
                    }
                };
                if tx.send(sig).is_err() {
                    break;
                }
            }
        }
        #[cfg(not(unix))]
        {
            while tokio::signal::ctrl_c().await.is_ok() {
                if tx.send("SIGINT").is_err() {
                    break;
                }
            }
        }
    })
}

/// Core testable drain state machine: bounded off-grid notify + bounded active-job drain,
/// interrupted immediately if `force_exit` resolves (e.g. second signal).
async fn run_drain<F, Fut, S>(
    notify_off_grid: F,
    active_jobs: &AtomicU32,
    off_grid_timeout: Duration,
    drain_timeout: Duration,
    force_exit: S,
) -> DrainOutcome
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Result<(), String>>,
    S: Future<Output = &'static str>,
{
    tokio::pin!(force_exit);

    let off_grid_sent = tokio::select! {
        res = tokio::time::timeout(off_grid_timeout, notify_off_grid()) => matches!(res, Ok(Ok(()))),
        sig = &mut force_exit => {
            tracing::warn!("Received second {sig} during off-grid notify — forcing immediate exit");
            let remaining = active_jobs.load(Ordering::Relaxed);
            return DrainOutcome {
                off_grid_sent: false,
                drained: remaining == 0,
                remaining_jobs: remaining,
            };
        }
    };

    let deadline = Instant::now() + drain_timeout;
    loop {
        let remaining = active_jobs.load(Ordering::Relaxed);
        if remaining == 0 {
            return DrainOutcome {
                off_grid_sent,
                drained: true,
                remaining_jobs: 0,
            };
        }
        let Some(left) = deadline.checked_duration_since(Instant::now()) else {
            return DrainOutcome {
                off_grid_sent,
                drained: false,
                remaining_jobs: remaining,
            };
        };
        if left.is_zero() {
            return DrainOutcome {
                off_grid_sent,
                drained: false,
                remaining_jobs: remaining,
            };
        }
        tokio::select! {
            _ = tokio::time::sleep(left.min(DRAIN_POLL_INTERVAL)) => {}
            sig = &mut force_exit => {
                tracing::warn!("Received second {sig} while draining — forcing immediate exit");
                let rem = active_jobs.load(Ordering::Relaxed);
                return DrainOutcome {
                    off_grid_sent,
                    drained: rem == 0,
                    remaining_jobs: rem,
                };
            }
        }
    }
}

/// Toggle off-grid (maintenance) mode. Off-grid removes the node from job
/// dispatch for planned downtime — no jobs are routed to it and it isn't
/// penalized for being offline. Tamper slashing is unaffected.
pub async fn set_off_grid(
    config_dir: &Path,
    orchestrator_url: &str,
    off_grid: bool,
) -> Result<(), String> {
    let cfg = config::load_config(config_dir)?;
    let client = OrchestratorClient::new(orchestrator_url, Some(cfg.auth_token.clone()));
    client.set_off_grid(&cfg.node_id, off_grid).await?;
    if off_grid {
        println!("🔌 Node is now OFF-GRID (maintenance).");
        println!("   It won't receive new jobs and won't be penalized for being offline.");
        println!("   Run `sgl on-grid` when you're ready to serve again.");
    } else {
        println!("✅ Node is back ON-GRID — eligible to receive jobs again.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parse_drain_secs_respects_defaults_and_bounds() {
        assert_eq!(parse_drain_secs(None), Duration::from_secs(30));
        assert_eq!(parse_drain_secs(Some("")), Duration::from_secs(30));
        assert_eq!(parse_drain_secs(Some("bogus")), Duration::from_secs(30));
        assert_eq!(parse_drain_secs(Some("0")), Duration::from_secs(0));
        assert_eq!(parse_drain_secs(Some("15")), Duration::from_secs(15));
        assert_eq!(parse_drain_secs(Some("9999")), Duration::from_secs(120));
    }

    #[tokio::test]
    async fn shutdown_flag_transitions_to_draining() {
        let s = Shutdown::new();
        assert!(!s.is_draining());
        s.begin_draining();
        assert!(s.is_draining());
        assert!(s.flag().load(Ordering::Relaxed));
    }

    #[tokio::test]
    async fn drain_returns_immediately_when_idle_and_notifies_off_grid() {
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = Arc::clone(&calls);
        let active = AtomicU32::new(0);
        let outcome = run_drain(
            move || async move {
                calls_ref.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
            &active,
            Duration::from_millis(200),
            Duration::from_secs(5),
            std::future::pending(),
        )
        .await;
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            outcome,
            DrainOutcome {
                off_grid_sent: true,
                drained: true,
                remaining_jobs: 0,
            }
        );
    }

    #[tokio::test]
    async fn drain_waits_for_inflight_job_to_complete() {
        let active = Arc::new(AtomicU32::new(1));
        let active_bg = Arc::clone(&active);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            active_bg.fetch_sub(1, Ordering::SeqCst);
        });
        let outcome = run_drain(
            || async { Ok(()) },
            &active,
            Duration::from_millis(200),
            Duration::from_secs(2),
            std::future::pending(),
        )
        .await;
        assert_eq!(
            outcome,
            DrainOutcome {
                off_grid_sent: true,
                drained: true,
                remaining_jobs: 0,
            }
        );
    }

    #[tokio::test]
    async fn drain_respects_timeout_when_job_remains_busy() {
        let active = AtomicU32::new(2);
        let started = Instant::now();
        let outcome = run_drain(
            || async { Ok(()) },
            &active,
            Duration::from_millis(200),
            Duration::from_millis(60),
            std::future::pending(),
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(
            outcome,
            DrainOutcome {
                off_grid_sent: true,
                drained: false,
                remaining_jobs: 2,
            }
        );
    }

    #[tokio::test]
    async fn drain_bounds_stalled_off_grid_request() {
        let active = AtomicU32::new(0);
        let started = Instant::now();
        let outcome = run_drain(
            || async {
                tokio::time::sleep(Duration::from_secs(10)).await;
                Ok(())
            },
            &active,
            Duration::from_millis(50),
            Duration::from_millis(200),
            std::future::pending(),
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(
            outcome,
            DrainOutcome {
                off_grid_sent: false,
                drained: true,
                remaining_jobs: 0,
            }
        );
    }

    #[tokio::test]
    async fn second_signal_aborts_drain_immediately() {
        let active = AtomicU32::new(1);
        let started = Instant::now();
        let outcome = run_drain(
            || async { Ok(()) },
            &active,
            Duration::from_millis(200),
            Duration::from_secs(10),
            async {
                tokio::time::sleep(Duration::from_millis(30)).await;
                "SIGINT"
            },
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(
            outcome,
            DrainOutcome {
                off_grid_sent: true,
                drained: false,
                remaining_jobs: 1,
            }
        );
    }
}
