mod chat_wire;
mod config;
mod crypto;
mod e2e_v3;
mod eg2;
#[cfg(feature = "inprocess")]
mod embed;
mod embed_catalog;
mod embedding_input;
mod encryption;
mod image;
mod image_job;
mod inference;
#[cfg(feature = "inprocess")]
mod inprocess;
mod login_lock;
mod multimodal;
mod node;
mod orchestrator;
mod runtime_hardening;
mod se_identity;
mod service;
mod setup;
mod stream_relay;
mod streamseal;
mod stt;
mod tee;
mod telemetry;
mod toolcall;
mod tts;
mod update;
mod upstream;
mod upstream_node;
mod video;
mod video_job;
mod ws;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

fn parse_sha256(value: &str) -> Result<String, String> {
    if value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Ok(value.to_ascii_lowercase())
    } else {
        Err("SHA-256 must be exactly 64 hexadecimal characters".into())
    }
}

#[derive(Parser)]
#[command(
    name = "sgl",
    version,
    about = "SGL Network node agent — earn $SGL by providing confidential AI compute"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Orchestrator URL
    #[arg(long, default_value = "https://grid.x402compute.cc", global = true)]
    orchestrator_url: String,

    /// Config directory
    #[arg(long, global = true)]
    config_dir: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Initialize the node: generate keys and register with the orchestrator
    Init {
        /// Staked Solana wallet address this node operates under
        #[arg(long)]
        wallet: String,

        /// TEE type on this machine. Detected from the hardware when omitted —
        /// do NOT default this to apple_se, which made every Windows node claim
        /// an Apple secure enclave.
        #[arg(long)]
        tee_type: Option<String>,

        /// Available models (comma-separated)
        #[arg(long)]
        models: Option<String>,
    },

    /// Log in via browser and register this node (recommended)
    Login {
        /// TEE type on this machine. Detected from the hardware when omitted —
        /// do NOT default this to apple_se, which made every Windows node claim
        /// an Apple secure enclave.
        #[arg(long)]
        tee_type: Option<String>,

        /// Available models (comma-separated)
        #[arg(long)]
        models: Option<String>,

        /// Headless: single-use provision code (skips the browser device flow;
        /// issued by the one-click deploy pipeline, bound to --wallet)
        #[arg(long)]
        code: Option<String>,

        /// Headless: the operator wallet the provision code is bound to (base58)
        #[arg(long)]
        wallet: Option<String>,
    },

    /// Start the node: begin heartbeating and processing jobs
    Start {
        /// Path to GGUF model file for inference
        #[arg(long)]
        model_path: Option<String>,

        /// Model name to advertise (e.g. "llama-3.2-3b")
        #[arg(long)]
        model_name: Option<String>,

        /// Absolute canonical path to an approved llama-server executable. Requires
        /// --llama-server-sha256 and disables executable discovery.
        #[arg(long, requires = "llama_server_sha256")]
        llama_server_path: Option<String>,

        /// Exact SHA-256 of --llama-server-path (64 hexadecimal characters).
        #[arg(long, requires = "llama_server_path", value_parser = parse_sha256)]
        llama_server_sha256: Option<String>,

        /// App-owned EmbeddingGemma 2 Python interpreter, separate from chat runtimes.
        #[arg(long)]
        embedding_python: Option<String>,

        /// whisper.cpp binary for the transcription worker (pinned release build).
        #[arg(long)]
        stt_whisper: Option<String>,

        /// SHA-256 pin for the exact whisper.cpp binary passed to --stt-whisper.
        #[arg(long)]
        stt_whisper_sha256: Option<String>,

        /// Optional dedicated stdlib Python interpreter for the transcription worker.
        #[arg(long)]
        stt_python: Option<String>,

        /// Release-integrator-approved audio.wav + smoke.json startup fixture directory.
        #[arg(long)]
        stt_smoke_dir: Option<String>,

        /// Python of the pinned mlx-audio venv for the Grid speech worker (kokoro-82m).
        #[arg(long)]
        tts_python: Option<String>,

        /// Folder with the pinned Kokoro-82M-bf16 model files (Grid speech worker).
        #[arg(long)]
        tts_model_dir: Option<String>,

        /// Python of the pinned mflux venv for the Grid image worker (flux2-klein-4b-q4).
        #[arg(long)]
        image_python: Option<String>,

        /// Folder with the pinned flux2-klein-4b-mflux-q4 model files (Grid image worker).
        #[arg(long)]
        image_model_dir: Option<String>,

        #[command(flatten)]
        video: VideoArgs,

        /// System One sidecar base URL (for Laya/Jev-compatible typed decision models).
        /// When set without --model-path, the node advertises --model-name or convaiinnovations/laya.
        #[arg(long)]
        systemone_sidecar_url: Option<String>,

        /// Vision (multimodal) models only: path to the mmproj (vision projector) GGUF.
        /// When set, llama-server accepts image inputs. The app/provisioner downloads +
        /// hash-verifies it alongside the model (same discipline as --model-path).
        #[arg(long)]
        mmproj_path: Option<String>,

        /// Vision only: cap the tokens a single image may cost (llama-server --image-max-tokens).
        #[arg(long)]
        image_max_tokens: Option<u32>,

        /// Port for local llama-server (default: 8081)
        #[arg(long, default_value = "8081")]
        inference_port: u16,

        /// Quick preset: percentage of system resources to dedicate (1-100).
        /// Sets threads, GPU layers, and concurrent jobs proportionally.
        /// Individual flags below override the preset values.
        #[arg(long, default_value = "100", value_parser = clap::value_parser!(u8).range(1..=100))]
        resource_percent: u8,

        /// CPU threads for inference (overrides --resource-percent calculation)
        #[arg(long)]
        threads: Option<u32>,

        /// GPU layers to offload to Metal (0 = CPU only, 99 = all layers)
        #[arg(long)]
        gpu_layers: Option<u32>,

        /// Auto-fit GPU layers to available VRAM (llama.cpp sizes the offload; omits -ngl).
        /// Overrides --gpu-layers. The universal replacement for per-model VRAM tuning.
        #[arg(long)]
        gpu_layers_auto: bool,

        /// Context window size in tokens
        #[arg(long, default_value = "4096", value_parser = clap::value_parser!(u32).range(512..=131072))]
        context_size: u32,

        /// Max concurrent jobs this node will accept (0 = auto, 1 = strictly one job)
        #[arg(long, default_value = "0")]
        max_jobs: u32,

        /// Prompt batch size for processing
        #[arg(long, default_value = "512")]
        batch_size: u32,

        /// Heartbeat interval in seconds (lower = faster job pickup, more network traffic)
        #[arg(long, default_value = "5")]
        heartbeat_interval: u64,

        /// [Deprecated, no-op] Confidential token streaming is always on now;
        /// the node always advertises it and the caller opts in per request via
        /// `stream: true`. Kept so existing scripts still parse.
        #[arg(long, default_value = "false", hide = true)]
        enable_streaming: bool,

        /// Upstream mode (invite-only): serve Grid chat jobs from a provider's OpenAI-compatible
        /// API at this base URL (e.g. https://api.example.com/v1) instead of a local model.
        /// https only (http is allowed for localhost). Needs --key-env and --model.
        #[arg(
            long,
            requires_all = ["key_env", "upstream_models"],
            conflicts_with_all = [
                "model_path", "model_name", "llama_server_path", "llama_server_sha256",
                "embedding_python", "stt_whisper", "stt_whisper_sha256", "stt_python",
                "stt_smoke_dir", "tts_python", "tts_model_dir", "image_python",
                "image_model_dir", "video_model", "systemone_sidecar_url", "mmproj_path",
                "image_max_tokens",
            ]
        )]
        upstream: Option<String>,

        /// Upstream mode: the NAME of the environment variable holding the provider API key.
        /// The key stays on this machine: it is never logged, saved or sent to the Grid.
        #[arg(long, requires = "upstream")]
        key_env: Option<String>,

        /// Upstream mode: a Grid model id to serve, optionally `=<provider model name>`
        /// (e.g. --model gpt-oss-120b=openai/gpt-oss-120b). Repeat for more models (max 8).
        #[arg(long = "model", id = "upstream_models", requires = "upstream")]
        upstream_models: Vec<String>,
    },

    /// Show node status, hardware capabilities, and orchestrator info
    Status,

    /// Show version and this binary's sha256 fingerprint (the value the
    /// orchestrator allowlists). Use to confirm you're running an approved build.
    Version,

    /// Update to the latest official release. Fail-closed: the download must
    /// match the published checksum AND be on the grid's approved-binary
    /// allowlist before it replaces this binary.
    Update,

    /// Install the llama.cpp inference backend (llama-server) for this node.
    /// Downloads a pinned, sha256-verified build into the per-user bin dir.
    /// Required on Windows before serving; on Linux/macOS the deploy usually
    /// installs it, but this works there too. Defaults to the Vulkan build
    /// (runs on any GPU); use --cpu for a CPU-only machine.
    Setup {
        /// Install the CPU-only build instead of the GPU (Vulkan) build.
        #[arg(long)]
        cpu: bool,
    },

    /// Go off-grid (maintenance): stop receiving jobs without being penalized.
    /// Use for planned downtime. Tamper slashing is unaffected.
    #[command(name = "off-grid")]
    OffGrid,

    /// Come back on-grid: resume receiving jobs.
    #[command(name = "on-grid")]
    OnGrid,

    /// Verify attestation: sign the challenge from the orchestrator
    Attest,

    /// Detect hardware capabilities (TEE, GPU, memory)
    Detect,

    /// Install/manage the node as a background OS service (launchd/systemd).
    /// Keeps the node serving across reboots, logout, crashes, and idle sleep.
    Service {
        #[command(subcommand)]
        action: ServiceAction,
    },

    /// View or set your per-token prices (USD per 1M tokens). You earn 80% of
    /// whatever you charge; prices must stay within the network's allowed band.
    Price {
        #[command(subcommand)]
        action: PriceAction,
    },

    /// Grid video (text to video on an NVIDIA GPU). See docs/VIDEO.md.
    Video {
        #[command(subcommand)]
        action: VideoAction,
    },
}

#[derive(Subcommand)]
enum VideoAction {
    /// Check the GPU, driver, engine, encoder and model files, then make the smoke clip.
    /// Exits non-zero when this machine is not ready to serve video.
    Doctor {
        #[command(flatten)]
        video: VideoArgs,
    },
}

/// Grid video flags. Off unless --video-model is given; then every path flag is required.
#[derive(clap::Args, Clone, Default)]
struct VideoArgs {
    /// Serve Grid video with this model: wan2.1-t2v-1.3b or wan2.2-ti2v-5b.
    #[arg(long)]
    video_model: Option<String>,
    /// stable-diffusion.cpp `sd-cli` executable (CUDA build, master-1043-3be2378).
    #[arg(long, requires = "video_model")]
    video_engine: Option<String>,
    /// SHA-256 of --video-engine. Required while this build has no pinned engine hash.
    #[arg(long, requires = "video_engine", value_parser = parse_sha256)]
    video_engine_sha256: Option<String>,
    /// ffmpeg executable used to write the MP4 (run as a separate program).
    #[arg(long, requires = "video_model")]
    video_encoder: Option<String>,
    /// SHA-256 of --video-encoder. Required while this build has no pinned encoder hash.
    #[arg(long, requires = "video_encoder", value_parser = parse_sha256)]
    video_encoder_sha256: Option<String>,
    /// H.264 encoder inside ffmpeg: libx264 (default) or libopenh264.
    #[arg(long, requires = "video_model")]
    video_encoder_codec: Option<String>,
    /// Folder holding the pinned model files for --video-model (see docs/VIDEO.md).
    #[arg(long, requires = "video_model")]
    video_model_dir: Option<String>,
}

impl VideoArgs {
    /// None when video is off. Errors name the missing flag.
    fn config(&self, config_dir: &std::path::Path) -> Result<Option<video::VideoConfig>, String> {
        let Some(model) = &self.video_model else {
            return Ok(None);
        };
        if !video::is_video_model(model) {
            return Err(format!("--video-model {model:?} is not a Grid video model"));
        }
        let need = |v: &Option<String>, flag: &str| {
            v.clone()
                .ok_or_else(|| format!("--video-model needs {flag}"))
        };
        Ok(Some(video::VideoConfig {
            model: model.to_ascii_lowercase(),
            engine: need(&self.video_engine, "--video-engine")?.into(),
            engine_sha256: self.video_engine_sha256.clone(),
            encoder: need(&self.video_encoder, "--video-encoder")?.into(),
            encoder_sha256: self.video_encoder_sha256.clone(),
            model_dir: need(&self.video_model_dir, "--video-model-dir")?.into(),
            codec: video::Codec::parse(self.video_encoder_codec.as_deref().unwrap_or("libx264"))?,
            work_root: config_dir.join("video-work"),
        }))
    }

    /// The same flags again, for the background service's `sgl start` line.
    fn start_args(&self) -> Vec<String> {
        let mut args = Vec::new();
        for (flag, value) in [
            ("--video-model", &self.video_model),
            ("--video-engine", &self.video_engine),
            ("--video-engine-sha256", &self.video_engine_sha256),
            ("--video-encoder", &self.video_encoder),
            ("--video-encoder-sha256", &self.video_encoder_sha256),
            ("--video-encoder-codec", &self.video_encoder_codec),
            ("--video-model-dir", &self.video_model_dir),
        ] {
            if let Some(value) = value {
                args.push(flag.to_string());
                args.push(value.clone());
            }
        }
        args
    }
}

#[derive(Subcommand)]
enum PriceAction {
    /// Show your per-model prices, the platform suggested rate, and the band.
    Show {
        /// Print only the raw media-model price JSON (for the desktop app)
        #[arg(long)]
        json: bool,
    },
    /// Set a custom price for a model (USD per 1M tokens, or a multiplier for media models).
    Set {
        /// Model id you serve (e.g. "llama-3.2-3b")
        #[arg(long)]
        model: String,
        /// Input (prompt) price, USD per 1M tokens
        #[arg(long, requires = "output", conflicts_with = "multiplier")]
        input: Option<f64>,
        /// Output (completion) price, USD per 1M tokens
        #[arg(long, requires = "input", conflicts_with = "multiplier")]
        output: Option<f64>,
        /// Media models: price multiplier on the reference price, 0.5 to 2.0 (1.0 = reference)
        #[arg(long, required_unless_present = "input")]
        multiplier: Option<f64>,
    },
    /// Reset a model back to the platform suggested price.
    Reset {
        #[arg(long)]
        model: String,
    },
}

#[derive(Subcommand)]
enum ServiceAction {
    /// Install and start the node as a managed background service.
    Install {
        /// Path to GGUF model file for inference
        #[arg(long)]
        model_path: Option<String>,

        /// Model name to advertise (e.g. "llama-3.2-3b")
        #[arg(long)]
        model_name: Option<String>,

        /// Absolute canonical path to an approved llama-server executable. Requires
        /// --llama-server-sha256 and disables executable discovery.
        #[arg(long, requires = "llama_server_sha256")]
        llama_server_path: Option<String>,

        /// Exact SHA-256 of --llama-server-path (64 hexadecimal characters).
        #[arg(long, requires = "llama_server_path", value_parser = parse_sha256)]
        llama_server_sha256: Option<String>,

        /// App-owned EmbeddingGemma 2 Python interpreter, separate from chat runtimes.
        #[arg(long)]
        embedding_python: Option<String>,

        /// whisper.cpp binary for the transcription worker (pinned release build).
        #[arg(long)]
        stt_whisper: Option<String>,

        /// SHA-256 pin for the exact whisper.cpp binary passed to --stt-whisper.
        #[arg(long)]
        stt_whisper_sha256: Option<String>,

        /// Optional dedicated stdlib Python interpreter for the transcription worker.
        #[arg(long)]
        stt_python: Option<String>,

        /// Release-integrator-approved audio.wav + smoke.json startup fixture directory.
        #[arg(long)]
        stt_smoke_dir: Option<String>,

        /// Python of the pinned mlx-audio venv for the Grid speech worker (kokoro-82m).
        #[arg(long)]
        tts_python: Option<String>,

        /// Folder with the pinned Kokoro-82M-bf16 model files (Grid speech worker).
        #[arg(long)]
        tts_model_dir: Option<String>,

        /// Python of the pinned mflux venv for the Grid image worker (flux2-klein-4b-q4).
        #[arg(long)]
        image_python: Option<String>,

        /// Folder with the pinned flux2-klein-4b-mflux-q4 model files (Grid image worker).
        #[arg(long)]
        image_model_dir: Option<String>,

        #[command(flatten)]
        video: VideoArgs,

        /// System One sidecar base URL (for Laya/Jev-compatible typed decision models).
        #[arg(long)]
        systemone_sidecar_url: Option<String>,

        /// Vision (multimodal) models only: path to the mmproj (vision projector) GGUF.
        #[arg(long)]
        mmproj_path: Option<String>,

        /// Vision only: cap the tokens a single image may cost (--image-max-tokens).
        #[arg(long)]
        image_max_tokens: Option<u32>,

        /// Percentage of system resources to dedicate (1-100)
        #[arg(long, default_value = "50", value_parser = clap::value_parser!(u8).range(1..=100))]
        resource_percent: u8,

        /// Port for local llama-server
        #[arg(long, default_value = "8081")]
        inference_port: u16,

        /// Max concurrent jobs this node will accept (0 = auto, 1 = strictly one job)
        #[arg(long, default_value = "0")]
        max_jobs: u32,

        /// Context window size in tokens (bigger handles longer conversations but
        /// uses more RAM for the KV cache).
        #[arg(long, default_value = "4096", value_parser = clap::value_parser!(u32).range(512..=131072))]
        context_size: u32,

        /// Heartbeat interval in seconds
        #[arg(long, default_value = "5")]
        heartbeat_interval: u64,

        /// [Deprecated, no-op] Streaming is always on; kept so existing service
        /// definitions still parse.
        #[arg(long, default_value = "false", hide = true)]
        enable_streaming: bool,

        /// macOS only: run the node under a Seatbelt sandbox that walls off
        /// SSH keys, wallets, keychains, and browser data from the inference
        /// process. Opt-in (test on your setup first). On Linux, equivalent
        /// systemd hardening is always applied automatically.
        #[arg(long, default_value = "false")]
        sandbox: bool,
    },

    /// Stop and remove the background service.
    Uninstall,

    /// Show whether the background service is installed and running.
    Status,
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::from_default_env().add_directive("sgl_node=info".parse().unwrap()),
        )
        .init();

    runtime_hardening::deny_debugger_attach();

    let cli = Cli::parse();
    let config_dir = config::resolve_config_dir(cli.config_dir.as_deref());

    match cli.command {
        Commands::Init {
            wallet,
            tee_type,
            models,
        } => {
            let models_vec: Vec<String> = models
                .map(|m| m.split(',').map(|s| s.trim().to_string()).collect())
                .unwrap_or_default();
            // Omitted -> detect. See tee::detect_tee_type.
            let tee_type = tee_type
                .unwrap_or_else(|| tee::detect_tee_type(tee::detect().secure_enclave_available));

            if let Err(e) = node::init(
                &config_dir,
                &cli.orchestrator_url,
                &wallet,
                &tee_type,
                &models_vec,
            )
            .await
            {
                tracing::error!("Init failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Login {
            tee_type,
            models,
            code,
            wallet,
        } => {
            // Omitted -> detect. See tee::detect_tee_type.
            let tee_type = tee_type
                .unwrap_or_else(|| tee::detect_tee_type(tee::detect().secure_enclave_available));
            let models_vec: Vec<String> = models
                .map(|m| m.split(',').map(|s| s.trim().to_string()).collect())
                .unwrap_or_default();

            let result = match (code, wallet) {
                // Headless: provision code from the deploy pipeline, no browser.
                (Some(c), Some(w)) => {
                    node::login_headless(
                        &config_dir,
                        &cli.orchestrator_url,
                        &tee_type,
                        &models_vec,
                        &c,
                        &w,
                    )
                    .await
                }
                (Some(_), None) | (None, Some(_)) => {
                    Err("Headless login needs BOTH --code and --wallet.".to_string())
                }
                (None, None) => {
                    node::login(&config_dir, &cli.orchestrator_url, &tee_type, &models_vec).await
                }
            };
            if let Err(e) = result {
                tracing::error!("Login failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Start {
            model_path,
            model_name,
            llama_server_path,
            llama_server_sha256,
            embedding_python,
            stt_whisper,
            stt_whisper_sha256,
            stt_python,
            stt_smoke_dir,
            tts_python,
            tts_model_dir,
            image_python,
            image_model_dir,
            video,
            systemone_sidecar_url,
            mmproj_path,
            image_max_tokens,
            inference_port,
            resource_percent,
            threads,
            gpu_layers,
            gpu_layers_auto,
            context_size,
            max_jobs,
            batch_size,
            heartbeat_interval,
            enable_streaming,
            upstream,
            key_env,
            upstream_models,
        } => {
            // Upstream mode: check the flags, read the key, probe the provider and make sure
            // this config folder holds an upstream node BEFORE anything else starts.
            let upstream = match upstream {
                None => None,
                Some(url) => match upstream_node::prepare(
                    &config_dir,
                    &cli.orchestrator_url,
                    &url,
                    key_env.as_deref().unwrap_or_default(),
                    &upstream_models,
                )
                .await
                {
                    Ok(engine) => Some(engine),
                    Err(e) => {
                        eprintln!("{e}");
                        std::process::exit(1);
                    }
                },
            };
            // --gpu-layers-auto → sentinel (u32::MAX) so the inference engine lets llama.cpp
            // auto-fit the GPU offload to the card's VRAM (see inference::GPU_LAYERS_AUTO).
            let gpu_layers = if gpu_layers_auto {
                Some(u32::MAX)
            } else {
                gpu_layers
            };
            let rc = node::ResourceConfig::from_args(
                resource_percent,
                threads,
                gpu_layers,
                context_size,
                max_jobs,
                batch_size,
                heartbeat_interval,
                enable_streaming,
            );
            let systemone_sidecar_url = systemone_sidecar_url.or_else(|| {
                std::env::var("SGL_SYSTEMONE_SIDECAR_URL")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            });
            // Upstream mode serves chat only: no System One, even from the environment.
            let systemone_sidecar_url = systemone_sidecar_url.filter(|_| upstream.is_none());
            let video = match video.config(&config_dir) {
                Ok(video) => video,
                Err(e) => {
                    tracing::error!("Node stopped: {e}");
                    std::process::exit(1);
                }
            };
            // A video node serves exactly its video model.
            if let (Some(v), Some(name)) = (&video, &model_name) {
                if !name.eq_ignore_ascii_case(&v.model) || model_path.is_some() {
                    tracing::error!("Node stopped: --video-model cannot be combined with another --model-name or --model-path");
                    std::process::exit(1);
                }
            }
            let model_name = video.as_ref().map(|v| v.model.clone()).or(model_name);
            if let Err(e) = node::start(
                &config_dir,
                &cli.orchestrator_url,
                model_path.as_deref(),
                model_name.as_deref(),
                llama_server_path.as_deref(),
                llama_server_sha256.as_deref(),
                embedding_python.as_deref(),
                stt_whisper.as_deref(),
                stt_whisper_sha256.as_deref(),
                stt_python.as_deref(),
                stt_smoke_dir.as_deref(),
                tts_python.as_deref(),
                tts_model_dir.as_deref(),
                image_python.as_deref(),
                image_model_dir.as_deref(),
                video,
                systemone_sidecar_url.as_deref(),
                mmproj_path.as_deref(),
                image_max_tokens,
                inference_port,
                &rc,
                upstream,
            )
            .await
            {
                tracing::error!("Node stopped: {e}");
                std::process::exit(1);
            }
        }
        Commands::Status => {
            if let Err(e) = node::status(&config_dir, &cli.orchestrator_url).await {
                tracing::error!("Status check failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Version => {
            // Read-only, offline. Prints the build version + the sha256 the
            // orchestrator allowlists, so an operator can confirm they're on an
            // approved build. No network call, no config required.
            println!("sgl {}", env!("CARGO_PKG_VERSION"));
            println!("binary sha256: {}", tee::detect_binary_hash());
            println!("config dir:    {}", config_dir.display());
            println!("orchestrator:  {}", cli.orchestrator_url);
            println!();
            println!("To serve on the grid this sha256 must be on the orchestrator's");
            println!("approved-build allowlist (published with each official release).");
        }
        Commands::Update => {
            if let Err(e) = update::run(&cli.orchestrator_url).await {
                tracing::error!("Update failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Setup { cpu } => {
            if let Err(e) = setup::run(cpu).await {
                tracing::error!("Setup failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::OffGrid => {
            if let Err(e) = node::set_off_grid(&config_dir, &cli.orchestrator_url, true).await {
                tracing::error!("Failed to go off-grid: {e}");
                std::process::exit(1);
            }
        }
        Commands::OnGrid => {
            if let Err(e) = node::set_off_grid(&config_dir, &cli.orchestrator_url, false).await {
                tracing::error!("Failed to go on-grid: {e}");
                std::process::exit(1);
            }
        }
        Commands::Price { action } => {
            let result = match action {
                PriceAction::Show { json } => {
                    node::show_prices(&config_dir, &cli.orchestrator_url, json).await
                }
                PriceAction::Set {
                    model,
                    input,
                    output,
                    multiplier,
                } => match (multiplier, input, output) {
                    (Some(m), _, _) => {
                        node::set_media_price(&config_dir, &cli.orchestrator_url, &model, m).await
                    }
                    (None, Some(i), Some(o)) => {
                        node::set_price(&config_dir, &cli.orchestrator_url, &model, i, o).await
                    }
                    _ => {
                        Err("Pass --input and --output, or --multiplier for a media model.".into())
                    }
                },
                PriceAction::Reset { model } => {
                    node::reset_price(&config_dir, &cli.orchestrator_url, &model).await
                }
            };
            if let Err(e) = result {
                tracing::error!("Price command failed: {e}");
                std::process::exit(1);
            }
        }
        Commands::Video {
            action: VideoAction::Doctor { video },
        } => {
            let cfg = match video.config(&config_dir) {
                Ok(Some(cfg)) => cfg,
                Ok(None) => {
                    eprintln!(
                        "Pass --video-model and the other --video-* flags you would start with."
                    );
                    std::process::exit(2);
                }
                Err(e) => {
                    eprintln!("{e}");
                    std::process::exit(2);
                }
            };
            let (lines, ready) = video::doctor(&cfg).await;
            for line in lines {
                println!("{line}");
            }
            if !ready {
                std::process::exit(1);
            }
        }
        Commands::Attest => {
            if let Err(e) = node::attest(&config_dir, &cli.orchestrator_url).await {
                // The orchestrator rejects the node's signature when the key on this machine is not the
                // key it registered (for example after two overlapping logins). Say what to do.
                let hint = if e.contains("Signature verification failed") {
                    "\n  The key saved on this machine does not match the key registered for this node. Log out in the Singularity Node app (or delete node.json in the sgl-node config folder) and link the node again with `sgl login`. Your stake is not affected."
                } else {
                    ""
                };
                tracing::error!("Attestation failed: {e}{hint}");
                std::process::exit(1);
            }
        }
        Commands::Detect => {
            let caps = tee::detect();
            tee::print_capabilities(&caps);
        }
        Commands::Service { action } => {
            let result = match action {
                ServiceAction::Install {
                    model_path,
                    model_name,
                    llama_server_path,
                    llama_server_sha256,
                    embedding_python,
                    stt_whisper,
                    stt_whisper_sha256,
                    stt_python,
                    stt_smoke_dir,
                    tts_python,
                    tts_model_dir,
                    image_python,
                    image_model_dir,
                    video,
                    systemone_sidecar_url,
                    mmproj_path,
                    image_max_tokens,
                    resource_percent,
                    inference_port,
                    max_jobs,
                    context_size,
                    heartbeat_interval,
                    enable_streaming,
                    sandbox,
                } => {
                    let opts = service::ServiceStartOptions {
                        model_path,
                        model_name,
                        llama_server_path,
                        llama_server_sha256,
                        embedding_python,
                        stt_whisper,
                        stt_whisper_sha256,
                        stt_python,
                        stt_smoke_dir,
                        tts_python,
                        tts_model_dir,
                        image_python,
                        image_model_dir,
                        video_args: match video.config(&config_dir) {
                            Ok(_) => video.start_args(),
                            Err(e) => {
                                tracing::error!("Service command failed: {e}");
                                std::process::exit(1);
                            }
                        },
                        systemone_sidecar_url: systemone_sidecar_url.or_else(|| {
                            std::env::var("SGL_SYSTEMONE_SIDECAR_URL")
                                .ok()
                                .filter(|s| !s.trim().is_empty())
                        }),
                        mmproj_path,
                        image_max_tokens,
                        orchestrator_url: cli.orchestrator_url.clone(),
                        resource_percent,
                        inference_port,
                        max_jobs,
                        context_size,
                        heartbeat_interval,
                        enable_streaming,
                        sandbox,
                    };
                    service::install(&opts)
                }
                ServiceAction::Uninstall => service::uninstall(),
                ServiceAction::Status => service::status(),
            };
            if let Err(e) = result {
                tracing::error!("Service command failed: {e}");
                std::process::exit(1);
            }
        }
    }
}

#[cfg(test)]
mod upstream_flag_tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("sgl").chain(args.iter().copied()))
    }

    #[test]
    fn upstream_flags_parse_with_repeated_models() {
        let cli = parse(&[
            "start",
            "--upstream",
            "https://api.example.com/v1",
            "--key-env",
            "PROVIDER_KEY",
            "--model",
            "gpt-oss-120b=openai/gpt-oss-120b",
            "--model",
            "llama-3.3-70b",
        ])
        .unwrap();
        let Commands::Start {
            upstream,
            key_env,
            upstream_models,
            model_name,
            ..
        } = cli.command
        else {
            panic!("expected start");
        };
        assert_eq!(upstream.as_deref(), Some("https://api.example.com/v1"));
        assert_eq!(key_env.as_deref(), Some("PROVIDER_KEY"));
        assert_eq!(upstream_models, ["gpt-oss-120b=openai/gpt-oss-120b", "llama-3.3-70b"]);
        assert!(model_name.is_none(), "--model is not --model-name");
    }

    #[test]
    fn upstream_needs_key_env_and_a_model() {
        assert!(parse(&["start", "--upstream", "https://a.example/v1", "--model", "m"]).is_err());
        assert!(parse(&["start", "--upstream", "https://a.example/v1", "--key-env", "K"]).is_err());
        assert!(parse(&["start", "--key-env", "K"]).is_err());
        assert!(parse(&["start", "--model", "m"]).is_err());
    }

    #[test]
    fn upstream_refuses_local_model_and_media_flags() {
        let base = ["start", "--upstream", "https://a.example/v1", "--key-env", "K", "--model", "m"];
        for extra in [
            &["--model-path", "x.gguf"][..],
            &["--model-name", "m"],
            &["--systemone-sidecar-url", "http://127.0.0.1:1"],
            &["--tts-python", "p"],
            &["--image-python", "p"],
            &["--embedding-python", "p"],
            &["--stt-python", "p"],
            &["--mmproj-path", "p"],
            &["--video-model", "wan2.1-t2v-1.3b"],
        ] {
            let args: Vec<&str> = base.iter().chain(extra.iter()).copied().collect();
            assert!(parse(&args).is_err(), "{extra:?} must conflict with --upstream");
        }
    }

    #[test]
    fn a_normal_start_is_unchanged() {
        let cli = parse(&["start", "--model-path", "m.gguf", "--model-name", "m"]).unwrap();
        let Commands::Start {
            upstream,
            key_env,
            upstream_models,
            ..
        } = cli.command
        else {
            panic!("expected start");
        };
        assert!(upstream.is_none() && key_env.is_none() && upstream_models.is_empty());
    }
}
