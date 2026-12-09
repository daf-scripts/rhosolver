//! The clap definition of the solver's flag set — the closed set. No flag
//! outside this list exists; walk geometry is fixed by design, not
//! configurable.

use clap::Parser;

/// `rhosolver [OPTIONS] <INPUT_JSON_FILE>` — one input JSON file, one
/// problem.
#[derive(Parser, Debug)]
#[command(
    name = "rhosolver",
    version = env!("CARGO_PKG_VERSION"),
    about = "Pollard-rho ECDLP solver: recovers the scalar k with K = k*G for one elliptic-curve discrete-log problem.",
    long_about = "Recovers the scalar k with K = k*G for exactly one elliptic-curve \
discrete-log problem, from scratch: Montgomery field layer, twin engine \
(plain / automorphism Pollard rho), subgroup-order derivation, \
Pohlig-Hellman for composite orders, and the versioned result envelope."
)]
pub(crate) struct SolveArgs {
    /// The input JSON file of one key: `extraction.id` and
    /// `extraction.fields.{p,a,b,gx,gy,kx,ky}`, each as `dec` or `hex`.
    #[arg(value_name = "INPUT_JSON_FILE")]
    pub(crate) input_json: String,
    /// Worker threads (default: available parallelism capped at 4 — more
    /// squads add walk-population redundancy, not speed).
    #[arg(short = 't', long)]
    pub(crate) threads: Option<usize>,
    /// Write the envelope here instead of stdout.
    #[arg(long)]
    pub(crate) out: Option<String>,
    /// Silence the progress lines (errors still print).
    #[arg(long)]
    pub(crate) quiet: bool,
    /// The deterministic walk seed.
    #[arg(long, default_value_t = 1337, help_heading = "Advanced options")]
    pub(crate) seed: u64,
    /// Force plain walks (the manual escape from auto mode).
    #[arg(long, help_heading = "Advanced options")]
    pub(crate) plain: bool,
    /// Override the derived DP density exponent.
    #[arg(long, help_heading = "Advanced options")]
    pub(crate) dp_bits: Option<u32>,
}

impl Default for SolveArgs {
    /// The clap defaults: seed 1337, plain walks off.
    fn default() -> Self {
        Self {
            input_json: String::from("input.json"),
            threads: None,
            out: None,
            quiet: false,
            seed: 1337,
            plain: false,
            dp_bits: None,
        }
    }
}
