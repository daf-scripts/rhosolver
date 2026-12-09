//! The result envelope. Every problem integer is a decimal string;
//! telemetry counters are JSON numbers.

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// The pinned toolchain the envelope reports (rust-toolchain.toml).
pub const TOOLCHAIN: &str = "1.100.1";

/// The `rhosolver` header block.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Meta {
    /// The emitting crate version (`CARGO_PKG_VERSION`, workspace 0.1.0).
    pub version: String,
    /// The pinned toolchain, [`TOOLCHAIN`].
    pub toolchain: String,
    /// The build profile: `release` or `debug`.
    pub mode: String,
}

impl Meta {
    /// The header of this build.
    #[must_use]
    pub fn current() -> Self {
        Self {
            version: String::from(env!("CARGO_PKG_VERSION")),
            toolchain: String::from(TOOLCHAIN),
            mode: if cfg!(debug_assertions) {
                String::from("debug")
            } else {
                String::from("release")
            },
        }
    }
}

/// The full output document: one envelope, one entry per input problem.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Envelope {
    /// The `rhosolver` header.
    pub rhosolver: Meta,
    /// One result per input problem, batch order preserved.
    pub results: Vec<ResultEntry>,
}

impl Envelope {
    /// An envelope over `results` with this build's header.
    #[must_use]
    pub fn new(results: Vec<ResultEntry>) -> Self {
        Self {
            rhosolver: Meta::current(),
            results,
        }
    }
}

/// The echoed input coordinates: `p`, `g`, `k`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Echo {
    /// The field modulus, canonical decimal.
    pub p: String,
    /// The generator.
    pub g: crate::problem::XY,
    /// The public key.
    pub k: crate::problem::XY,
}

/// Run telemetry.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct TelemetryOut {
    /// The mode that ran: `auto` or `plain`.
    pub mode: String,
    /// The effective seed.
    pub seed: u64,
    /// Worker threads.
    pub threads: usize,
    /// Single-walk steps.
    pub steps: u64,
    /// Accepted distinguished points.
    pub dps: u64,
    /// Escape actions as a percentage of steps.
    pub escapes_pct: f64,
    /// Wall clock of the solve, milliseconds.
    pub elapsed_ms: u64,
}

/// The per-problem error body; `check` is present for `Validate`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ErrorBody {
    /// The [`crate::Error`] kind spelling.
    pub kind: String,
    /// The named [`crate::Check`], `Validate` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check: Option<String>,
    /// The human-readable diagnostic.
    pub detail: String,
}

impl ErrorBody {
    /// Projects a [`Error`] onto the wire format.
    #[must_use]
    pub fn of(err: &Error) -> Self {
        Self {
            kind: String::from(err.kind_str()),
            check: err.check().map(|check| String::from(check.as_str())),
            detail: err.detail(),
        }
    }
}

/// One per-problem result. The `ok` / `error` shapes are one struct with
/// omitted `None`s, so serialization reproduces the wire format field for
/// field and deserialization accepts both shapes.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct ResultEntry {
    /// The problem id.
    pub id: String,
    /// Solve outcome.
    pub ok: bool,
    /// The verified scalar, canonical decimal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<String>,
    /// The in-process `kG == K` recheck.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified: Option<bool>,
    /// The established order (supplied and proved, or derived), canonical
    /// decimal.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<String>,
    /// The echoed input coordinates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub echo: Option<Echo>,
    /// Run telemetry.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<TelemetryOut>,
    /// The failure body, `ok == false` only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorBody>,
}

impl ResultEntry {
    /// The `ok: true` shape.
    #[must_use]
    pub fn success(
        id: &str,
        echo: Echo,
        k: u64,
        n: u64,
        verified: bool,
        telemetry: TelemetryOut,
    ) -> Self {
        Self {
            id: String::from(id),
            ok: true,
            k: Some(k.to_string()),
            verified: Some(verified),
            n: Some(n.to_string()),
            echo: Some(echo),
            telemetry: Some(telemetry),
            error: None,
        }
    }

    /// The `ok: false` shape (batch isolation).
    #[must_use]
    pub fn failure(id: &str, err: &Error) -> Self {
        Self {
            id: String::from(id),
            ok: false,
            k: None,
            verified: None,
            n: None,
            echo: None,
            telemetry: None,
            error: Some(ErrorBody::of(err)),
        }
    }
}
