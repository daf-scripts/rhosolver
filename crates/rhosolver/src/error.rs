//! The user-facing error taxonomy.
//!
//! `Display` strings are the diagnostics; the binary maps the variants onto
//! result-envelope error bodies and exit codes. `Io` is boxed to keep the
//! variant-size spread small (`variant_size_differences`).

/// The named validation checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Check {
    /// The field modulus failed the prime screen (trial division + Fermat).
    PNotPrime,
    /// The generator is not on `y^2 = x^3 + a x + b`.
    PointNotOnCurve,
    /// `n * G != O` — the claimed order does not annihilate the generator.
    GeneratorOrderMismatch,
    /// The public key point is not on the curve.
    PublicNotOnCurve,
    /// The supplied/derived factorization does not multiply to `n`.
    FactorizationIncomplete,
    /// A supplied subgroup order does not divide the derived group order.
    OrderInconsistent,
    /// `K` is not annihilated by `n`, so it is not a multiple of `G`.
    PublicNotInSubgroup,
}

impl Check {
    /// The envelope `check` spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PNotPrime => "PNotPrime",
            Self::PointNotOnCurve => "PointNotOnCurve",
            Self::GeneratorOrderMismatch => "GeneratorOrderMismatch",
            Self::PublicNotOnCurve => "PublicNotOnCurve",
            Self::FactorizationIncomplete => "FactorizationIncomplete",
            Self::OrderInconsistent => "OrderInconsistent",
            Self::PublicNotInSubgroup => "PublicNotInSubgroup",
        }
    }
}

impl core::fmt::Display for Check {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Every failure mode of the problem pipeline.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// JSON/schema failure at the input boundary.
    #[error("parse error: {detail}")]
    Parse {
        /// Human-readable description, field name included where known.
        detail: String,
    },
    /// A named validation check failed for one problem.
    #[error("validation failed: {check}: {detail}")]
    Validate {
        /// Which check failed.
        check: Check,
        /// Human-readable description.
        detail: String,
    },
    /// The problem is out of the v1 engine envelope (oversized order, an
    /// omitted `n` that cannot be derived, a composite cofactor without
    /// `factors`, ...).
    #[error("unsupported: {reason}")]
    Unsupported {
        /// Why the problem cannot run.
        reason: String,
    },
    /// IO failure (log or output side); boxed per the taxonomy note.
    #[error("io error: {0}")]
    Io(Box<std::io::Error>),
    /// The solve finished without a verified `k`.
    #[error("no solution: the run ended without a verified k")]
    NoSolution,
}

impl Error {
    /// The envelope `kind` spelling.
    #[must_use]
    pub const fn kind_str(&self) -> &'static str {
        match self {
            Self::Parse { .. } => "Parse",
            Self::Validate { .. } => "Validate",
            Self::Unsupported { .. } => "Unsupported",
            Self::Io(_) => "Io",
            Self::NoSolution => "NoSolution",
        }
    }

    /// The named check, when the error is [`Self::Validate`].
    #[must_use]
    pub const fn check(&self) -> Option<Check> {
        match self {
            Self::Validate { check, .. } => Some(*check),
            _ => None,
        }
    }

    /// The `detail` text: the Display body minus the kind prefix is the
    /// message; envelopes carry the full Display (kind included is noise,
    /// so this strips to the parenthetical payloads).
    #[must_use]
    pub fn detail(&self) -> String {
        match self {
            Self::Parse { detail }
            | Self::Unsupported { reason: detail }
            | Self::Validate { detail, .. } => detail.clone(),
            Self::Io(io) => io.to_string(),
            Self::NoSolution => String::from("the run ended without a verified k"),
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(value: std::io::Error) -> Self {
        Self::Io(Box::new(value))
    }
}
