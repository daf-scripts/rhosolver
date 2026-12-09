//! The problem model: everything between the JSON boundary and the engine.
//!
//! This crate owns the input document ([`Problem::from_document_json`]),
//! validation with named checks, subgroup-order derivation, the
//! Pohlig-Hellman/CRT driver, the automorphism constants, and the result
//! envelope types. It is the only serde-facing crate; IO and
//! process exit live in the binary.
//!
//! # Width erasure
//!
//! The field/curve/engine layers are const-generic over the limb count. A
//! parsed problem picks the minimal width `L` with `p < 2^(64 L)` and hides
//! it behind [`Prepared`], which dispatches internally; every public
//! signature is width-free.

pub(crate) mod derive;
pub(crate) mod envelope;
pub(crate) mod error;
pub(crate) mod lambda;
pub(crate) mod num;
pub(crate) mod problem;
pub(crate) mod solver;

pub use envelope::{Echo, Envelope, ErrorBody, Meta, ResultEntry, TOOLCHAIN, TelemetryOut};
pub use error::{Check, Error};

/// The crate-wide result alias.
pub type Result<T> = core::result::Result<T, Error>;
pub use problem::{Mode, Problem, XY};
pub use solver::{Prepared, SolveOpts, SolveOut};

#[cfg(test)]
mod libtests;
#[cfg(test)]
mod ordertests;
