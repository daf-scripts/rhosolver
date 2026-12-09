//! The Pollard-rho ECDLP engine.
//!
//! The crate owns everything between `ec`'s group law and the problem
//! model: the deterministic walk table, the `W = 64` batched-affine squad
//! kernels, distinguished-point detection and the sharded registry, the
//! collision algebra, and both walk modes —
//!
//! * **plain** — the classic rho architecture upgraded with the
//!   negation map: `r = 16` partition table, every state canonicalized onto
//!   its `{P, −P}` class representative before indexing (points `P` and `−P`
//!   share branch, index, and DP record — the √2 state-space cut), exact
//!   per-step coefficient accumulation (the negation flip negates the pair),
//!   DP filter `low t bits of x`, and the
//!   `k = (a1 − a2)(b2 − b1)^-1 mod n` resolution;
//! * **automorphism** — the canonical-class walk on `{±phi^i(P)}` with the
//!   mandatory mitigation set: the cycle-history ring, period-1..4 escape with the
//!   double-from-min-key action, repeat-escape reseed, Brent checkpoint,
//!   `WALK_CAP` and 8x-expected abandonment.
//!
//! # Domain conventions
//!
//! Curve coordinates are Montgomery residues exactly as in `ec` (see the
//! `ec` crate docs); scalar coefficients live mod `n` in single `u64`s —
//! `n < 2^64` throughout. The engine's
//! curves are the structural `a = 1` class `y² = x³ + x`; `b` never enters
//! the walk (the chord step is coefficient-free) and is the caller's
//! validation concern.
//!
//! # Determinism
//!
//! Every stream derives from the seed plus structural labels
//! ([`rng::label_hash`]); wall-clock never enters the walk logic. Squads run
//! independently — no cross-squad rendezvous (a `Barrier`
//! here wedged intermittently under load) — and each exits on its first
//! loop-top observation of the mutex-published, monotonic result slot. The
//! recovered `k` is a pure function of `(seed, jobs, problem)`; WHICH
//! squad's collision resolves first follows scheduler skew, so step/DP
//! totals are reproducible in distribution but not bit-identical.
//!
//! # Threading
//!
//! [`engine::Engine::solve`] scopes one squad per worker; shared state is
//! two atomics, the shard registry, and the result slot. A worker holds at
//! most one shard mutex and never across arithmetic.

pub mod audit;
pub mod dp;
pub mod engine;
pub mod rng;
pub mod scalar;
pub mod squad;
pub mod table;
pub mod walk;

pub use dp::{DpRecord, DpRegistry, InsertOutcome};
pub use engine::{
    BRUTE_FORCE_MAX, Config, Engine, EngineError, Mode, Outcome, Telemetry, brute_force,
};
pub use rng::{SplitMix64, label_hash, mix64};
pub use squad::{SQUAD_W, Shared};
pub use table::WalkTable;

#[cfg(test)]
mod tests;
