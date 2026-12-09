//! The per-problem driver: table build, squad fan-out, verification, and the
//! small-order brute force.
//!
//! One [`Engine::solve`] call owns one problem end to end: it derives every
//! parameter from `(problem, mode, config)` — table, DP mask, abandonment
//! nets — scopes one independent squad per worker (no cross-squad
//! rendezvous; each squad exits on the mutex-published result), and returns
//! the first in-process-verified collision. Failure isolation is the
//! caller's concern above this layer: a panic
//! in a poison-free mutex world unwinds the scope and surfaces as
//! `JoinError`, which this module deliberately does not swallow.

use fe::MontParams;

use crate::dp::DpRegistry;
use crate::squad::{Ctx, Shared};
use crate::table::WalkTable;

/// Walk-mode selector; the automorphism variant carries the mode's two
/// extra constants — the engine stays
/// problem-agnostic, the caller derives `λ` and `√−1`).
#[derive(Copy, Clone, Debug)]
pub enum Mode<const LIMBS: usize> {
    /// The plain walk.
    Plain,
    /// The automorphism walk on `{±phi^j(P)}`, with `λ` (`φ = [λ]`, the
    /// order-4 automorphism, `λ² ≡ −1 mod n`) and `√−1` in the Montgomery
    /// domain.
    Auto {
        /// The automorphism multiplier on the subgroup. Caller contract
        /// (problem-layer supplied): `λ` is the root with `φ = [λ]` —
        /// verified against `φ(G) = λG`; the `−λ` root must be substituted
        /// by `n − λ` before it reaches the engine.
        lambda: u64,
        /// A square root of `−1` mod `p`, Montgomery image.
        i_sqrt: fe::Fe<LIMBS>,
    },
}

/// Run configuration (everything but the problem itself).
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// The master seed; every stream derives from it.
    pub seed: u64,
    /// Squad count; one thread each, [`SQUAD_W`](crate::squad::SQUAD_W)
    /// walks per squad.
    pub jobs: core::num::NonZeroUsize,
    /// The `--dp-bits` override of the density heuristic.
    pub dp_bits: Option<u32>,
}

/// Everything that can stop a solve before a `k` exists.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EngineError {
    /// The subgroup order was zero.
    ZeroOrder,
    /// The scope ended without a verified `k` — possible only if a worker
    /// panicked (see the module docs); the original panic is surfaced by
    /// the scope itself.
    NoResult,
}

impl core::fmt::Display for EngineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroOrder => f.write_str("subgroup order is zero"),
            Self::NoResult => f.write_str("no verified result at scope end"),
        }
    }
}

impl std::error::Error for EngineError {}

/// Run telemetry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Telemetry {
    /// Total single-walk steps.
    pub steps: u64,
    /// Batches ([`SQUAD_W`](crate::squad::SQUAD_W) steps per squad each).
    pub batches: u64,
    /// Accepted distinguished points.
    pub dps: u64,
    /// Escape actions (automorphism mitigation).
    pub escapes: u64,
    /// Walk restarts.
    pub restarts: u64,
    /// Worker threads that ran.
    pub threads: usize,
}

/// A solved instance: the discrete log and how much it cost.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// `k` with `k·G == K`, verified in-process, `0 < k < n`? — `k` as
    /// resolved mod `n` (the canonical representative in `[0, n)`).
    pub k: u64,
    /// The run's counters.
    pub telemetry: Telemetry,
}

/// The engine facade.
#[derive(Copy, Clone, Debug, Default)]
pub struct Engine;
impl Engine {
    /// Solves `K = k·G` on the curve given by `p` with `0 < k < n`.
    ///
    /// The sixth argument is the sink: called with every accepted
    /// distinguished point, from the accepting thread, in registry order
    /// per squad. The interleaving across squads follows the scheduler; the
    /// accepted *set* does not (crate docs, determinism).
    ///
    /// The argument list stays flat on purpose: six numbers and the sink; a
    /// bundling struct would only hide the shape.
    ///
    /// # Errors
    ///
    /// [`EngineError::ZeroOrder`] for `n = 0`; [`EngineError::NoResult`]
    /// when a small-order scan finds no `k` (`K` is not a multiple of `G`)
    /// or a worker panicked (the panic itself propagates out of the scope
    /// first).
    pub fn solve<const LIMBS: usize>(
        p: &MontParams<LIMBS>,
        g: &ec::Affine<LIMBS>,
        k: &ec::Affine<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        n: u64,
        mode: Mode<LIMBS>,
        config: Config,
        sink: &(dyn Fn(&crate::dp::DpRecord<LIMBS>) + Sync + '_),
    ) -> Result<Outcome, EngineError> {
        Self::resume(p, g, k, curve_a, n, mode, config, &[], sink)
    }

    /// [`Self::solve`] continuing from `prior`: distinguished points an
    /// earlier run of the same problem, mode, seed and DP density logged.
    ///
    /// The records are loaded into the registry before any walk starts and
    /// are not echoed to the sink. Each must satisfy the registry invariant
    /// (plain-domain point equal to `a·G + b·K`) — the caller validates
    /// them; a bad record cannot produce a wrong answer (every candidate
    /// `k` is verified) but can waste the collision it takes part in. Two
    /// prior records that already collide resolve at once. Otherwise the
    /// walks start from streams re-rooted by the number of loaded records,
    /// so the run explores new ground against the old trails.
    ///
    /// # Errors
    ///
    /// As [`Self::solve`].
    pub fn resume<const LIMBS: usize>(
        p: &MontParams<LIMBS>,
        g: &ec::Affine<LIMBS>,
        k: &ec::Affine<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        n: u64,
        mode: Mode<LIMBS>,
        config: Config,
        prior: &[crate::dp::DpRecord<LIMBS>],
        sink: &(dyn Fn(&crate::dp::DpRecord<LIMBS>) + Sync + '_),
    ) -> Result<Outcome, EngineError> {
        if n == 0 {
            return Err(EngineError::ZeroOrder);
        }
        if n <= BRUTE_FORCE_MAX {
            // Subgroups this small cannot carry the walk: distinguished
            // points may not exist and the table redraw may never accept.
            let found = brute_force(n, g, k, curve_a, p).ok_or(EngineError::NoResult)?;
            return Ok(Outcome {
                k: found,
                telemetry: Telemetry::default(),
            });
        }
        match mode {
            Mode::Plain => drive::<LIMBS, false>(p, g, k, curve_a, n, None, config, prior, sink),
            Mode::Auto { lambda, i_sqrt } => drive::<LIMBS, true>(
                p,
                g,
                k,
                curve_a,
                n,
                Some((lambda, i_sqrt)),
                config,
                prior,
                sink,
            ),
        }
    }
}

/// The largest order solved by the linear scan instead of the walk.
pub const BRUTE_FORCE_MAX: u64 = 1024;

/// The monomized driver: one body, `AUTO` pinning the hot-path branches.
fn drive<const LIMBS: usize, const AUTO: bool>(
    p: &MontParams<LIMBS>,
    g: &ec::Affine<LIMBS>,
    k: &ec::Affine<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    n: u64,
    auto: Option<(u64, fe::Fe<LIMBS>)>,
    config: Config,
    prior: &[crate::dp::DpRecord<LIMBS>],
    sink: &(dyn Fn(&crate::dp::DpRecord<LIMBS>) + Sync + '_),
) -> Result<Outcome, EngineError> {
    let jobs = config.jobs.get();
    let table = WalkTable::build(p, g, k, curve_a, n, auto, config.seed);
    let (mu, i_sqrt) = match auto {
        Some((lambda, i_sq)) => (crate::table::mu_table(lambda, n), i_sq),
        None => ([1_u64, 0, 0, 0], fe::Fe::from_limbs([0_u64; LIMBS])),
    };
    let bits = crate::scalar::dp_bits(n, config.dp_bits);
    let mask = crate::scalar::dp_mask(bits);
    // The abandonment nets: cap = 20·2^t + 64; the expected
    // per-walk age to a collision is 1.25·√n / (jobs·W) walks.
    let cap = walk_cap(bits);
    let isq = crate::scalar::isqrt(n);
    let expected_total = isq.saturating_mul(5) / 4 + 1;
    let per_walk = expected_total / saturating_jobs_steps(jobs) + 1;
    let expect8 = per_walk.saturating_mul(8);

    let shared = Shared::new();
    let registry = DpRegistry::new();
    // Reload the prior run's distinguished points. A collision among them
    // is as good as one found by walking.
    let mut epoch = 0_u64;
    for rec in prior {
        match registry.insert(rec) {
            crate::dp::InsertOutcome::Accepted => epoch += 1,
            crate::dp::InsertOutcome::Collision { a, b } => {
                if let Some(found) = crate::dp::collision_k(rec.a, rec.b, a, b, n)
                    && ec::mul_equals_a(g, &[found], curve_a, k, p)
                {
                    shared.solve_with(found);
                }
            }
            crate::dp::InsertOutcome::Echo | crate::dp::InsertOutcome::Degenerate => {}
        }
    }
    if let Some(found) = shared.result() {
        return Ok(Outcome {
            k: found,
            telemetry: Telemetry::default(),
        });
    }
    let shared_ref = &shared;
    let registry_ref = &registry;

    std::thread::scope(|scope| {
        for worker in 0..jobs {
            let ctx = Ctx::<LIMBS, AUTO> {
                p,
                g: *g,
                k: *k,
                curve_a: *curve_a,
                table: &table,
                seed: config.seed,
                epoch,
                n,
                mu,
                i_sqrt,
                mask,
                cap,
                expect8,
                registry: registry_ref,
                sink,
                shared: shared_ref,
            };
            // Squad workers keep `[Fe; SQUAD_W]` batch locals (several MiB in
            // debug builds at SQUAD_W = 256); give each an explicit deep stack
            // rather than the 2 MiB default, which overflowed in debug tests.
            let spawned = std::thread::Builder::new()
                .name(format!("rho-squad-{worker}"))
                .stack_size(64 * 1024 * 1024)
                .spawn_scoped(scope, move || {
                    let mut squad = crate::squad::Squad::<LIMBS, AUTO>::new(
                        u32::try_from(worker).unwrap_or(0),
                        &ctx,
                    );
                    // Independent squads, no cross-squad rendezvous: a std
                    // `Barrier` here wedged intermittently (a squad parked at the
                    // wait with partners already departed — three exit protocols
                    // around the barrier all reproduced it, ~1 in 3 runs under
                    // load). The result slot is mutex-published and monotonic, so
                    // every squad observes resolution within one batch of the
                    // winner and exits on its own; nothing can strand a waiter.
                    loop {
                        if ctx.shared.resolved() {
                            break;
                        }
                        squad.batch(&ctx);
                    }
                });
            let _handle = spawned;
        }
    });

    let telemetry = Telemetry {
        steps: shared.steps(),
        batches: shared.batches(),
        dps: shared.dps(),
        escapes: shared.escapes(),
        restarts: shared.restarts(),
        threads: jobs,
    };
    let k = shared.result().ok_or(EngineError::NoResult)?;
    Ok(Outcome { k, telemetry })
}

/// `WALK_CAP = 20·2^t + 64`, saturating for large `t`.
#[must_use]
pub fn walk_cap(t: u32) -> u64 {
    if t >= 64 {
        u64::MAX
    } else {
        20_u64.saturating_mul(1_u64 << t).saturating_add(64)
    }
}

/// `jobs · W` with saturation — the walk population dividing the expected
/// collision age.
#[must_use]
pub fn saturating_jobs_steps(jobs: usize) -> u64 {
    crate::squad::widen(jobs).saturating_mul(u64::try_from(crate::squad::SQUAD_W).unwrap_or(1))
}

/// The small-order fallback: the linear scan for `k` with `k·G == target`,
/// `1 <= k < order`, one mixed addition and one projective comparison per
/// candidate. `k = 0` is never returned: the identity has no affine form,
/// so no affine `target` is the identity. `None` when `target` is not a
/// multiple of `g`.
#[must_use]
pub fn brute_force<const LIMBS: usize>(
    order: u64,
    g: &ec::Affine<LIMBS>,
    target: &ec::Affine<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> Option<u64> {
    let mut acc = ec::Jac::from_affine(g, p);
    for k in 1..order {
        if acc.is_zero() {
            // The true order divides `k`: the scan has wrapped.
            return None;
        }
        if acc.equals_affine(target, p) {
            return Some(k);
        }
        acc.mixed_add_a(g, curve_a, p);
    }
    None
}
