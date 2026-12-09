//! The `W = 256` squad: structure-of-arrays walk state and the batched-affine
//! step kernel.
//!
//! # The batch step, per walk
//!
//! 1. partition index of the stored `x` (plain: low nibble; auto: the mixed
//!    hash of the canonical x — the state is *already* canonical in auto
//!    mode, canonicalization happened when it was written);
//! 2. coefficient bookkeeping: `a += alpha`, `b += beta` mod `n`, exact per
//!    step in both modes — the negation flip at step 6 negates the whole
//!    pair, which the plain mode's retired lazy `u32` counters could not
//!    express;
//! 3. denominator `d = x_walk − x_{M_s}` — structurally nonzero by the
//!    table redraw ([`crate::table`] module docs);
//! 4. one batched inversion across the whole squad, prefix products and a
//!    single back-pass inside `fe::MontParams::batch_inverse`;
//! 5. `λ = dy / d`, `x' = λ² − x_walk − x_M`, `y' = λ·(x_walk − x') − y_walk`:
//!    two multiplies and one squaring — the affine step budget
//!    with the inversion amortized over [`SQUAD_W`] walks;
//! 6. canonicalization before storage: plain folds the sum onto its
//!    `{P, −P}` class representative ([`crate::walk::plain_negation_y`],
//!    smaller stored ordinate) and negates the coefficient pair on the
//!    flip — points `P` and `−P` share branch, index, and DP record, the
//!    √2 state-space cut; auto re-canonicalizes over the four φ-aliases
//!    with μ-scaled coefficients instead.
//!
//! Locks: the shard mutex is taken only inside
//! [`DpRegistry::insert`](crate::dp::DpRegistry::insert)'s lookup-and-decide,
//! never across the arithmetic above.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use fe::MontParams;

use crate::dp::{DpRecord, DpRegistry, InsertOutcome};
use crate::rng::SplitMix64;
use crate::scalar::{add_n, mul_n, sub_n};
use crate::table::WalkTable;
use crate::walk::{
    StepVerdict, WalkCtl, auto_index, canonicalize, dp_value, is_dp, plain_index, plain_negation_y,
};

/// Walks per squad (one batched inversion per
/// batch, `W` sized to amortize it). Re-tuned on the reference anchor
/// (2026-12-07 geometry matrix): 256 beats 64 by ~34% wall / ~25% steps at
/// `jobs = 4` — the wider walk population shortens the expected per-walk
/// collision age and amortizes the inversion further; 512 overflows the
/// squad thread stack (three `[Fe; W]` batch locals).
pub const SQUAD_W: usize = 256;

/// Widening helper: `usize` counters into `u64` telemetry without a lossy
/// `as` cast.
#[must_use]
pub fn widen(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

/// The cross-thread accumulation point: telemetry counters, the stop flag
/// and the result slot. Telemetry updates are
/// relaxed; the result slot is mutex-published (monotonic) — it is the only
/// shutdown signal squads act on.
#[derive(Debug, Default)]
pub struct Shared {
    steps: AtomicU64,
    batches: AtomicU64,
    dps: AtomicU64,
    escapes: AtomicU64,
    restarts: AtomicU64,
    stop: AtomicBool,
    result: std::sync::Mutex<Option<u64>>,
}

impl Shared {
    /// Fresh zeroed shared state, stop flag clear.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Total single-walk steps executed.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps.load(Ordering::Relaxed)
    }

    /// Batches executed (one batch = [`SQUAD_W`] walk-steps per squad).
    #[must_use]
    pub fn batches(&self) -> u64 {
        self.batches.load(Ordering::Relaxed)
    }

    /// Accepted distinguished points (echoes never count).
    #[must_use]
    pub fn dps(&self) -> u64 {
        self.dps.load(Ordering::Relaxed)
    }

    /// Escape actions performed (the automorphism mitigation telemetry).
    #[must_use]
    pub fn escapes(&self) -> u64 {
        self.escapes.load(Ordering::Relaxed)
    }

    /// Walk restarts (escape repeats, identity escapes, abandonment nets).
    #[must_use]
    pub fn restarts(&self) -> u64 {
        self.restarts.load(Ordering::Relaxed)
    }

    /// Whether a stop has been requested. Acquire pairs with the Release
    /// store in [`Self::solve_with`].
    #[must_use]
    pub fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// Whether a result has been published — mutex-ordered, monotonic once
    /// true. Every squad re-checks this at the top of its loop and exits on
    /// its own; there is no cross-squad rendezvous to wedge.
    #[must_use]
    pub fn resolved(&self) -> bool {
        // A poisoned lock (a squad panicked mid-run) reads as resolved: the
        // run is winding down either way.
        self.result.lock().map_or(true, |guard| guard.is_some())
    }

    /// The solved `k`, if a resolving thread verified and published one.
    #[must_use]
    pub fn result(&self) -> Option<u64> {
        let guard = self.result.lock().ok()?;
        *guard
    }

    /// Publishes `k` (first writer wins) and raises the stop flag.
    pub fn solve_with(&self, k: u64) {
        if let Ok(mut guard) = self.result.lock()
            && guard.is_none()
        {
            *guard = Some(k);
        }
        self.stop.store(true, Ordering::Release);
    }

    fn add_steps(&self, by: u64) {
        let _ = self.steps.fetch_add(by, Ordering::Relaxed);
    }

    fn add_batch(&self) {
        let _ = self.batches.fetch_add(1, Ordering::Relaxed);
    }

    fn add_dps(&self, by: u64) {
        let _ = self.dps.fetch_add(by, Ordering::Relaxed);
    }

    fn add_escapes(&self, by: u64) {
        let _ = self.escapes.fetch_add(by, Ordering::Relaxed);
    }

    fn add_restart(&self) {
        let _ = self.restarts.fetch_add(1, Ordering::Relaxed);
    }
}

/// Everything a squad needs, immutable for the run. The seed rides along
/// only for the walk-start label; the sink is the caller's persistence hook
/// Invoked exactly for accepted records.
pub struct Ctx<'a, const LIMBS: usize, const AUTO: bool> {
    /// Field parameters (the Montgomery-domain authority).
    pub p: &'a MontParams<LIMBS>,
    /// Generator, Montgomery coordinates.
    pub g: ec::Affine<LIMBS>,
    /// Public key `K = k·G`, Montgomery coordinates.
    pub k: ec::Affine<LIMBS>,
    /// The curve coefficient `a` of `y^2 = x^3 + a x + b` (Montgomery
    /// image): the plain one on the a = 1 curve class, a general value
    /// otherwise. Doubling sites only.
    pub curve_a: fe::Fe<LIMBS>,
    /// The shared walk table (identical in every squad, mergeable by design).
    pub table: &'a WalkTable<LIMBS>,
    /// The per-run seed (walk-start stream root).
    pub seed: u64,
    /// The resume epoch: `0` for a fresh run, the count of reloaded
    /// distinguished points otherwise. A nonzero epoch re-roots the
    /// walk-start streams, so a resumed run explores new starts against the
    /// reloaded registry instead of retracing the walks that produced it;
    /// the walk table still derives from `seed` alone, so old and new walks
    /// share one iteration function and can collide.
    pub epoch: u64,
    /// The subgroup order; `0 < n < 2^64`.
    pub n: u64,
    /// The μ table `(1, λ, n−1, n−λ)`; unused in plain mode.
    pub mu: [u64; 4],
    /// `√−1`, Montgomery image; unused in plain mode.
    pub i_sqrt: fe::Fe<LIMBS>,
    /// DP low-bits mask, `(1 << t) − 1`.
    pub mask: u64,
    /// `WALK_CAP = 20·2^t + 64`; unused in plain mode.
    pub cap: u64,
    /// Eight times the per-walk expected collision age; unused in plain mode.
    pub expect8: u64,
    /// The sharded DP registry.
    pub registry: &'a DpRegistry<LIMBS>,
    /// The accepted-record sink; the crate stays IO-free. `Sync` because
    /// every squad thread calls it.
    pub sink: &'a (dyn Fn(&DpRecord<LIMBS>) + Sync + 'a),
    /// Shared counters / stop / result.
    pub shared: &'a Shared,
}

impl<const LIMBS: usize, const AUTO: bool> core::fmt::Debug for Ctx<'_, LIMBS, AUTO> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        // The sink is an opaque closure; the rest identifies the run.
        f.debug_struct("Ctx")
            .field("auto", &AUTO)
            .field("n", &self.n)
            .field("mu", &self.mu)
            .field("mask", &self.mask)
            .field("cap", &self.cap)
            .field("expect8", &self.expect8)
            .finish()
    }
}

/// One squad: the structure-of-arrays hot columns plus the per-walk control blocks, sized
/// for [`SQUAD_W`] walks and the widest table.
#[derive(Debug)]
pub struct Squad<const LIMBS: usize, const AUTO: bool> {
    x: [fe::Fe<LIMBS>; SQUAD_W],
    y: [fe::Fe<LIMBS>; SQUAD_W],
    a: [u64; SQUAD_W],
    b: [u64; SQUAD_W],
    ctl: [WalkCtl<LIMBS>; SQUAD_W],
}

impl<const LIMBS: usize, const AUTO: bool> Squad<LIMBS, AUTO> {
    /// Builds a squad and cold-starts every walk from its
    /// `label_hash(seed, "walk-start")`-rooted, worker/walk-separated
    /// stream. The separation is pure `mix64` algebra — no addresses, no
    /// clocks.
    #[must_use]
    pub fn new(worker: u32, ctx: &Ctx<'_, LIMBS, AUTO>) -> Self {
        let fresh = crate::rng::label_hash(ctx.seed, "walk-start");
        let root = if ctx.epoch == 0 {
            fresh
        } else {
            crate::rng::mix64(fresh ^ crate::rng::mix64(ctx.epoch))
        };
        let worker_tag = crate::rng::mix64(u64::from(worker));
        let mut squad = Self {
            x: core::array::from_fn(|_| fe::Fe::from_limbs([0_u64; LIMBS])),
            y: core::array::from_fn(|_| fe::Fe::from_limbs([0_u64; LIMBS])),
            a: [0_u64; SQUAD_W],
            b: [0_u64; SQUAD_W],
            ctl: core::array::from_fn(|w| {
                let wtag = u64::try_from(w).unwrap_or(0);
                let personal = crate::rng::mix64(root ^ crate::rng::mix64(worker_tag ^ wtag));
                WalkCtl::new(SplitMix64::new(personal))
            }),
        };
        for w in 0..SQUAD_W {
            squad.seed_walk(w, ctx, false);
        }
        squad
    }

    /// Draws a fresh walk start: `a0, b0` uniform, point `a0·G + b0·K`,
    /// redrawn while the result is the identity; canonicalized with μ-scaled
    /// coefficients in auto mode. `count` distinguishes a mid-run reseed
    /// (counted) from the cold start (not a restart).
    fn seed_walk(&mut self, w: usize, ctx: &Ctx<'_, LIMBS, AUTO>, count: bool) {
        let n = ctx.n;
        let Some(x_slot) = self.x.get_mut(w) else {
            return;
        };
        let Some(y_slot) = self.y.get_mut(w) else {
            return;
        };
        let Some(a_slot) = self.a.get_mut(w) else {
            return;
        };
        let Some(b_slot) = self.b.get_mut(w) else {
            return;
        };
        let Some(ctl) = self.ctl.get_mut(w) else {
            return;
        };
        loop {
            let a0 = draw_below(&mut ctl.stream, n);
            let b0 = draw_below(&mut ctl.stream, n);
            // a0·G + b0·K = O (probability 1/n): redraw.
            let Some(pt) = crate::table::combo_checked(a0, b0, &ctx.g, &ctx.k, &ctx.curve_a, ctx.p)
            else {
                continue;
            };
            let (sx, sy, sa, sb) = if AUTO {
                let (cx, cy, j) = canonicalize(&pt.x, &pt.y, ctx.p, &ctx.i_sqrt);
                (
                    cx,
                    cy,
                    mul_n(a0, crate::table::mu_at(&ctx.mu, j), n),
                    mul_n(b0, crate::table::mu_at(&ctx.mu, j), n),
                )
            } else {
                // Negation-map canonicalization at walk start: the start
                // point joins its `{P, −P}` class representative, and the
                // flip negates both coefficients — `sa·G + sb·K == (sx, sy)`
                // stays exact.
                let cy = plain_negation_y(&pt.y, ctx.p);
                if cy == pt.y {
                    (pt.x, pt.y, a0, b0)
                } else {
                    (pt.x, cy, sub_n(0, a0, n), sub_n(0, b0, n))
                }
            };
            *x_slot = sx;
            *y_slot = sy;
            *a_slot = sa;
            *b_slot = sb;
            ctl.reseeded(&sx, &sy, sa, sb);
            if count {
                ctx.shared.add_restart();
            }
            // Walk starts are DP candidates like any other state.
            let dp_value = if AUTO { dp_value(&sx) } else { sx.low() };
            if is_dp(dp_value, ctx.mask) {
                let rec = Self::record_for(sx, sy, sa, sb, ctl.len, ctx);
                Self::emit(&rec, ctx);
            }
            return;
        }
    }

    /// One batch: the phase-1 / single-inversion / phase-2 pipeline, then
    /// the telemetry update. The caller loops [`Self::batch`] behind the
    /// barrier until [`Shared`] says stop — which also lets tests drive
    /// exact batch counts.
    pub fn batch(&mut self, ctx: &Ctx<'_, LIMBS, AUTO>) {
        let n = ctx.n;
        let modulus = ctx.p.modulus();
        // -- phase 1: partition, bookkeeping, denominators ------------------
        let mut dx: [fe::Fe<LIMBS>; SQUAD_W] =
            core::array::from_fn(|_| fe::Fe::from_limbs([0_u64; LIMBS]));
        let mut entry_x: [fe::Fe<LIMBS>; SQUAD_W] =
            core::array::from_fn(|_| fe::Fe::from_limbs([0_u64; LIMBS]));
        let mut entry_y: [fe::Fe<LIMBS>; SQUAD_W] =
            core::array::from_fn(|_| fe::Fe::from_limbs([0_u64; LIMBS]));
        for w in 0..SQUAD_W {
            let (Some(x_ref), Some(a_slot), Some(b_slot), Some(ex), Some(ey), Some(d_slot)) = (
                self.x.get(w),
                self.a.get_mut(w),
                self.b.get_mut(w),
                entry_x.get_mut(w),
                entry_y.get_mut(w),
                dx.get_mut(w),
            ) else {
                continue;
            };
            let s = if AUTO {
                auto_index(x_ref)
            } else {
                plain_index(x_ref)
            };
            let entry = ctx.table.entry(s);
            *ex = entry.px;
            *ey = entry.py;
            // Coefficient bookkeeping, exact per step in both modes: the
            // sum's coefficient pair must stay able to track the walked
            // point through the negation flip of step 6, which negates the
            // whole pair (the retired lazy `u32` counters could not).
            *a_slot = add_n(*a_slot, entry.alpha, n);
            *b_slot = add_n(*b_slot, entry.beta, n);
            *d_slot = x_ref.sub(&entry.px, modulus);
        }
        // -- the single inversion: prefix products + back-pass in `fe` ------
        let dinv = ctx.p.batch_inverse(&dx);
        // -- phase 2: finish every step, then per-walk decisions ------------
        let mut escapes: u64 = 0;
        for w in 0..SQUAD_W {
            let (Some(x_slot), Some(y_slot), Some(a_slot), Some(b_slot), Some(ctl)) = (
                self.x.get_mut(w),
                self.y.get_mut(w),
                self.a.get_mut(w),
                self.b.get_mut(w),
                self.ctl.get_mut(w),
            ) else {
                continue;
            };
            let (Some(d_ref), Some(ey), Some(ex)) = (dinv.get(w), entry_y.get(w), entry_x.get(w))
            else {
                continue;
            };
            let dy = y_slot.sub(ey, modulus);
            let lambda = {
                crate::audit::bump();
                ctx.p.mul_inline(d_ref, &dy)
            };
            let lambda_sq = {
                crate::audit::bump();
                ctx.p.mul_inline(&lambda, &lambda)
            };
            let t = lambda_sq.sub(x_slot, modulus);
            let x3 = t.sub(ex, modulus);
            let t2 = x_slot.sub(&x3, modulus);
            let y3 = {
                crate::audit::bump();
                ctx.p.mul_inline(&lambda, &t2).sub(y_slot, modulus)
            };
            let (mut nx, mut ny, mut na, mut nb) = (x3, y3, *a_slot, *b_slot);
            ctl.tick();
            if AUTO {
                let (cx, cy, j) = canonicalize(&nx, &ny, ctx.p, &ctx.i_sqrt);
                na = mul_n(na, crate::table::mu_at(&ctx.mu, j), n);
                nb = mul_n(nb, crate::table::mu_at(&ctx.mu, j), n);
                let mut state = (cx, cy, na, nb);
                let verdict = ctl.observe_auto(
                    &mut state,
                    ctx.p,
                    &ctx.curve_a,
                    &ctx.i_sqrt,
                    &ctx.mu,
                    n,
                    ctx.cap,
                    ctx.expect8,
                    &mut escapes,
                );
                match verdict {
                    StepVerdict::Keep => (nx, ny, na, nb) = state,
                    StepVerdict::Reseed => {
                        self.seed_walk(w, ctx, true);
                        continue;
                    }
                }
            } else {
                // -- negation-map canonicalization (plain) -----------------
                // The sum folds onto its `{P, −P}` class representative
                // before the DP test and storage: `P` and `−P` share the
                // partition index (it reads `x`, which negation preserves)
                // and the DP record, halving the state space. The flip
                // negates the coefficient pair with the point —
                // `−(a·G + b·K) = (−a)·G + (−b)·K` — keeping the pair exact.
                let cy = plain_negation_y(&ny, ctx.p);
                if cy != ny {
                    ny = cy;
                    na = sub_n(0, na, n);
                    nb = sub_n(0, nb, n);
                }
                // -- the fold makes retracing reachable: a flipped sum that
                // lands back in the same partition closes the classic
                // ~1/(2r) fruitless 2-cycle exactly (coefficients included),
                // so plain runs the 6.4 cycle nets with the plain
                // double-escape ----------------------------------------------
                let mut st = (nx, ny, na, nb);
                match ctl.observe_plain(
                    &mut st,
                    ctx.p,
                    &ctx.curve_a,
                    n,
                    ctx.cap,
                    ctx.expect8,
                    &mut escapes,
                ) {
                    StepVerdict::Keep => (nx, ny, na, nb) = st,
                    StepVerdict::Reseed => {
                        self.seed_walk(w, ctx, true);
                        continue;
                    }
                }
            }
            // -- the DP predicate on the mode's index value -----------------
            let dp_value = if AUTO { dp_value(&nx) } else { nx.low() };
            if is_dp(dp_value, ctx.mask) {
                let rec = Self::record_for(nx, ny, na, nb, ctl.len, ctx);
                Self::emit(&rec, ctx);
            }
            *x_slot = nx;
            *y_slot = ny;
            *a_slot = na;
            *b_slot = nb;
        }
        if escapes > 0 {
            ctx.shared.add_escapes(escapes);
        }
        ctx.shared.add_steps(widen(SQUAD_W));
        ctx.shared.add_batch();
    }

    /// Snapshot of walk `w`'s hot state `(x, y, a, b)` — the bookkeeping
    /// probe: an oracle recomputes `a·G + b·K` from the
    /// coefficients and compares against the walked point.
    #[must_use]
    pub fn walk_state(&self, idx: usize) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64) {
        let fallback = (
            fe::Fe::from_limbs([0_u64; LIMBS]),
            fe::Fe::from_limbs([0_u64; LIMBS]),
            0,
            0,
        );
        match (
            self.x.get(idx),
            self.y.get(idx),
            self.a.get(idx),
            self.b.get(idx),
        ) {
            (Some(x), Some(y), Some(a), Some(b)) => (*x, *y, *a, *b),
            _ => fallback,
        }
    }

    /// Builds the plain-domain record for a DP hit (two Montgomery exits —
    /// on acceptance, never per step). `step` is the emitting walk's age,
    /// `ctl.len` at the call site.
    fn record_for(
        x: fe::Fe<LIMBS>,
        y: fe::Fe<LIMBS>,
        a: u64,
        b: u64,
        step: u64,
        ctx: &Ctx<'_, LIMBS, AUTO>,
    ) -> DpRecord<LIMBS> {
        let (px, py) = crate::dp::to_plain(&x, &y, ctx.p);
        DpRecord {
            x: px,
            y: py,
            a,
            b,
            step,
        }
    }

    /// The registry decision plus the side effects: log on accept,
    /// resolve-and-verify on collision, count the accepted.
    fn emit(rec: &DpRecord<LIMBS>, ctx: &Ctx<'_, LIMBS, AUTO>) {
        match ctx.registry.insert(rec) {
            InsertOutcome::Accepted => {
                (ctx.sink)(rec);
                ctx.shared.add_dps(1);
            }
            InsertOutcome::Collision { a, b } => {
                // k = (a_mine − a_stored)·(b_stored − b_mine)^-1 mod n; the
                // resolving thread verifies `k·G == K` in-process before
                // publishing.
                if let Some(k) = crate::dp::collision_k(rec.a, rec.b, a, b, ctx.n)
                    && ec::mul_equals_a(&ctx.g, &[k], &ctx.curve_a, &ctx.k, ctx.p)
                {
                    ctx.shared.solve_with(k);
                }
            }
            InsertOutcome::Echo | InsertOutcome::Degenerate => {}
        }
    }
}

/// Uniform value in `[0, n)` by multiply-shift (Lemire): total for every
/// `n >= 1`, one multiply, no rejection loop -- the naive `v < n` retry
/// accepts with probability `n / 2^64`, astronomic-time for small orders.
fn draw_below(stream: &mut SplitMix64, n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let v = stream.next_u64();
    u64::try_from((u128::from(v) * u128::from(n)) >> 64).unwrap_or(0)
}
