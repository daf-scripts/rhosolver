//! The shared walk table.
//!
//! `r = 16` plain / `r = 32` automorphism entries, each `(alpha, beta)`
//! uniform in `[0, n)` and the point `M = alpha·G + beta·K`. The stream is
//! `label_hash(seed, "table")` — worker-independent, so every instance and
//! every run derives the identical table (the property that makes DP logs
//! mergeable by design).
//!
//! # The redraw rule
//!
//! Entry `i` is redrawn until the mode's index function of the entry
//! disagrees with `i`. Consequence: a walk standing in partition `i` adds
//! `M_i` with `x_walk != x_{M_i}`, so the batch denominator
//! `d = x_walk − x_{M_i}` is structurally nonzero (the
//! reference's corrupted-batch path becomes unreachable, not merely
//! unlikely). Cross-partition zeros are impossible because a walk only ever
//! adds its own partition's point.
//!
//! In automorphism mode the index function is evaluated on the entry's
//! *canonical* representative and that representative — with mu-scaled
//! coefficients — is what gets stored and added. The same argument then
//! holds verbatim for the canonical walk, whose states are canonical
//! points: equal x would imply equal index, contradicting the redraw.
//!
//! Plain mode stores the negation-map representative too (the smaller
//! stored ordinate of `{P, −P}`, via [`crate::walk::plain_negation_y`]),
//! with both coefficients negated on a flip: negation preserves `x`, so the
//! redraw rule and the structural-nonzero-denominator argument are unchanged,
//! while `P` and `−P` now share one branch point.

use fe::MontParams;

use crate::scalar;
use crate::walk::canonicalize;

/// Width of the plain-mode table (the reference value).
pub const R_PLAIN: usize = 16;

/// Width of the automorphism-mode table (the quantified study's r = 32).
pub const R_AUTO: usize = 32;

/// One table entry: the point a walk in this partition adds, with the
/// exact coefficient pair identifying that point as `alpha·G + beta·K`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Entry<const LIMBS: usize> {
    /// The partition this entry serves, `[0, r)`.
    pub partition: usize,
    /// Point `x`, Montgomery domain.
    pub px: fe::Fe<LIMBS>,
    /// Point `y`, Montgomery domain.
    pub py: fe::Fe<LIMBS>,
    /// Coefficient of `G` — the raw `alpha`, mu-scaled in auto mode.
    pub alpha: u64,
    /// Coefficient of `K` (see [`Entry::alpha`]).
    pub beta: u64,
}

/// Structure-of-arrays table for the hot loop: partition-indexed columns of
/// fixed [`R_AUTO`] depth, `r` entries live.
#[derive(Clone, Debug)]
pub struct WalkTable<const LIMBS: usize> {
    /// Live entry count: [`R_PLAIN`] or [`R_AUTO`].
    pub r: usize,
    /// Per-partition `x` column.
    pub px: [fe::Fe<LIMBS>; R_AUTO],
    /// Per-partition `y` column.
    pub py: [fe::Fe<LIMBS>; R_AUTO],
    /// Per-partition `G` coefficient.
    pub alpha: [u64; R_AUTO],
    /// Per-partition `K` coefficient.
    pub beta: [u64; R_AUTO],
}

impl<const LIMBS: usize> WalkTable<LIMBS> {
    /// Draws the table for the requested mode from `seed`. `auto`
    /// carries `(lambda, sqrt(-1))` — the Montgomery image — in automorphism
    /// mode; plain mode passes `None` and both are unused.
    #[must_use]
    pub fn build(
        p: &MontParams<LIMBS>,
        g: &ec::Affine<LIMBS>,
        k: &ec::Affine<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        n: u64,
        auto: Option<(u64, fe::Fe<LIMBS>)>,
        seed: u64,
    ) -> Self {
        let width = if auto.is_some() { R_AUTO } else { R_PLAIN };
        let mut stream = crate::rng::SplitMix64::new(crate::rng::label_hash(seed, "table"));
        let mut table = Self {
            r: width,
            px: [fe::Fe::from_limbs([0_u64; LIMBS]); R_AUTO],
            py: [fe::Fe::from_limbs([0_u64; LIMBS]); R_AUTO],
            alpha: [0_u64; R_AUTO],
            beta: [0_u64; R_AUTO],
        };
        let columns = table
            .px
            .iter_mut()
            .zip(&mut table.py)
            .zip(&mut table.alpha)
            .zip(&mut table.beta);
        for (idx, (((px_slot, py_slot), a_slot), b_slot)) in (0..width).zip(columns) {
            let entry = redrawn_entry(&mut stream, p, g, k, curve_a, n, auto, idx);
            *px_slot = entry.px;
            *py_slot = entry.py;
            *a_slot = entry.alpha;
            *b_slot = entry.beta;
        }
        table
    }

    /// The entry served to partition `s`, copied (the hot loop never holds
    /// a reference into the shared table across the batch). `s` is always
    /// in range by construction; the fallback keeps the accessor total.
    #[must_use]
    pub fn entry(&self, s: usize) -> Entry<LIMBS> {
        let i = if s < self.r { s } else { 0 };
        Entry {
            partition: i,
            px: *self.px.get(i).unwrap_or(&self.px[0]),
            py: *self.py.get(i).unwrap_or(&self.py[0]),
            alpha: *self.alpha.get(i).unwrap_or(&self.alpha[0]),
            beta: *self.beta.get(i).unwrap_or(&self.beta[0]),
        }
    }
}

/// The mu table `(1, lambda, n−1, n−lambda)`: multiplier
/// of the coefficient pair when a point is canonicalized to alias `j`
/// (`phi^j(P) = (lambda^j·a)G + (lambda^j·b)K`, `lambda² = −1 mod n`).
#[must_use]
pub fn mu_table(lam: u64, n: u64) -> [u64; 4] {
    [1, lam, scalar::sub_n(0, 1, n), scalar::sub_n(0, lam, n)]
}

/// The canonicalization multiplier for `alias`: `mu[alias]`. The alias index
/// of [`crate::walk::canonicalize`] is always `< 4`; the neutral `1` keeps
/// the lookup total for the impossible out-of-range alias.
#[must_use]
pub fn mu_at(mu: &[u64; 4], alias: usize) -> u64 {
    *mu.get(alias).unwrap_or(&1)
}

/// Draws candidate entries until the redraw rule accepts one, i.e. the
/// mode's index of the candidate point differs from the partition `i`
/// Coefficients are rejection-sampled uniform in `[0, n)`.
/// Auto entries store the canonical representative with mu-scaled
/// coefficients, so the stored point remains `alpha·G + beta·K` exactly.
fn redrawn_entry<const LIMBS: usize>(
    stream: &mut crate::rng::SplitMix64,
    p: &MontParams<LIMBS>,
    g: &ec::Affine<LIMBS>,
    k: &ec::Affine<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    n: u64,
    auto: Option<(u64, fe::Fe<LIMBS>)>,
    slot: usize,
) -> Entry<LIMBS> {
    loop {
        let coef_a = draw_below(stream, n);
        let coef_b = draw_below(stream, n);
        // The identity has no affine form: redraw (probability 1/n).
        let Some(raw) = combo_checked(coef_a, coef_b, g, k, curve_a, p) else {
            continue;
        };
        if let Some((lam, i_sqrt)) = auto {
            let (cx, cy, alias) = canonicalize(&raw.x, &raw.y, p, &i_sqrt);
            if crate::walk::auto_index(&cx) == slot {
                continue;
            }
            let mu = mu_table(lam, n);
            return Entry {
                partition: slot,
                px: cx,
                py: cy,
                alpha: scalar::mul_n(coef_a, mu_at(&mu, alias), n),
                beta: scalar::mul_n(coef_b, mu_at(&mu, alias), n),
            };
        }
        if crate::walk::plain_index(&raw.x) == slot {
            continue;
        }
        // Negation-map canonicalization: the stored point is the `{P, −P}`
        // class representative (smaller stored ordinate), and negating the
        // point negates both coefficients — the stored pair still satisfies
        // `alpha·G + beta·K == (px, py)` exactly. A walk in partition `s`
        // adds the same class member whether it stands on `P` or `−P`.
        let cy = crate::walk::plain_negation_y(&raw.y, p);
        if cy == raw.y {
            return Entry {
                partition: slot,
                px: raw.x,
                py: raw.y,
                alpha: coef_a,
                beta: coef_b,
            };
        }
        return Entry {
            partition: slot,
            px: raw.x,
            py: cy,
            alpha: scalar::sub_n(0, coef_a, n),
            beta: scalar::sub_n(0, coef_b, n),
        };
    }
}

/// Uniform value in `[0, n)` by multiply-shift (Lemire): total for every
/// `n >= 1`, one multiply, no rejection loop -- the naive `v < n` retry
/// accepts with probability `n / 2^64`, astronomic-time for small orders.
fn draw_below(stream: &mut crate::rng::SplitMix64, n: u64) -> u64 {
    if n == 0 {
        return 0;
    }
    let v = stream.next_u64();
    u64::try_from((u128::from(v) * u128::from(n)) >> 64).unwrap_or(0)
}

/// `a·G + b·K` as an affine point: two ladder runs and one Jacobian add
/// (table-build / walk-start path only — never the hot loop). The a = 1
/// facade; [`affine_combo_a`] takes the general curve coefficient.
#[must_use]
pub fn affine_combo<const LIMBS: usize>(
    coef_a: u64,
    coef_b: u64,
    g: &ec::Affine<LIMBS>,
    k: &ec::Affine<LIMBS>,
    p: &MontParams<LIMBS>,
) -> ec::Affine<LIMBS> {
    affine_combo_a(
        coef_a,
        coef_b,
        g,
        k,
        &fe::Fe::<LIMBS>::from_limbs(p.one_plain()),
        p,
    )
}

/// [`affine_combo`] with the general Weierstrass coefficient; the a = 1
/// call is the identical ladder.
#[must_use]
pub fn affine_combo_a<const LIMBS: usize>(
    coef_a: u64,
    coef_b: u64,
    g: &ec::Affine<LIMBS>,
    k: &ec::Affine<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> ec::Affine<LIMBS> {
    let ja = ec::scalar_mul_a(g, &[coef_a], curve_a, p);
    let jb = ec::scalar_mul_a(k, &[coef_b], curve_a, p);
    ja.full_add_a(&jb, curve_a, p).to_affine(p)
}

/// [`affine_combo_a`] with the identity made explicit: `None` when
/// `a·G + b·K` is the point at infinity. The table build and the walk
/// starts draw through this, because the affine conversion of the identity
/// is the zero pair — a real 2-torsion point on `b = 0` curves and an
/// off-curve pair otherwise, never a usable walk state.
#[must_use]
pub fn combo_checked<const LIMBS: usize>(
    coef_a: u64,
    coef_b: u64,
    g: &ec::Affine<LIMBS>,
    k: &ec::Affine<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> Option<ec::Affine<LIMBS>> {
    let ja = ec::scalar_mul_a(g, &[coef_a], curve_a, p);
    let jb = ec::scalar_mul_a(k, &[coef_b], curve_a, p);
    let sum = ja.full_add_a(&jb, curve_a, p);
    (!sum.is_zero()).then(|| sum.to_affine(p))
}
