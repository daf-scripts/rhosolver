//! Per-walk state machinery: index functions, the automorphism
//! canonicalization, the cycle history ring with the double-from-min-key
//! escape, the Brent checkpoint, and the abandonment policy.
//!
//! The batch kernel ([`crate::squad`]) owns the hot per-walk columns; this module
//! owns every per-walk decision around them. All of it is deterministic
//! given the walk's stream — no clock, no thread identity beyond the stream
//! seed.

use fe::MontParams;

use crate::rng::mix64;
use crate::scalar;

/// Depth of the canonical-hash ring: twice the longest detected period. A
/// period-`p` cycle is declared by comparing the newest `p` hashes with the
/// `p` before them, so nothing older is ever read.
pub const HIST_WINDOW: usize = 2 * HIST_MAX_PERIOD;

/// Longest period the ring detects directly; longer cycles fall to the
/// Brent checkpoint and the abandonment nets.
pub const HIST_MAX_PERIOD: usize = 4;

/// Width of the ring hash: `h = mix64(x_c) & 0xFFFF`.
pub const HIST_MASK: u64 = 0xFFFF;

/// Plain-mode partition index: `x.limbs[0] & 0xF` on the stored (Montgomery)
/// value. The Montgomery map is a fixed bijection,
/// so partition balance is preserved; the choice is documented once, here,
/// and reused by the table redraw and the DP predicate's value.
///
/// Negation-map note: the plain walk canonicalizes every state onto its
/// `{P, −P}` class representative ([`plain_negation_y`]), and negation
/// preserves `x` — so `P` and `−P` read the same partition index and land on
/// the same walk branch. That is the halving: the r = 16 branches partition
/// the `n/2` negation classes instead of the `n` points.
#[must_use]
pub fn plain_index<const LIMBS: usize>(x: &fe::Fe<LIMBS>) -> usize {
    let low = x.low() & 0xF;
    usize::try_from(low).unwrap_or(0)
}

/// The plain-mode negation-map canonicalization (the reference's
/// `canonicalize_negation`, ecdlp.live `rho.rs`): over the class `{P, −P}`
/// the representative with the **smaller stored ordinate** is canonical —
/// `y_c = min(y, p − y)` on the stored (Montgomery) images. The Montgomery
/// map is a fixed bijection, so the choice only selects *which* class
/// representative is canonical, never breaks canonicity: `−P` carries image
/// `p − ŷ`, exactly one of the two is the smaller (they are equal only at
/// the 2-torsion ordinate `ŷ = 0`, which is its own negation), and every
/// consumer — walk states, table entries, DP records — canonicalizes
/// through this one function. Points `P` and `−P` therefore share the
/// stored ordinate, hence the partition index and the DP record; the DP
/// predicate reads `x`, which negation preserves, so it operates on the
/// canonical representative by construction. The caller negates the
/// coefficient pair `(a, b) mod n` whenever the flip fires — `−(aG + bK) =
/// (−a)G + (−b)K` — keeping `a·G + b·K == (x, y)` exact. The identity never
/// reaches this function (walk states are kept on real affine points).
#[must_use]
pub fn plain_negation_y<const LIMBS: usize>(
    y: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> fe::Fe<LIMBS> {
    let negated = y.neg(p.modulus());
    if fe::Fe::cmp_limbs(negated.limbs(), y.limbs()) == core::cmp::Ordering::Less {
        negated
    } else {
        *y
    }
}

/// Automorphism-mode partition index: `mix64(x_c) mod 32` on the low limb of
/// the canonical x (the mixed hash, never raw low bits,
/// because low-bit index degeneracy under canonical translation is measured,
/// not hypothetical).
#[must_use]
pub fn auto_index<const LIMBS: usize>(x: &fe::Fe<LIMBS>) -> usize {
    let h = mix64(x.low()) & 0x1F;
    usize::try_from(h).unwrap_or(0)
}

/// The ring hash of a state: `mix64(x_c) & 0xFFFF`.
#[must_use]
pub fn hist_hash<const LIMBS: usize>(x: &fe::Fe<LIMBS>) -> u64 {
    mix64(x.low()) & HIST_MASK
}

/// The DP stream: the FULL 64-bit mix64 of the canonical x, no truncation.
/// The cycle-history hash is 16-bit by design ([`HIST_MASK`], the ring net);
/// the DP predicate needs the whole stream or every mask bit above 16 is
/// dead and the effective density pins at 2^-16 (measured: steps/DP = 2^16.1
/// at nominal 2^-18 before this split).
#[must_use]
pub fn dp_value<const LIMBS: usize>(x: &fe::Fe<LIMBS>) -> u64 {
    mix64(x.low())
}

/// The DP predicate on the mode's index value: low `t` bits zero,
/// `t = dp_bits(n)`. `value` is the raw low limb in plain
/// mode and `mix64(low limb)` in automorphism mode — the same quantity the
/// partition index reads, per the quantified report's rule that the same
/// mixed hash selects the DP.
#[must_use]
pub fn is_dp(value: u64, mask: u64) -> bool {
    value & mask == 0
}

/// Lexicographic `(x, y)` order on stored field elements — the canonical
/// minimality key. The comparison runs on the stored (Montgomery) values: a
/// fixed bijection of the plain residues, so the choice only selects *which*
/// class representative is canonical, never breaks canonicity — every
/// consumer canonicalizes through the one [`canonicalize`] below.
#[must_use]
pub fn xy_less<const LIMBS: usize>(
    ax: &fe::Fe<LIMBS>,
    ay: &fe::Fe<LIMBS>,
    bx: &fe::Fe<LIMBS>,
    by: &fe::Fe<LIMBS>,
) -> bool {
    match fe::Fe::cmp_limbs(ax.limbs(), bx.limbs()) {
        core::cmp::Ordering::Less => true,
        core::cmp::Ordering::Greater => false,
        core::cmp::Ordering::Equal => {
            fe::Fe::cmp_limbs(ay.limbs(), by.limbs()) == core::cmp::Ordering::Less
        }
    }
}

/// The automorphism canonicalization: over the alias set
/// `A0=(x,y)`, `A1=phi(X)=(p−x, i·y)`, `A2=−X=(x, p−y)`,
/// `A3=−phi(X)=(p−x, p−i·y)`, return the lexicographic-minimum
/// representative and its alias index (ties keep the lower index).
///
/// The abscissa decides first: `x` against `−x` picks the pair
/// `{A0, A2}` or the pair `{A1, A3}`, and the ordinate picks within the
/// pair. So the field multiply `i·y` is issued only when `−x < x` — half
/// the time — and the result is exactly the minimum of the full four-way
/// scan, which remains as the `x = −x` fallback (`x = 0`, where all four
/// abscissas tie). The identity never reaches this function; walk states
/// are kept on real affine points ([`escape_double`]).
#[must_use]
pub fn canonicalize<const LIMBS: usize>(
    x: &fe::Fe<LIMBS>,
    y: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
    i_sqrt: &fe::Fe<LIMBS>,
) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>, usize) {
    let modulus = p.modulus();
    let neg_x = x.neg(modulus);
    match fe::Fe::cmp_limbs(x.limbs(), neg_x.limbs()) {
        core::cmp::Ordering::Less => {
            let neg_y = y.neg(modulus);
            if fe::Fe::cmp_limbs(neg_y.limbs(), y.limbs()) == core::cmp::Ordering::Less {
                (*x, neg_y, 2)
            } else {
                (*x, *y, 0)
            }
        }
        core::cmp::Ordering::Greater => {
            let iy = {
                crate::audit::bump();
                p.mul_inline(i_sqrt, y)
            };
            let neg_iy = iy.neg(modulus);
            if fe::Fe::cmp_limbs(neg_iy.limbs(), iy.limbs()) == core::cmp::Ordering::Less {
                (neg_x, neg_iy, 3)
            } else {
                (neg_x, iy, 1)
            }
        }
        core::cmp::Ordering::Equal => canonicalize_scan(x, y, p, i_sqrt),
    }
}

/// The four-way scan behind [`canonicalize`]: every alias built, the
/// lexicographic minimum taken, ties to the lower index. The reference
/// definition, and the path for `x = −x`.
fn canonicalize_scan<const LIMBS: usize>(
    x: &fe::Fe<LIMBS>,
    y: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
    i_sqrt: &fe::Fe<LIMBS>,
) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>, usize) {
    let modulus = p.modulus();
    let neg_x = x.neg(modulus);
    let iy = {
        crate::audit::bump();
        p.mul(i_sqrt, y)
    };
    // The four class representatives; the negations stay inline so the
    // candidate table reads exactly as specified.
    let cands: [(fe::Fe<LIMBS>, fe::Fe<LIMBS>); 4] = [
        (*x, *y),
        (neg_x, iy),
        (*x, y.neg(modulus)),
        (neg_x, iy.neg(modulus)),
    ];
    let mut best = 0_usize;
    for (j, cand) in cands.iter().enumerate().skip(1) {
        let (bx, by) = cands.get(best).unwrap_or(&cands[0]);
        if xy_less(&cand.0, &cand.1, bx, by) {
            best = j;
        }
    }
    let best_entry = cands.get(best).unwrap_or(&cands[0]);
    (best_entry.0, best_entry.1, best)
}

/// The 8-class negation-extended canonicalization: the representative is the
/// lexicographic minimum over the full multiset `{phi_j(X), −phi_j(X)}` for
/// `j = 0..4` — the plain negation map (`{P, −P}`, smaller stored ordinate)
/// folded into the φ-quotient, per the opt/auto-negmap charter.
///
/// # The degeneracy (why 8 classes collapse onto 4)
///
/// On the `y² = x³ + x` (`b = 0`) curve class the φ endomorphism squares to
/// negation: `phi²(X) = (x, i²·y) = (x, −y) = −X` — the same relation
/// `lambda² ≡ −1 (mod n)` that the problem layer derives encodes as
/// `[lambda]² = [−1]` on the subgroup. So `−phi_j(X) = phi_{j+2}(X)` and the
/// 8-element multiset holds each of the 4 orbit points *twice*; the class
/// group is already closed under negation and the orbit (hence the state
/// space, `n/4` classes) cannot shrink further. This function therefore
/// selects exactly the representative [`canonicalize`] selects — same point,
/// same alias, same μ-scaled coefficients — and costs 4 extra compares and
/// no extra field work. It is kept as the executable statement of the
/// 8-class clause and as the equivalence oracle in the tests; the hot loop
/// keeps [`canonicalize`], the faster of the two measured equals.
///
/// Ordering: candidates scan as `A0, −A0, A1, −A1, A2, −A2, A3, −A3` with
/// strict-less replacement (first occurrence wins ties), and the winning
/// position maps back to the μ-table alias (`−A_j ≡ A_{j+2}`), so the
/// returned alias always satisfies `rep = phi^alias(X)` with the matching
/// `mu[alias]` coefficient scaling.
#[must_use]
pub fn canonicalize8<const LIMBS: usize>(
    x: &fe::Fe<LIMBS>,
    y: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
    i_sqrt: &fe::Fe<LIMBS>,
) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>, usize) {
    let modulus = p.modulus();
    let neg_x = x.neg(modulus);
    let iy = {
        crate::audit::bump();
        p.mul(i_sqrt, y)
    };
    let a1 = (neg_x, iy);
    let a2 = (*x, y.neg(modulus));
    let a3 = (neg_x, iy.neg(modulus));
    let a0 = (*x, *y);
    // The 8-multiset; each entry pairs with its mu-table alias. The
    // duplicates are copies of already-computed tuples — no new field ops.
    // (`-A_j = A_(j+2)`: the orbit is closed under negation on this family,
    // so positions 4..8 repeat positions 0..4 — the ALIAS_OF remap maps each
    // position to the mu-table alias of the point it holds.)
    let cands: [(fe::Fe<LIMBS>, fe::Fe<LIMBS>); 8] = [a0, a2, a1, a3, a2, a0, a3, a1];
    let alias_of = [0_usize, 2, 1, 3, 2, 0, 3, 1];
    let mut best = 0_usize;
    for (j, cand) in cands.iter().enumerate().skip(1) {
        let (bx, by) = cands.get(best).unwrap_or(&cands[0]);
        if xy_less(&cand.0, &cand.1, bx, by) {
            best = j;
        }
    }
    let best_entry = cands.get(best).unwrap_or(&cands[0]);
    (
        best_entry.0,
        best_entry.1,
        *alias_of.get(best).unwrap_or(&0),
    )
}

/// The escape action (adopted from the audited kernel): double the given cycle member — a group operation
/// with the exact coefficients `(2a, 2b) mod n` — and re-canonicalize the
/// result. `None` means the double is the identity (the member was the
/// 2-torsion point); the caller reseeds, exactly like the reference's
/// identity-lost path.
#[must_use]
pub fn escape_double<const LIMBS: usize>(
    mx: &fe::Fe<LIMBS>,
    my: &fe::Fe<LIMBS>,
    a: u64,
    b: u64,
    p: &MontParams<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    i_sqrt: &fe::Fe<LIMBS>,
    mu: &[u64; 4],
    n: u64,
) -> Option<(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)> {
    let aff = ec::Affine { x: *mx, y: *my };
    // A fresh affine lift carries `Z = 1`, so the escape doubling uses the
    // Z1=1-specialized shape (valid for any curve coefficient).
    let d2 = ec::Jac::from_affine(&aff, p).double_z1_a(curve_a, p);
    if d2.is_zero() {
        return None;
    }
    let doubled = d2.to_affine(p);
    let (cx, cy, alias) = canonicalize(&doubled.x, &doubled.y, p, i_sqrt);
    let a2 = scalar::add_n(a, a, n);
    let b2 = scalar::add_n(b, b, n);
    Some((
        cx,
        cy,
        scalar::mul_n(a2, crate::table::mu_at(mu, alias), n),
        scalar::mul_n(b2, crate::table::mu_at(mu, alias), n),
    ))
}

/// The plain-mode escape action: the same double-from-min-key clause with
/// the plain representative in place of the φ-alias. Double the given
/// cycle member to the exact coefficients `(2a, 2b)`, then re-fold to the
/// `{P, −P}` representative — negating the pair with the point on flip.
/// `None` means the double is the identity (the member was 2-torsion;
/// unreachable for odd `n`), and the caller reseeds.
#[must_use]
pub fn escape_double_plain<const LIMBS: usize>(
    mx: &fe::Fe<LIMBS>,
    my: &fe::Fe<LIMBS>,
    a: u64,
    b: u64,
    p: &MontParams<LIMBS>,
    curve_a: &fe::Fe<LIMBS>,
    n: u64,
) -> Option<(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)> {
    let aff = ec::Affine { x: *mx, y: *my };
    let d2 = ec::Jac::from_affine(&aff, p).double_a(curve_a, p);
    if d2.is_zero() {
        return None;
    }
    let doubled = d2.to_affine(p);
    let cy = plain_negation_y(&doubled.y, p);
    let a2 = scalar::add_n(a, a, n);
    let b2 = scalar::add_n(b, b, n);
    if cy == doubled.y {
        Some((doubled.x, doubled.y, a2, b2))
    } else {
        Some((
            doubled.x,
            cy,
            scalar::sub_n(0, a2, n),
            scalar::sub_n(0, b2, n),
        ))
    }
}

/// One retained walk state. The escape doubles the exact least-key member of
/// a detected cycle, so the newest [`HIST_MAX_PERIOD`] states are kept whole.
#[derive(Clone, Copy, Debug)]
struct Slot<const LIMBS: usize> {
    x: fe::Fe<LIMBS>,
    y: fe::Fe<LIMBS>,
    a: u64,
    b: u64,
}

/// The cycle history: a ring of the newest [`HIST_WINDOW`] canonical hashes
/// and a ring of the newest [`HIST_MAX_PERIOD`] full states, written in
/// place (one hash and one state per step, nothing moved). A cycle is
/// declared when the trailing `p ∈ 1..=4` hashes repeat as a contiguous
/// block; the cycle members are the most recent `p` states.
#[derive(Clone, Debug)]
struct History<const LIMBS: usize> {
    hashes: [u64; HIST_WINDOW],
    states: [Slot<LIMBS>; HIST_MAX_PERIOD],
    /// Entries pushed since the last clear, saturating at [`HIST_WINDOW`].
    len: usize,
    /// The next write position in the hash ring; the state ring uses it
    /// modulo its own depth, which divides [`HIST_WINDOW`].
    cursor: usize,
}

impl<const LIMBS: usize> History<LIMBS> {
    fn new() -> Self {
        Self {
            hashes: [0; HIST_WINDOW],
            states: [Slot {
                x: fe::Fe::from_limbs([0_u64; LIMBS]),
                y: fe::Fe::from_limbs([0_u64; LIMBS]),
                a: 0,
                b: 0,
            }; HIST_MAX_PERIOD],
            len: 0,
            cursor: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.cursor = 0;
    }

    fn push(&mut self, hash: u64, x: &fe::Fe<LIMBS>, y: &fe::Fe<LIMBS>, a: u64, b: u64) {
        if let Some(slot) = self.hashes.get_mut(self.cursor) {
            *slot = hash;
        }
        if let Some(slot) = self.states.get_mut(self.cursor % HIST_MAX_PERIOD) {
            *slot = Slot { x: *x, y: *y, a, b };
        }
        self.cursor = (self.cursor + 1) % HIST_WINDOW;
        self.len = (self.len + 1).min(HIST_WINDOW);
    }

    /// The ring position `back` entries before the newest one.
    const fn position(&self, back: usize) -> usize {
        (self.cursor + HIST_WINDOW - 1 - back % HIST_WINDOW) % HIST_WINDOW
    }

    /// The hash `back` entries before the newest (`0` is the newest).
    fn hash_at(&self, back: usize) -> u64 {
        self.hashes.get(self.position(back)).copied().unwrap_or(0)
    }

    /// The detected period `p ∈ 1..=4`, if the trailing `p` hashes repeat
    /// the block before them; the shortest such period.
    fn period(&self) -> Option<usize> {
        (1..=HIST_MAX_PERIOD).find(|&p| {
            self.len >= 2 * p && (0..p).all(|back| self.hash_at(back) == self.hash_at(back + p))
        })
    }

    /// The least-key member of the current cycle: the minimum `(x, y)` state
    /// among the most recent `p` entries, the oldest winning ties.
    /// Meaningful right after [`Self::period`] matched.
    fn least_cycle_member(&self, p: usize) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64) {
        let mut best: Option<&Slot<LIMBS>> = None;
        for back in (0..p.min(HIST_MAX_PERIOD).min(self.len)).rev() {
            let Some(slot) = self.states.get(self.position(back) % HIST_MAX_PERIOD) else {
                continue;
            };
            if best.is_none_or(|b| xy_less(&slot.x, &slot.y, &b.x, &b.y)) {
                best = Some(slot);
            }
        }
        best.map_or(
            (
                fe::Fe::from_limbs([0_u64; LIMBS]),
                fe::Fe::from_limbs([0_u64; LIMBS]),
                0,
                0,
            ),
            |s| (s.x, s.y, s.a, s.b),
        )
    }
}

/// The Brent checkpoint (the backup net): a checkpoint at
/// power-of-two ages; when the walk returns to the checkpoint point the
/// whole cycle since it has closed and its least-key member escapes —
/// covering periods longer than the history window.
#[derive(Clone, Debug)]
struct Brent<const LIMBS: usize> {
    chk_x: fe::Fe<LIMBS>,
    chk_y: fe::Fe<LIMBS>,
    best_x: fe::Fe<LIMBS>,
    best_y: fe::Fe<LIMBS>,
    best_a: u64,
    best_b: u64,
    since: u64,
    power: u64,
}

impl<const LIMBS: usize> Brent<LIMBS> {
    fn new() -> Self {
        Self {
            chk_x: fe::Fe::from_limbs([0_u64; LIMBS]),
            chk_y: fe::Fe::from_limbs([0_u64; LIMBS]),
            best_x: fe::Fe::from_limbs([0_u64; LIMBS]),
            best_y: fe::Fe::from_limbs([0_u64; LIMBS]),
            best_a: 0,
            best_b: 0,
            since: 0,
            power: 1,
        }
    }

    /// Re-arms the checkpoint on the given state (walk start, post-escape).
    fn reset(&mut self, x: &fe::Fe<LIMBS>, y: &fe::Fe<LIMBS>, a: u64, b: u64) {
        self.chk_x = *x;
        self.chk_y = *y;
        self.best_x = *x;
        self.best_y = *y;
        self.best_a = a;
        self.best_b = b;
        self.since = 0;
        self.power = 1;
    }

    /// Observes the post-step state; `Some` carries the least-key member of
    /// the closed long cycle — the escape input, matching the reference
    /// kernel's checkpoint-return path.
    fn observe(
        &mut self,
        x: &fe::Fe<LIMBS>,
        y: &fe::Fe<LIMBS>,
        a: u64,
        b: u64,
    ) -> Option<(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)> {
        self.since += 1;
        if xy_less(x, y, &self.best_x, &self.best_y) {
            self.best_x = *x;
            self.best_y = *y;
            self.best_a = a;
            self.best_b = b;
        }
        if *x == self.chk_x && *y == self.chk_y {
            self.since = 0;
            self.power = 1;
            return Some((self.best_x, self.best_y, self.best_a, self.best_b));
        }
        if self.since >= self.power {
            self.chk_x = *x;
            self.chk_y = *y;
            self.best_x = *x;
            self.best_y = *y;
            self.best_a = a;
            self.best_b = b;
            self.since = 0;
            self.power = self.power.saturating_mul(2);
        }
        None
    }
}

/// Per-walk control state (the non-SoA half of the squad): coefficient
/// bookkeeping lives in the squad columns; this carries the stream, the
/// age, and the automorphism cycle machinery.
#[derive(Debug)]
pub struct WalkCtl<const LIMBS: usize> {
    /// The walk's private stream; restarts keep drawing, so the whole point
    /// sequence stays a function of the seed.
    pub stream: crate::rng::SplitMix64,
    /// Steps since the walk (re)started: the abandonment age and the
    /// `WALK_CAP` yardstick.
    pub len: u64,
    hist: History<LIMBS>,
    brent: Brent<LIMBS>,
    /// Min-key signature of the previous escape; a repeat abandons the walk
    /// (the one-`Option`-per-walk adoption).
    last_escape: Option<(fe::Fe<LIMBS>, fe::Fe<LIMBS>)>,
    /// Escape result parked by [`Self::escape_from`] for the caller.
    escaped: Option<(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)>,
}

/// What the squad does with a walk after its post-step observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepVerdict {
    /// Keep the state the batch step produced.
    Keep,
    /// The walk was abandoned (repeat escape, identity escape, walk cap or
    /// 8x-expected age): restart from a fresh stream draw.
    Reseed,
}

impl<const LIMBS: usize> WalkCtl<LIMBS> {
    /// A control block over the given stream. The history / Brent state is
    /// unconditionally allocated (a few KiB per squad) and simply unused in
    /// plain mode — branches, not layout, separate the modes.
    #[must_use]
    pub fn new(stream: crate::rng::SplitMix64) -> Self {
        Self {
            stream,
            len: 0,
            hist: History::new(),
            brent: Brent::new(),
            last_escape: None,
            escaped: None,
        }
    }

    /// Resets the mutable machinery for a fresh walk (start or reseed). The
    /// history and Brent state serve both modes: the negation map gives the
    /// plain walk the same retracing exposure the φ-alias gives auto.
    pub fn reseeded(&mut self, x: &fe::Fe<LIMBS>, y: &fe::Fe<LIMBS>, a: u64, b: u64) {
        self.len = 0;
        self.last_escape = None;
        self.escaped = None;
        self.hist.clear();
        self.brent.reset(x, y, a, b);
    }

    /// Records one elapsed step.
    pub const fn tick(&mut self) {
        self.len += 1;
    }

    /// The automorphism post-step pipeline, in reference-kernel order:
    /// history push, period-1..4 detection with the double-from-min-key
    /// escape, repeat-escape abandonment, Brent checkpoint, then the
    /// abandonment nets (`WALK_CAP = 20·2^t + 64` and `8×` the per-walk
    /// expected collision age). `state` is the canonicalized post-step
    /// state, updated in place on escape; `escapes` counts escape actions.
    /// The argument list mirrors the mitigation clause list verbatim; the
    /// squad hands the context over unchanged.
    pub fn observe_auto(
        &mut self,
        state: &mut (fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64),
        p: &MontParams<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        i_sqrt: &fe::Fe<LIMBS>,
        mu: &[u64; 4],
        n: u64,
        cap: u64,
        expect8: u64,
        escapes: &mut u64,
    ) -> StepVerdict {
        // -- push, detect, escape (detection + action) ----------------------
        let h = hist_hash(&state.0);
        self.hist.push(h, &state.0, &state.1, state.2, state.3);
        if let Some(pd) = self.hist.period() {
            let member = self.hist.least_cycle_member(pd);
            if !self.escape_from(&member, p, curve_a, i_sqrt, mu, n, escapes) {
                return StepVerdict::Reseed;
            }
            self.take_escape_into(state);
            self.after_escape(state);
        }
        // -- Brent checkpoint: the long-cycle backup ------------------------
        if let Some(member) = self.brent.observe(&state.0, &state.1, state.2, state.3) {
            if !self.escape_from(&member, p, curve_a, i_sqrt, mu, n, escapes) {
                return StepVerdict::Reseed;
            }
            self.take_escape_into(state);
            self.after_escape(state);
            self.brent.reset(&state.0, &state.1, state.2, state.3);
        }
        // -- abandonment nets ------------------------------------------------
        if self.len > 0 && (self.len > cap || self.len > expect8) {
            return StepVerdict::Reseed;
        }
        StepVerdict::Keep
    }

    /// The plain post-step pipeline: the same 6.4 cycle nets as
    /// [`Self::observe_auto`] — history push, period detection, the
    /// double-from-min-key escape, repeat-escape abandonment, Brent — with
    /// the plain representative in the escape action and no alias algebra.
    /// The negation map makes the classic ~1/(2r) fruitful 2-cycle
    /// reachable in plain mode (a flipped retraced step closes `C →
    /// −(C+M_s) → C` exactly, coefficients included), so the nets are no
    /// longer auto-only. The age nets ride along unchanged.
    pub fn observe_plain(
        &mut self,
        state: &mut (fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64),
        p: &MontParams<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        n: u64,
        cap: u64,
        expect8: u64,
        escapes: &mut u64,
    ) -> StepVerdict {
        let h = hist_hash(&state.0);
        self.hist.push(h, &state.0, &state.1, state.2, state.3);
        if let Some(pd) = self.hist.period() {
            let member = self.hist.least_cycle_member(pd);
            if !self.escape_from_plain(&member, p, curve_a, n, escapes) {
                return StepVerdict::Reseed;
            }
            self.take_escape_into(state);
            self.after_escape(state);
        }
        if let Some(member) = self.brent.observe(&state.0, &state.1, state.2, state.3) {
            if !self.escape_from_plain(&member, p, curve_a, n, escapes) {
                return StepVerdict::Reseed;
            }
            self.take_escape_into(state);
            self.after_escape(state);
            self.brent.reset(&state.0, &state.1, state.2, state.3);
        }
        if self.len > 0 && (self.len > cap || self.len > expect8) {
            return StepVerdict::Reseed;
        }
        StepVerdict::Keep
    }

    /// Plain shared escape tail: repeat-signature abandonment, then the
    /// plain doubling action. `true` = escaped state parked for
    /// [`Self::take_escape_into`]; `false` = repeat escape or identity
    /// double, the walk must reseed.
    fn escape_from_plain(
        &mut self,
        member: &(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64),
        p: &MontParams<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        n: u64,
        escapes: &mut u64,
    ) -> bool {
        let signature = (member.0, member.1);
        if self.last_escape == Some(signature) {
            return false; // second escape of the same cycle: abandon
        }
        self.last_escape = Some(signature);
        match escape_double_plain(&member.0, &member.1, member.2, member.3, p, curve_a, n) {
            Some(next) => {
                self.escaped = Some(next);
                *escapes += 1;
                true
            }
            None => false,
        }
    }

    /// Post-escape bookkeeping: the history restarts on the escaped state.
    fn after_escape(&mut self, state: &(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)) {
        self.hist.clear();
        let h = hist_hash(&state.0);
        self.hist.push(h, &state.0, &state.1, state.2, state.3);
    }

    /// Shared escape tail: repeat-signature abandonment, then the doubling
    /// action. `true` = escaped state parked for [`Self::take_escape_into`];
    /// `false` = repeat escape or identity double, the walk must reseed.
    fn escape_from(
        &mut self,
        member: &(fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64),
        p: &MontParams<LIMBS>,
        curve_a: &fe::Fe<LIMBS>,
        i_sqrt: &fe::Fe<LIMBS>,
        mu: &[u64; 4],
        n: u64,
        escapes: &mut u64,
    ) -> bool {
        let signature = (member.0, member.1);
        if self.last_escape == Some(signature) {
            return false; // second escape of the same cycle: abandon
        }
        self.last_escape = Some(signature);
        match escape_double(
            &member.0, &member.1, member.2, member.3, p, curve_a, i_sqrt, mu, n,
        ) {
            Some(next) => {
                self.escaped = Some(next);
                *escapes += 1;
                true
            }
            None => false,
        }
    }

    /// Moves the parked escape result into the walk state.
    fn take_escape_into(&mut self, state: &mut (fe::Fe<LIMBS>, fe::Fe<LIMBS>, u64, u64)) {
        if let Some(next) = self.escaped.take() {
            *state = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Brent;
    use super::History;
    use super::canonicalize;
    use super::hist_hash;
    use super::xy_less;
    use fe::MontParams;

    fn p64() -> MontParams<1> {
        // A fixed odd prime; only field arithmetic (negation, one multiply)
        // runs under it in these tests, never a curve identity.
        MontParams::new([0xFFFF_FFFF_FFFF_FFD5]).expect("odd nonzero modulus")
    }

    fn fe1(v: u64) -> fe::Fe<1> {
        fe::Fe::from_limbs([v])
    }

    #[test]
    fn plain_negation_y_picks_the_smaller_image_and_is_involutive() {
        let p = p64();
        // Both halves of the class, plus the self-negated zero ordinate.
        for y in [0_u64, 100, 0x5555_5555, 0xFFFF_FFFF_FFFF_FFD4] {
            let y = fe1(y);
            let c = super::plain_negation_y(&y, &p);
            let c_neg = c.neg(p.modulus());
            assert!(
                fe::Fe::cmp_limbs(c.limbs(), c_neg.limbs()) != core::cmp::Ordering::Greater,
                "canonical ordinate is the smaller image"
            );
            assert_eq!(
                super::plain_negation_y(&c, &p),
                c,
                "idempotent on the representative"
            );
            // The class is preserved: negating the input negates the output.
            let yn = y.neg(p.modulus());
            assert_eq!(
                super::plain_negation_y(&yn, &p),
                c,
                "y and p-y agree on the representative"
            );
        }
    }

    #[test]
    fn canonicalize8_equals_canonicalize_and_the_8multiset_is_the_4set() {
        let p = p64();
        let i = fe1(5);
        let mut stream = crate::rng::SplitMix64::new(0x0008_EAD8);
        for _ in 0..512 {
            let x = fe1(stream.next_u64() | 1);
            let y = fe1(stream.next_u64() | 1);
            // (a) the 8-element multiset {phi_j, -phi_j} equals the 4-set
            // {phi_j}: negation is phi^2 because i^2 = -1 in the field.
            let modulus = p.modulus();
            let neg_x = x.neg(modulus);
            let iy = p.mul(&i, &y);
            let four = [
                (x, y),
                (neg_x, iy),
                (x, y.neg(modulus)),
                (neg_x, iy.neg(modulus)),
            ];
            let mut as_set = four.to_vec();
            as_set.sort_by(|a, b| {
                fe::Fe::cmp_limbs(a.0.limbs(), b.0.limbs())
                    .then(fe::Fe::cmp_limbs(a.1.limbs(), b.1.limbs()))
            });
            as_set.dedup();
            assert_eq!(as_set.len(), 4, "orbit size 4: -A_j is A_(j+2)");
            for j in 0..4 {
                // Point negation negates the ordinate only: -(x, y) = (x, -y).
                let neg_j = (four[j].0, four[j].1.neg(modulus));
                assert!(
                    four.contains(&neg_j),
                    "the 4-set is closed under negation (alias {j})"
                );
            }
            // (b) the 8-class fold selects the same representative and the
            // same mu alias as the 4-class fold, candidate for candidate.
            let (x4, y4, j4) = canonicalize(&x, &y, &p, &i);
            let (x8, y8, j8) = super::canonicalize8(&x, &y, &p, &i);
            assert_eq!((x4, y4, j4), (x8, y8, j8), "8-class fold == 4-class fold");
        }
    }

    #[test]
    fn canonicalize_picks_lexicographic_min_with_alias() {
        let par = p64();
        let i_sq = fe1(3); // any field element: the alias algebra is formal here
        let x = fe1(100);
        let y = fe1(200);
        let (cx, cy, j) = canonicalize(&x, &y, &par, &i_sq);
        let cands = [
            (x, y),
            (x.neg(par.modulus()), par.mul(&i_sq, &y)),
            (x, y.neg(par.modulus())),
            (x.neg(par.modulus()), par.mul(&i_sq, &y).neg(par.modulus())),
        ];
        let mut best = 0_usize;
        for (idx, cand) in cands.iter().enumerate().skip(1) {
            let prev = &cands[best];
            if xy_less(&cand.0, &cand.1, &prev.0, &prev.1) {
                best = idx;
            }
        }
        assert_eq!(j, best, "alias index of the minimum");
        assert_eq!(cx, cands[best].0);
        assert_eq!(cy, cands[best].1);
    }

    #[test]
    fn canonicalize_is_idempotent() {
        let p = p64();
        let i = fe1(5);
        let x = fe1(0x1234);
        let y = fe1(0x5678);
        let (cx, cy, _) = canonicalize(&x, &y, &p, &i);
        let (ccx, ccy, j2) = canonicalize(&cx, &cy, &p, &i);
        assert_eq!(j2, 0, "the minimum canonicalizes to alias zero");
        assert_eq!(ccx, cx);
        assert_eq!(ccy, cy);
    }

    #[test]
    fn history_detects_periods_and_ignores_longer_cycles() {
        let mut h = History::<1>::new();
        assert_eq!(h.period(), None, "empty ring");
        for v in [7_u64, 9, 9] {
            h.push(v, &fe1(v), &fe1(v + 1), 0, 0);
        }
        assert_eq!(h.period(), Some(1), "trailing pair 9,9");
        h.clear();
        for v in [3_u64, 4, 3, 4] {
            h.push(v, &fe1(v), &fe1(v), 0, 0);
        }
        assert_eq!(h.period(), Some(2));
        h.clear();
        for v in [1_u64, 2, 3, 4, 1, 2, 3, 4] {
            h.push(v, &fe1(v), &fe1(v), 0, 0);
        }
        assert_eq!(h.period(), Some(4));
        h.clear();
        for v in [1_u64, 2, 3, 4, 5, 1, 2, 3, 4, 5] {
            h.push(v, &fe1(v), &fe1(v), 0, 0);
        }
        assert_eq!(h.period(), None, "period 5 exceeds the detector");
    }

    #[test]
    fn history_ring_wraps_and_keeps_the_last_window() {
        let mut h = History::<1>::new();
        for k in 0_u64..30 {
            h.push(k, &fe1(k), &fe1(k), 0, 0);
        }
        assert_eq!(h.len, super::HIST_WINDOW);
        assert_eq!(h.hash_at(0), 29, "newest");
        assert_eq!(
            h.hash_at(super::HIST_WINDOW - 1),
            22,
            "oldest survivor after the wrap"
        );
        // The state ring holds the newest HIST_MAX_PERIOD states.
        let (mx, _, _, _) = h.least_cycle_member(super::HIST_MAX_PERIOD);
        assert_eq!(
            *mx.limbs().first().unwrap_or(&0),
            26,
            "least key of states 26..=29"
        );
    }

    #[test]
    fn least_cycle_member_is_the_lex_min_of_the_block() {
        let mut h = History::<1>::new();
        for x in [50_u64, 10, 99, 50, 10, 99] {
            let hx = x; // hashes equal to x here: distinct, repeating
            h.push(hx, &fe1(x), &fe1(x), x, x);
        }
        assert_eq!(h.period(), Some(3));
        let (mx, _, ma, mb) = h.least_cycle_member(3);
        assert_eq!(*mx.limbs().first().unwrap_or(&0), 10);
        assert_eq!(ma, 10);
        assert_eq!(mb, 10);
    }

    #[test]
    fn hist_hash_is_the_masked_stream_mix() {
        // mix64(0) low 16 bits (the ring width actually used).
        assert_eq!(hist_hash(&fe1(0)), 19_943);
    }

    #[test]
    fn brent_checkpoints_at_powers_of_two_and_fires_on_return() {
        let mut chk = Brent::<1>::new();
        let st = |v: u64| (fe1(v), fe1(v ^ 1), v, v);
        let (x0, y0, a0, b0) = st(1);
        chk.reset(&x0, &y0, a0, b0);
        // First observe re-arms the checkpoint (age 1 == power 1).
        let (x, y, a, bb) = st(9);
        assert!(chk.observe(&x, &y, a, bb).is_none());
        // Walk on; the checkpoint is now state 9 with power 2.
        let (x, y, a, bb) = st(7);
        assert!(chk.observe(&x, &y, a, bb).is_none());
        // Return to the checkpoint before the next power boundary: fires
        // with the least key seen since (7 < 9, and 1 predates it).
        let (x, y, a, bb) = st(9);
        let fired = chk.observe(&x, &y, a, bb).expect("checkpoint return fires");
        assert_eq!(
            *fired.0.limbs().first().unwrap_or(&0),
            7,
            "least key since checkpoint"
        );
    }

    #[test]
    fn brent_power_doubles_and_saturates() {
        let mut b = Brent::<1>::new();
        let st = |v: u64| (fe1(v), fe1(v), v, v);
        let (x, y, a, bb) = st(1);
        b.reset(&x, &y, a, bb);
        for k in 2_u64..70 {
            let (x, y, a, bb) = st(k);
            let _observed = b.observe(&x, &y, a, bb);
        }
        assert!(b.power >= 32, "power kept doubling: {}", b.power);
    }
}
