//! The group law: a=1-specialized Jacobian doubling, mixed and full
//! addition, with the operation counters used by the formula-count
//! audit.
//!
//! Formula costs, counted in [`OpCounts`] and asserted exactly by the
//! tests. Every "squaring" below is issued as a multiplication
//! (`mul(x, x)`): on the corpus field, `fe`'s dedicated squaring kernel
//! measures ~2.4× a multiplication (see `examples/bench_add.rs`), so the
//! formulas keep the multiplication count low and pay no squarings at
//! all. The resulting shapes:
//!
//! | Op          | mul | sqr | notes                                      |
//! |-------------|-----|-----|--------------------------------------------|
//! | `double`    | 9   | 0   | `a·Z⁴ = Z⁴` — the structural-a=1 saving    |
//! | `double_z1_a` | 6 | 0   | walk-start/escape shape, `Z1 = 1`          |
//! | `mixed_add` | 11  | 0   | Jacobian ⊕ affine                          |
//! | `full_add`  | 16  | 0   | general Jacobian ⊕ Jacobian fallback       |
//!
//! Field adds/subtracts are counted too (`add` / `sub`); the mul/sqr
//! figures are the audited contract. The `H = 0` coincidence branches fall
//! through to `double`, so their counts are the doubling counts.
//!
//! Counter persistence ([`op_counts`] / [`reset_op_counts`], the
//! thread-local cell) exists only in builds with `debug_assertions` or
//! `cfg(test)`; in a plain release build the per-call tallies are
//! never read and optimize to nothing, leaving the hot path untouched.

use fe::MontParams;

use crate::point::Affine;
use crate::point::Jac;

/// Per-call field-operation tallies for the point formulas.
///
/// The accumulating snapshot API ([`op_counts`] / [`reset_op_counts`])
/// exists only in `debug_assertions` / `test` builds; this type itself is
/// always present as the bookkeeping operand of the formula internals.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct OpCounts {
    /// Field multiplications issued by the point formulas.
    pub mul: u64,
    /// Field squarings issued by the point formulas.
    pub sqr: u64,
    /// Field additions (mod `p`) issued by the point formulas.
    pub add: u64,
    /// Field subtractions (mod `p`) issued by the point formulas.
    pub sub: u64,
}

#[cfg(any(test, debug_assertions))]
mod persistence {
    use core::cell::Cell;

    use super::OpCounts;

    thread_local! {
        pub(super) static COUNTS: Cell<OpCounts> = const {
            Cell::new(OpCounts {
                mul: 0,
                sqr: 0,
                add: 0,
                sub: 0,
            })
        };
    }

    /// Commits one formula's local counts into the thread-local total.
    pub(super) fn commit(c: &OpCounts) {
        COUNTS.with(|t| {
            let mut acc = t.get();
            acc.mul += c.mul;
            acc.sqr += c.sqr;
            acc.add += c.add;
            acc.sub += c.sub;
            t.set(acc);
        });
    }
}

#[cfg(any(test, debug_assertions))]
use persistence::commit;

#[cfg(not(any(test, debug_assertions)))]
fn commit(_c: &OpCounts) {}

/// Snapshot of the operation counters accumulated on the calling thread.
#[cfg(any(test, debug_assertions))]
#[must_use]
pub fn op_counts() -> OpCounts {
    persistence::COUNTS.with(core::cell::Cell::get)
}

/// Zeroes the operation counters accumulated on the calling thread. A
/// no-op in release builds.
#[cfg(any(test, debug_assertions))]
pub fn reset_op_counts() {
    persistence::COUNTS.with(|t| t.set(OpCounts::default()));
}

#[must_use]
fn fmul<const L: usize>(
    p: &MontParams<L>,
    a: &fe::Fe<L>,
    b: &fe::Fe<L>,
    c: &mut OpCounts,
) -> fe::Fe<L> {
    c.mul += 1;
    p.mul(a, b)
}

/// A squaring issued through the multiplication kernel: `fe`'s dedicated
/// `sqr` measures ~2.4× a `mul` on the corpus field (see
/// `examples/bench_add.rs`), so every formula square pays one mul.
#[must_use]
fn fsqr_as_mul<const L: usize>(p: &MontParams<L>, a: &fe::Fe<L>, c: &mut OpCounts) -> fe::Fe<L> {
    c.mul += 1;
    p.mul(a, a)
}

#[must_use]
fn fadd<const L: usize>(
    a: &fe::Fe<L>,
    b: &fe::Fe<L>,
    p: &MontParams<L>,
    c: &mut OpCounts,
) -> fe::Fe<L> {
    c.add += 1;
    a.add(b, p.modulus())
}

#[must_use]
fn fsub<const L: usize>(
    a: &fe::Fe<L>,
    b: &fe::Fe<L>,
    p: &MontParams<L>,
    c: &mut OpCounts,
) -> fe::Fe<L> {
    c.sub += 1;
    a.sub(b, p.modulus())
}

impl<const LIMBS: usize> Jac<LIMBS> {
    /// Jacobian doubling, a=1-specialized: exactly **9 mul** (no squarings;
    /// see the module header). The generic formula needs `a·Z⁴` as a fourth
    /// multiply; here the coefficient is the structural unit and
    /// `M = 3X² + Z⁴` folds it away. Doubling infinity returns infinity;
    /// doubling a point with `y = 0` (2-torsion) yields `z = 0` — the
    /// identity, structurally.
    #[must_use]
    pub fn double(&self, p: &MontParams<LIMBS>) -> Self {
        let mut c = OpCounts::default();
        let out = self.double_counted(p, &mut c);
        commit(&c);
        out
    }

    fn double_counted(&self, p: &MontParams<LIMBS>, c: &mut OpCounts) -> Self {
        self.double_a_counted(&fe::Fe::<LIMBS>::from_limbs(p.one_plain()), p, c)
    }

    /// Jacobian doubling with an explicit curve coefficient `a`: the
    /// general-a fallback (10 mul; the extra mul is `a·Z⁴`). When `a` is the
    /// plain one the [`Jac::double`] 9-mul path runs instead — the branch is
    /// data, not structure, and lives off the walk hot loop (doubling happens
    /// in scalar mul and the escape action only).
    #[must_use]
    pub fn double_a(&self, a: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>) -> Self {
        let mut c = OpCounts::default();
        let out = self.double_a_counted(a, p, &mut c);
        commit(&c);
        out
    }

    fn double_a_counted(&self, a: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>, c: &mut OpCounts) -> Self {
        if self.is_zero() {
            return *self;
        }
        let xx = fsqr_as_mul(p, &self.x, c); // X1^2
        let yy = fsqr_as_mul(p, &self.y, c); // Y1^2
        let yyyy = fsqr_as_mul(p, &yy, c); // Y1^4
        let zz = fsqr_as_mul(p, &self.z, c); // Z1^2
        let zzzz = fsqr_as_mul(p, &zz, c); // Z1^4
        // a*Z1^4: the structural unit folds the multiply away on the a = 1
        // class; general a pays one mul here.
        let a_z4 = if *a == fe::Fe::<LIMBS>::from_limbs(p.one_plain()) {
            zzzz
        } else {
            fmul(p, a, &zzzz, c)
        };
        let xty = fmul(p, &self.x, &yy, c);
        let w4 = fadd(&xty, &xty, p, c);
        let w4 = fadd(&w4, &w4, p, c); // W = 4 X1 Y1^2
        let m3 = fadd(&fadd(&xx, &xx, p, c), &xx, p, c); // 3 X1^2
        let m3 = fadd(&m3, &a_z4, p, c); // M = 3 X1^2 + a Z1^4
        let m3sq = fsqr_as_mul(p, &m3, c);
        let x3 = fsub(&fsub(&m3sq, &w4, p, c), &w4, p, c); // X3 = M^2 - 2 W
        let y8 = {
            let y2 = fadd(&yyyy, &yyyy, p, c);
            let y4 = fadd(&y2, &y2, p, c);
            fadd(&y4, &y4, p, c)
        }; // 8 Y1^4
        let y3 = fsub(&fmul(p, &m3, &fsub(&w4, &x3, p, c), c), &y8, p, c);
        let z3 = {
            let tz = fmul(p, &self.y, &self.z, c);
            fadd(&tz, &tz, p, c)
        }; // Z3 = 2 Y1 Z1
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Jacobian doubling with `Z1` the Montgomery unit — the shape of a
    /// freshly lifted affine point ([`Jac::from_affine`]): exactly **6 mul**.
    ///
    /// `Z1⁴` is the unit, so `M = 3X1² + a` needs no multiplication for any
    /// `a` (the coefficient enters as an addition), and `Z3 = 2Y1`. The
    /// walk-start table build and the escape doubling own this shape; the
    /// ladder scan never qualifies (its accumulator generalizes after the
    /// first mixed add).
    #[must_use]
    pub fn double_z1_a(&self, a: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>) -> Self {
        debug_assert_eq!(
            self.z,
            p.r1(),
            "double_z1_a premise: Z1 is the Montgomery unit"
        );
        let mut c = OpCounts::default();
        let out = self.double_z1_a_counted(a, p, &mut c);
        commit(&c);
        out
    }

    fn double_z1_a_counted(
        &self,
        a: &fe::Fe<LIMBS>,
        p: &MontParams<LIMBS>,
        c: &mut OpCounts,
    ) -> Self {
        if self.is_zero() {
            return *self;
        }
        let xx = fsqr_as_mul(p, &self.x, c); // X1^2
        let yy = fsqr_as_mul(p, &self.y, c); // Y1^2
        let yyyy = fsqr_as_mul(p, &yy, c); // Y1^4
        let xty = fmul(p, &self.x, &yy, c);
        let w4 = fadd(&xty, &xty, p, c);
        let w4 = fadd(&w4, &w4, p, c); // W = 4 X1 Y1^2
        let m3 = fadd(&fadd(&xx, &xx, p, c), &xx, p, c); // 3 X1^2
        let m3 = fadd(&m3, a, p, c); // M = 3 X1^2 + a (Z1^4 is the unit)
        let m3sq = fsqr_as_mul(p, &m3, c);
        let x3 = fsub(&fsub(&m3sq, &w4, p, c), &w4, p, c); // X3 = M^2 - 2 W
        let y8 = {
            let y2 = fadd(&yyyy, &yyyy, p, c);
            let y4 = fadd(&y2, &y2, p, c);
            fadd(&y4, &y4, p, c)
        }; // 8 Y1^4
        let y3 = fsub(&fmul(p, &m3, &fsub(&w4, &x3, p, c), c), &y8, p, c);
        let z3 = fadd(&self.y, &self.y, p, c); // Z3 = 2 Y1 (Z1 is the unit)
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Jacobian ⊕ affine in place: exactly **11 mul** (no squarings; see
    /// the module header). Handles the infinity accumulator (`z = 0` adopts the
    /// affine point) and the coincident/inverse cases (`H = 0`) by doubling
    /// or the identity. The affine operand has no infinity representation.
    pub fn mixed_add(&mut self, aff: &Affine<LIMBS>, p: &MontParams<LIMBS>) {
        self.mixed_add_a(aff, &fe::Fe::<LIMBS>::from_limbs(p.one_plain()), p);
    }

    /// [`Jac::mixed_add`] with the curve coefficient `a` (Montgomery
    /// image): the coincident case is a doubling, and doubling depends on
    /// `a`.
    pub fn mixed_add_a(&mut self, aff: &Affine<LIMBS>, a: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>) {
        let mut c = OpCounts::default();
        let out = self.mixed_counted(aff, a, p, &mut c);
        *self = out;
        commit(&c);
    }

    fn mixed_counted(
        &self,
        aff: &Affine<LIMBS>,
        a: &fe::Fe<LIMBS>,
        p: &MontParams<LIMBS>,
        c: &mut OpCounts,
    ) -> Self {
        if self.is_zero() {
            return Self::from_affine(aff, p);
        }
        let zz = fsqr_as_mul(p, &self.z, c); // Z1^2
        let u2 = fmul(p, &aff.x, &zz, c); // X2 Z1^2
        let t3 = fmul(p, &self.z, &zz, c); // Z1^3
        let s2 = fmul(p, &aff.y, &t3, c); // Y2 Z1^3
        let dh = fsub(&u2, &self.x, p, c);
        let ds = fsub(&s2, &self.y, p, c);
        let twos = fadd(&ds, &ds, p, c);
        if dh.is_zero() {
            // Coincident points double; inverse points annihilate.
            return if twos.is_zero() {
                self.double_a_counted(a, p, c)
            } else {
                Self::zero()
            };
        }
        let hh = {
            let dh2 = fadd(&dh, &dh, p, c);
            fsqr_as_mul(p, &dh2, c)
        }; // (2H)^2 = 4 H^2
        let hhh = fmul(p, &dh, &hh, c); // 4 H^3
        let v4 = fmul(p, &self.x, &hh, c); // X1 (2H)^2
        let twosq = fsqr_as_mul(p, &twos, c);
        let x3 = fsub(&fsub(&fsub(&twosq, &hhh, p, c), &v4, p, c), &v4, p, c);
        let yj = fmul(p, &self.y, &hhh, c);
        let y2j = fadd(&yj, &yj, p, c);
        let y3 = fsub(&fmul(p, &twos, &fsub(&v4, &x3, p, c), c), &y2j, p, c);
        let zh = fmul(p, &self.z, &dh, c);
        let z3 = fadd(&zh, &zh, p, c);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// General Jacobian ⊕ Jacobian: exactly **16 mul** (no squarings; see
    /// the module header). The fallback for operand pairs mixed addition cannot
    /// specialize; handles either operand at infinity and both `H = 0`
    /// coincidences.
    #[must_use]
    pub fn full_add(&self, rhs: &Self, p: &MontParams<LIMBS>) -> Self {
        self.full_add_a(rhs, &fe::Fe::<LIMBS>::from_limbs(p.one_plain()), p)
    }

    /// [`Jac::full_add`] with the curve coefficient `a` (Montgomery image):
    /// the coincident case is a doubling, and doubling depends on `a`.
    #[must_use]
    pub fn full_add_a(&self, rhs: &Self, a: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>) -> Self {
        let mut c = OpCounts::default();
        let out = self.full_counted(rhs, a, p, &mut c);
        commit(&c);
        out
    }

    fn full_counted(
        &self,
        rhs: &Self,
        a: &fe::Fe<LIMBS>,
        p: &MontParams<LIMBS>,
        c: &mut OpCounts,
    ) -> Self {
        if self.is_zero() {
            return *rhs;
        }
        if rhs.is_zero() {
            return *self;
        }
        let zz1 = fsqr_as_mul(p, &self.z, c);
        let zz2 = fsqr_as_mul(p, &rhs.z, c);
        let u1 = fmul(p, &self.x, &zz2, c); // X1 Z2^2
        let u2 = fmul(p, &rhs.x, &zz1, c); // X2 Z1^2
        let t1 = fmul(p, &rhs.z, &zz2, c); // Z2^3
        let s1 = fmul(p, &self.y, &t1, c); // Y1 Z2^3
        let t2 = fmul(p, &self.z, &zz1, c); // Z1^3
        let s2 = fmul(p, &rhs.y, &t2, c); // Y2 Z1^3
        let dh = fsub(&u2, &u1, p, c);
        let ds = fsub(&s2, &s1, p, c);
        let twos = fadd(&ds, &ds, p, c);
        if dh.is_zero() {
            return if twos.is_zero() {
                self.double_a_counted(a, p, c)
            } else {
                Self::zero()
            };
        }
        let hh = {
            let dh2 = fadd(&dh, &dh, p, c);
            fsqr_as_mul(p, &dh2, c)
        }; // (2H)^2 = 4 H^2
        let hhh = fmul(p, &dh, &hh, c);
        let v4 = fmul(p, &u1, &hh, c);
        let twosq = fsqr_as_mul(p, &twos, c);
        let x3 = fsub(&fsub(&fsub(&twosq, &hhh, p, c), &v4, p, c), &v4, p, c);
        let s1j = fmul(p, &s1, &hhh, c);
        let s1j2 = fadd(&s1j, &s1j, p, c);
        let y3 = fsub(&fmul(p, &twos, &fsub(&v4, &x3, p, c), c), &s1j2, p, c);
        let z12 = fmul(p, &self.z, &rhs.z, c);
        let zh = fmul(p, &z12, &dh, c);
        let z3 = fadd(&zh, &zh, p, c);
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }
}
