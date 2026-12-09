//! Point types: affine and Jacobian representations and conversions.
//!
//! Both representations are `Copy` value types over [`fe::Fe`] limbs; all
//! coordinates live in the Montgomery domain (crate root docs). Infinity is
//! `z == 0` on [`Jac`] only — [`Affine`] has no infinity value.

use fe::MontParams;

/// A point in affine coordinates `(x, y)`, Montgomery domain.
///
/// No infinity value exists in this representation;
/// the group identity is [`Jac::zero()`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Affine<const LIMBS: usize> {
    /// Affine x coordinate, Montgomery residue.
    pub x: fe::Fe<LIMBS>,
    /// Affine y coordinate, Montgomery residue.
    pub y: fe::Fe<LIMBS>,
}

impl<const LIMBS: usize> Affine<LIMBS> {
    /// The affine point `(0, 0)` — a real curve point when `b = 0` (the
    /// 2-torsion point), never a stand-in for infinity at the type level.
    #[must_use]
    pub fn origin() -> Self {
        Self {
            x: fe::Fe::from_limbs([0_u64; LIMBS]),
            y: fe::Fe::from_limbs([0_u64; LIMBS]),
        }
    }

    /// The membership check: `y² = x³ + a·x + b` with `a` and `b` as
    /// Montgomery values (`a` is the Montgomery unit for the structural
    /// a=1 curves; passing it keeps the check honest for any input).
    ///
    /// Two field multiplies and one squaring; validation-path only.
    #[must_use]
    pub fn on_curve(&self, a: &fe::Fe<LIMBS>, b: &fe::Fe<LIMBS>, p: &MontParams<LIMBS>) -> bool {
        let lhs = p.sqr(self.y);
        let xx = p.mul(&self.x, &self.x);
        let x3 = p.mul(&xx, &self.x);
        let ax = p.mul(a, &self.x);
        let rhs = x3.add(&ax, p.modulus()).add(b, p.modulus());
        lhs == rhs
    }
}

/// A point in Jacobian coordinates `(x : y : z)` with `x = X/Z²`,
/// `y = Y/Z³`; `z == 0` is the point at infinity (the crate-wide identity
/// convention, matching the reference oracle for cross-checks).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Jac<const LIMBS: usize> {
    /// Jacobian X coordinate, Montgomery residue (meaningless when `z = 0`).
    pub x: fe::Fe<LIMBS>,
    /// Jacobian Y coordinate, Montgomery residue (meaningless when `z = 0`).
    pub y: fe::Fe<LIMBS>,
    /// Jacobian Z coordinate; zero encodes the point at infinity.
    pub z: fe::Fe<LIMBS>,
}

/// The engine-facing alias for [`Jac`];
/// the walk code speaks of `Point`s, the formulas of `Jac`.
pub type Point<const LIMBS: usize> = Jac<LIMBS>;

impl<const LIMBS: usize> Jac<LIMBS> {
    /// The point at infinity: `(0 : 0 : 0)` — every coordinate zero.
    #[must_use]
    pub fn zero() -> Self {
        Self {
            x: fe::Fe::from_limbs([0_u64; LIMBS]),
            y: fe::Fe::from_limbs([0_u64; LIMBS]),
            z: fe::Fe::from_limbs([0_u64; LIMBS]),
        }
    }

    /// True when `self` is the point at infinity (`z == 0`).
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.z.is_zero()
    }

    /// Lifts an affine point into the Jacobian domain with `z` set to the
    /// Montgomery unit. The affine representation has no infinity, so this
    /// is total.
    #[must_use]
    pub fn from_affine(a: &Affine<LIMBS>, p: &MontParams<LIMBS>) -> Self {
        Self {
            x: a.x,
            y: a.y,
            z: p.r1(),
        }
    }

    /// Whether `self` is the affine point `aff`, compared without an
    /// inversion (`X == x Z^2` and `Y == y Z^3`). The identity equals no
    /// affine point: the affine form has no identity, and the zero pair
    /// that [`Self::to_affine`] returns for it is a real point on `b = 0`
    /// curves.
    #[must_use]
    pub fn equals_affine(&self, aff: &Affine<LIMBS>, p: &MontParams<LIMBS>) -> bool {
        if self.is_zero() {
            return false;
        }
        let zz = p.sqr(self.z);
        p.mul(&aff.x, &zz) == self.x && p.mul(&aff.y, &p.mul(&zz, &self.z)) == self.y
    }

    /// Single-point conversion via one field inversion (setup path; batch
    /// callers owe [`Jac::to_affine_batch`]).
    ///
    /// The infinity convention for conversions: a `z = 0` input yields the
    /// zero coordinate pair (fe's inverse of zero is zero), which callers
    /// distinguish via [`Jac::is_zero`] before converting when it matters.
    #[must_use]
    pub fn to_affine(self, p: &MontParams<LIMBS>) -> Affine<LIMBS> {
        let z_inv = p.inv(&self.z);
        let z_inv2 = p.sqr(z_inv); // 1 / Z^2
        let z_inv3 = p.mul(&z_inv2, &z_inv); // 1 / Z^3
        Affine {
            x: p.mul(&self.x, &z_inv2),
            y: p.mul(&self.y, &z_inv3),
        }
    }

    /// Batched affine conversion: one inversion per `BLOCK` points via
    /// `fe`'s Montgomery trick, amortizing to a few multiplies per point
    /// instead of one full inversion. `z = 0` entries convert to the zero
    /// coordinate pair (see [`Self::to_affine`]); they are excluded from
    /// the batch products so a zero never poisons its block.
    ///
    /// Table-build / DP-flush path only — allocation here is setup cost.
    #[must_use]
    pub fn to_affine_batch(pts: &[Self], p: &MontParams<LIMBS>) -> Vec<Affine<LIMBS>> {
        let mut out = Vec::with_capacity(pts.len());
        for chunk in pts.chunks(BLOCK) {
            // Padded workspace: the Montgomery unit is the multiplicative
            // identity, so pad slots never disturb the real inverses.
            let mut zs = [p.r1(); BLOCK];
            let mut n = 0_usize;
            for j in chunk {
                if !j.z.is_zero() {
                    if let Some(slot) = zs.get_mut(n) {
                        *slot = j.z;
                    }
                    n += 1;
                }
            }
            let inv = p.batch_inverse(&zs);
            let mut invs = inv.iter().copied();
            let one = p.r1();
            let zero = fe::Fe::<LIMBS>::from_limbs([0_u64; LIMBS]);
            for j in chunk {
                if j.z.is_zero() {
                    out.push(Affine { x: zero, y: zero });
                } else {
                    let z_inv = invs.next().unwrap_or(one);
                    let z_inv2 = p.sqr(z_inv);
                    let z_inv3 = p.mul(&z_inv2, &z_inv);
                    out.push(Affine {
                        x: p.mul(&j.x, &z_inv2),
                        y: p.mul(&j.y, &z_inv3),
                    });
                }
            }
        }
        out
    }
}

/// Batch width for [`Jac::to_affine_batch`] — one field inversion per
/// block of 16 points (16 × 48 B = 768 B of stack for the 384-bit field,
/// comfortably inside `fe`'s documented N ≤ 64 batch envelope).
const BLOCK: usize = 16;
