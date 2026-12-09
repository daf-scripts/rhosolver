//! Scalar multiplication: signed 4-bit wNAF ladder over mixed additions.
//!
//! The fixed pattern: build the odd-multiple table
//! `{G, 3G, 5G, 7G}` from one lift, recode the scalar into signed wNAF
//! digits (nonzero digits are odd, `|digit| ≤ 8`; at width 4 the zero
//! density is ≈ 1/5), then scan most-significant first with one
//! [`Jac::double`] per digit and one mixed add per nonzero digit. No
//! general addition ever runs on the ladder — the tests assert that through
//! the operation counters.
//!
//! Scalars are **little-endian `u64` limb slices**, matching `fe`'s limb
//! order; the recoder works on a scratch copy, so the caller's slice is
//! never touched. `k = 0` yields the point at infinity, `k = 1` the point
//! itself.

use fe::MontParams;

use crate::point::Affine;
use crate::point::Jac;

/// Width of the signed window (wNAF `w = 4`): nonzero digits run over the
/// odd values `±1, ±3, ±5, 7`, so the precomputed table has four entries.
const WIDTH_SHIFTS: u32 = 3; // 2^(w-1) = 8, w = 4

/// One recoded wNAF digit. `nonzero == false` is the zero digit (the
/// ladder only doubles); otherwise `idx` addresses the odd-multiple table
/// and `neg` signs it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct Digit {
    /// Table index `0..=3` for nonzero digits.
    idx: usize,
    /// True when the table entry enters negated.
    neg: bool,
    /// False encodes the zero digit.
    nonzero: bool,
}

/// Recodes `k` (consumed as a scratch little-endian limb vector) into wNAF
/// digits, most-significant last.
fn wnaf_recoding(mut w: Vec<u64>) -> Vec<Digit> {
    while matches!(w.last(), Some(&0)) {
        let _ = w.pop();
    }
    let mut digits = Vec::new();
    while w.iter().any(|&limb| limb != 0) {
        let low = w.first().copied().unwrap_or(0);
        if low & 1 == 1 {
            // Signed representative of the low nibble: magnitudes ≥ 2^(w−1)
            // flip into the negative half-window. The subtract is exact on
            // the low limb (`mag ≤ low` holds for both branches), so no
            // borrow can propagate.
            let raw = low & 0xF;
            let (mag, neg) = if raw >= 1 << WIDTH_SHIFTS {
                (16 - raw, true)
            } else {
                (raw, false)
            };
            apply_digit(&mut w, mag, neg);
            // `mag` is always an odd value below `2^(w-1)`; the position in
            // the odd table is its signed index.
            let idx = [1_u64, 3, 5, 7]
                .into_iter()
                .position(|m| m == mag)
                .unwrap_or(3);
            digits.push(Digit {
                idx,
                neg,
                nonzero: true,
            });
        } else {
            digits.push(Digit {
                idx: 0,
                neg: false,
                nonzero: false,
            });
        }
        shift_right_one(&mut w);
    }
    digits
}

/// Applies the signed digit to the scratch scalar: negative digits add the
/// magnitude (with carry propagation into a new top limb when the scratch
/// overflows), positive digits subtract it. The subtract case cannot
/// borrow: `mag ≤ limb 0` holds because `mag` is bounded by the low nibble
/// of `limb 0` in both branches of the signed-digit mapping.
fn apply_digit(w: &mut Vec<u64>, mag: u64, neg: bool) {
    if neg {
        let mut carry = false;
        for (i, limb) in w.iter_mut().enumerate() {
            let rhs = if i == 0 { mag } else { 0 };
            let (s, c) = limb.carrying_add(rhs, carry);
            *limb = s;
            carry = c;
        }
        if carry {
            w.push(1);
        }
    } else if let Some(first) = w.first_mut() {
        *first -= mag;
    }
}

/// One-bit right shift of a little-endian limb scratch vector.
fn shift_right_one(w: &mut [u64]) {
    let mut carry = 0_u64;
    for limb in w.iter_mut().rev() {
        let next = *limb & 1;
        *limb = (*limb >> 1) | (carry << 63);
        carry = next;
    }
}

/// The odd multiples `{G, 3G, 5G, 7G}`, built from one lift with a doubling
/// chain and three mixed adds; converted back to affine for the ladder with
/// one shared inversion. A multiple that is the identity (`G` of order 3,
/// 5 or 7) stays `None`: the affine form has no identity, and the zero
/// pair is a real point on `b = 0` curves.
#[must_use]
fn build_table_a<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> [Option<Affine<LIMBS>>; 4] {
    let j1 = Jac::from_affine(g, p);
    let j2 = j1.double_z1_a(a, p);
    let mut j3 = j2;
    j3.mixed_add_a(g, a, p); // 3G
    let mut j5 = j2.double_a(a, p);
    j5.mixed_add_a(g, a, p); // 5G
    let mut j7 = j3.double_a(a, p);
    j7.mixed_add_a(g, a, p); // 7G
    let odd = [j3, j5, j7];
    if odd.iter().any(Jac::is_zero) {
        // A zero would poison the shared inversion; convert one by one.
        let [e3, e5, e7] = odd.map(|j| (!j.is_zero()).then(|| j.to_affine(p)));
        return [Some(*g), e3, e5, e7];
    }
    let [i3, i5, i7] = p.batch_inverse(&[j3.z, j5.z, j7.z]);
    let lift = |j: &Jac<LIMBS>, z_inv: &fe::Fe<LIMBS>| {
        let z_inv2 = p.sqr(*z_inv);
        Some(Affine {
            x: p.mul(&j.x, &z_inv2),
            y: p.mul(&j.y, &p.mul(&z_inv2, z_inv)),
        })
    };
    [Some(*g), lift(&j3, &i3), lift(&j5, &i5), lift(&j7, &i7)]
}

/// The ladder scan shared by the a = 1 and general-a entries.
fn ladder<const LIMBS: usize>(
    table: &[Option<Affine<LIMBS>>; 4],
    digits: &[Digit],
    a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> Jac<LIMBS> {
    let mut acc = Jac::zero();
    for digit in digits.iter().rev() {
        acc = acc.double_a(a, p);
        if digit.nonzero {
            // An identity entry adds nothing.
            let Some(Some(pt)) = table.get(digit.idx) else {
                continue;
            };
            if digit.neg {
                let flipped = Affine {
                    x: pt.x,
                    y: pt.y.neg(p.modulus()),
                };
                acc.mixed_add_a(&flipped, a, p);
            } else {
                acc.mixed_add_a(pt, a, p);
            }
        }
    }
    acc
}

/// Scalar multiplication of the affine point `g` by the little-endian limb
/// scalar `k`: signed 4-bit wNAF, mixed adds, Jacobian accumulator. The
/// a = 1 entry (the mainline curve class); [`scalar_mul_a`] generalizes.
///
/// Returns the raw Jacobian result; [`mul_affine`] folds in the final
/// affine conversion. `k = 0` gives the point at infinity, `k = 1` the
/// lift of `g`.
#[must_use]
pub fn scalar_mul<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    p: &MontParams<LIMBS>,
) -> Jac<LIMBS> {
    scalar_mul_a(g, k, &fe::Fe::<LIMBS>::from_limbs(p.one_plain()), p)
}

/// [`scalar_mul`] with an explicit curve coefficient `a` — the general
/// Weierstrass entry. The a = 1
/// call degenerates to the identical ladder; prefer [`scalar_mul`] there.
#[must_use]
pub fn scalar_mul_a<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> Jac<LIMBS> {
    let table = build_table_a(g, a, p);
    let digits = wnaf_recoding(k.to_vec());
    ladder(&table, &digits, a, p)
}

/// Scalar multiplication with the final affine conversion folded in — the
/// table-build / `kG = K` verification entry.
#[must_use]
pub fn mul_affine<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    p: &MontParams<LIMBS>,
) -> Affine<LIMBS> {
    scalar_mul(g, k, p).to_affine(p)
}

/// Whether `k * g` is the affine point `target`, decided projectively (no
/// inversion). False when `k * g` is the identity: an affine point is never
/// the identity, even the zero pair.
#[must_use]
pub fn mul_equals_a<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    a: &fe::Fe<LIMBS>,
    target: &Affine<LIMBS>,
    p: &MontParams<LIMBS>,
) -> bool {
    scalar_mul_a(g, k, a, p).equals_affine(target, p)
}

/// [`mul_affine`] with the general-a coefficient (see [`scalar_mul_a`]).
#[must_use]
pub fn mul_affine_a<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    a: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> Affine<LIMBS> {
    scalar_mul_a(g, k, a, p).to_affine(p)
}
