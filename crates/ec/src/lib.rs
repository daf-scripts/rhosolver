//! The curve layer: group law on `y² = x³ + x`.
//!
//! # Domain convention (crate-wide)
//!
//! Every coordinate stored in [`Affine`] / [`Jac`] — and every `Fe` value
//! passed to or returned from this crate — is a **Montgomery residue**
//! (`xR mod p`) under the [`fe::MontParams`] it is used with. This matches
//! the closure of `fe`'s `mul`/`sqr` and lets the whole walk pipeline stay
//! in one domain end to end; only the problem layer's decimal boundary converts.
//!
//! # Curve shape
//!
//! `a = 1` is *structural*: the doubling formula is specialized for it
//! (the `a·Z⁴` multiply vanishes — the one-mul saving is the entire reason
//! `a` is structural). The `b` coefficient is carried as an ordinary field
//! value and appears only in [`Affine::on_curve`]. `(0, 0)` is a valid
//! 2-torsion point when `b = 0` and is never confused with infinity:
//! infinity exists only as `z == 0` on [`Jac`]; affine points have no
//! infinity representation in storage.
//!
//! # Scalars
//!
//! Scalar arguments are little-endian `u64` limb slices, matching `fe`'s
//! limb order. `scalar_mul` is the signed 4-bit wNAF ladder (table build +
//! mixed adds); `k = 0` yields the point at infinity, `k = 1` the generator.
//!
//! # Operation counting (debug builds)
//!
//! [`OpCounts`], [`op_counts`] and [`reset_op_counts`] exist only in
//! builds with `debug_assertions` or `test` (the M2 formula-count audit);
//! they compile away entirely from the release hot path.

pub mod mul;
pub mod ops;
pub mod point;

#[cfg(test)]
mod tests;

pub use mul::{mul_affine, mul_affine_a, mul_equals_a, scalar_mul, scalar_mul_a};
pub use ops::OpCounts;
#[cfg(any(test, debug_assertions))]
pub use ops::{op_counts, reset_op_counts};
pub use point::{Affine, Jac, Point};
