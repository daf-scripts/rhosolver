//! Fixed-limb prime-field arithmetic for the supported curve classes.
//!
//! Values live in the Montgomery domain (`xR mod p`, `R = 2^(64·LIMBS)`).
//! The operation table and its invariant list live with the
//! implementation modules; the ownership split is deliberately dependency-
//! free (no bignum crate).

pub mod mont;
pub mod repr;

pub use mont::{FeError, MontParams};
pub use repr::{Fe, Fe384, Fe512};

#[cfg(test)]
mod tests;
