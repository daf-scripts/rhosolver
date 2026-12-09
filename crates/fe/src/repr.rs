//! The field-element type: a fixed-limb little-endian residue wrapper.
//!
//! Limb counts used in production are 6 (384-bit primes) and 8 (512-bit);
//! the generic code admits any `LIMBS ≥ 1` so smaller curves
//! run in the same paths with narrower arrays.
//!
//! All arithmetic invariant: operands are residues `< p` (constructor-enforced,
//! see [`crate::mont::MontParams`]); every carry chain is explicit
//! (`carrying_add`/`borrowing_sub`), never wrapping-by-luck.

/// A residue modulo an odd prime, `LIMBS` 64-bit limbs, least-significant
/// first. Interpretation (plain vs Montgomery domain) is a property of the
/// [`crate::mont::MontParams`] context an operation is invoked with, not of the
/// value.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Fe<const LIMBS: usize> {
    /// Limbs, least-significant first.
    limbs: [u64; LIMBS],
}

impl<const LIMBS: usize> Fe<LIMBS> {
    /// Wraps raw limbs without validation; the caller upholds the `< p`
    /// invariant (crate-internal construction path).
    #[must_use]
    pub const fn from_limbs(limbs: [u64; LIMBS]) -> Self {
        Self { limbs }
    }

    /// The limbs, least-significant first.
    #[must_use]
    pub const fn limbs(&self) -> &[u64; LIMBS] {
        &self.limbs
    }

    /// Consuming limb accessor for internal plumbing (`into` variant of
    /// [`Self::limbs`]).
    #[must_use]
    pub const fn limbs_owned(self) -> [u64; LIMBS] {
        self.limbs
    }

    /// The least-significant limb (the plain-mode walk index reads this).
    #[must_use]
    pub const fn low(&self) -> u64 {
        self.limbs[0]
    }

    /// True when the value is the zero residue.
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs.iter().all(|&w| w == 0)
    }

    /// True when the value is the plain-domain unit (limbs of `1`).
    ///
    /// Plain domain only: the Montgomery image of the unit is `R mod p`,
    /// compared as `value == params.r1()` instead.
    #[must_use]
    pub fn is_one(&self) -> bool {
        self.limbs()[0] == 1 && self.limbs()[1..].iter().all(|w| *w == 0)
    }

    /// Addition `self + rhs mod p` (single conditional subtract; the sum of
    /// two residues is `< 2p`).
    #[must_use]
    pub fn add(&self, rhs: &Self, p: &[u64; LIMBS]) -> Self {
        let mut sum = [0_u64; LIMBS];
        let mut carry = false;
        for ((out, a), b) in sum.iter_mut().zip(self.limbs.iter()).zip(rhs.limbs.iter()) {
            let (s, c) = a.carrying_add(*b, carry);
            *out = s;
            carry = c;
        }
        if carry {
            // Wrapped: `sum < p` and `sum + (2^(64L) − p) == true sum − p`.
            Self::add_p_minus_two_limb(&mut sum, p);
        } else if Self::cmp_limbs(&sum, p) != core::cmp::Ordering::Less {
            Self::sub_limbs_in_place(&mut sum, p);
        }
        Self { limbs: sum }
    }

    /// Subtraction `self − rhs mod p` (single conditional add; the difference
    /// of two residues is `> −p`).
    #[must_use]
    pub fn sub(&self, rhs: &Self, p: &[u64; LIMBS]) -> Self {
        let mut diff = [0_u64; LIMBS];
        let mut borrow = false;
        for ((out, a), b) in diff.iter_mut().zip(self.limbs.iter()).zip(rhs.limbs.iter()) {
            let (d, c) = a.borrowing_sub(*b, borrow);
            *out = d;
            borrow = c;
        }
        if borrow {
            // true value = diff − 2^(64L) + p; adding p wraps exactly once
            // because the true result is < p (diff + p ≥ 2^(64L) always).
            let mut carry = false;
            for (out, m) in diff.iter_mut().zip(p.iter()) {
                let (s, k) = out.carrying_add(*m, carry);
                *out = s;
                carry = k;
            }
        }
        Self { limbs: diff }
    }

    /// Negation `p − self mod p`; zero maps to zero.
    #[must_use]
    pub fn neg(&self, p: &[u64; LIMBS]) -> Self {
        if self.is_zero() {
            *self
        } else {
            Self::sub_limbs(p, &self.limbs)
        }
    }

    /// `2^(64·LIMBS) − p`, the add-back constant for wrapped carries and
    /// underflow borrows (both fold as a single no-carry add, see the
    /// invariant notes in module docs).
    fn p_complement(p: &[u64; LIMBS]) -> [u64; LIMBS] {
        // two's complement: 2^(64L) - p (initial borrow false on the 0 - p)
        let mut comp = [0_u64; LIMBS];
        let mut borrow = false;
        for (out, m) in comp.iter_mut().zip(p.iter()) {
            let (d, c) = 0_u64.borrowing_sub(*m, borrow);
            *out = d;
            borrow = c;
        }
        comp
    }

    fn add_p_minus_two_limb(limbs: &mut [u64; LIMBS], p: &[u64; LIMBS]) {
        let comp = Self::p_complement(p);
        let mut carry = false;
        for (out, c) in limbs.iter_mut().zip(comp.iter()) {
            let (s, k) = out.carrying_add(*c, carry);
            *out = s;
            carry = k;
        }
        let _ = carry; // provably zero: the folded result is < p ≤ 2^(64L) − 1
    }

    fn sub_limbs_in_place(limbs: &mut [u64; LIMBS], p: &[u64; LIMBS]) {
        let mut borrow = false;
        for (out, m) in limbs.iter_mut().zip(p.iter()) {
            let (d, c) = out.borrowing_sub(*m, borrow);
            *out = d;
            borrow = c;
        }
    }

    fn sub_limbs(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> Self {
        let mut diff = [0_u64; LIMBS];
        let mut borrow = false;
        for ((out, x), y) in diff.iter_mut().zip(a.iter()).zip(b.iter()) {
            let (d, c) = x.borrowing_sub(*y, borrow);
            *out = d;
            borrow = c;
        }
        Self { limbs: diff }
    }

    /// Lexicographic comparison from the most-significant limb.
    #[must_use]
    pub fn cmp_limbs(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> core::cmp::Ordering {
        for (x, y) in a.iter().rev().zip(b.iter().rev()) {
            match x.cmp(y) {
                core::cmp::Ordering::Equal => {}
                other => return other,
            }
        }
        core::cmp::Ordering::Equal
    }
}

/// The 384-bit production width (six 64-bit limbs).
pub type Fe384 = Fe<6>;

/// The 512-bit production width (eight 64-bit limbs).
pub type Fe512 = Fe<8>;
