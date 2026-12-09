//! Montgomery-domain arithmetic over an odd prime modulus.
//!
//! [`MontParams`] is the per-modulus constant set (`n0`, `r1`, `r2`) computed
//! once at problem setup with in-tree helpers only — no bignum dependency.
//! Every field operation lives on [`MontParams`] because the
//! modulus is operation state; [`crate::Fe`] remains a bare residue value
//! whose plain/Montgomery interpretation is a property of the params it is
//! used with.
//!
//! Algorithms: CIOS multiplication with one
//! conditional final subtract (squaring re-enters the same kernel with
//! equal operands), batched-divstep inversion directly on Montgomery
//! residues, and Montgomery's trick for batch inversion on plain stack
//! arrays.

use core::fmt;

use crate::repr::Fe;

/// The low 64-bit word of a wide accumulator. Callers mask or bound the
/// value to 64 bits by construction; this is the single deliberate cast.
#[must_use]
const fn low_word(v: u128) -> u64 {
    (v & 0xFFFF_FFFF_FFFF_FFFF) as u64
}

/// Scratch width for the wide intermediates: every algorithm here needs at
/// most `LIMBS + 2` words, and `LIMBS <= SCRATCH - 2` is enforced per call
/// site (production sizes are 6 and 8; the cap leaves generous room and the
/// window is slices/iterators, so out-of-shape calls fail in debug, not in
/// release).
const SCRATCH: usize = 32;

/// The one fallible boundary of the crate: construction and decimal parsing
/// failures (every other operation is total).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FeError {
    /// The modulus was all-zero limbs.
    ZeroModulus,
    /// The modulus was even (Montgomery reduction needs an odd modulus).
    EvenModulus,
    /// A decimal string held a character outside `0..=9`.
    InvalidDecimal,
    /// A decimal string did not fit in `64 * LIMBS` bits.
    DecimalOverflow,
}

impl FeError {
    /// Short human-readable description, also used by the `Display` impl
    /// (the problem layer maps these onto user-facing diagnostics
    /// verbatim).
    #[must_use]
    pub fn message(self) -> &'static str {
        match self {
            Self::ZeroModulus => "modulus is zero",
            Self::EvenModulus => "modulus is even",
            Self::InvalidDecimal => "invalid decimal digit",
            Self::DecimalOverflow => "decimal literal exceeds limb width",
        }
    }
}

impl fmt::Display for FeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl core::error::Error for FeError {}

/// Per-modulus Montgomery constants, computed once at setup.
///
/// `R = 2^(64 * LIMBS)`; field values held by callers live as `xR mod p`
/// while `p` itself and the decimal boundary stay plain-domain.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MontParams<const LIMBS: usize> {
    /// The modulus, plain-domain, little-endian limbs (odd, nonzero).
    modulus: [u64; LIMBS],
    /// `n0 = -p^-1 mod 2^64` (the CIOS reduction constant, low limb only).
    n0: u64,
    /// `r1 = R mod p` — also the Montgomery image of the unit.
    r1: Fe<LIMBS>,
    /// `r2 = R^2 mod p` — the Montgomery entry multiplier.
    r2: Fe<LIMBS>,
}

impl<const LIMBS: usize> MontParams<LIMBS> {
    /// Validates the modulus and derives every Montgomery constant.
    ///
    /// # Errors
    ///
    /// [`FeError::ZeroModulus`] for an all-zero modulus,
    /// [`FeError::EvenModulus`] for an even one. Constant derivation is
    /// infallible once those two hold.
    pub fn new(modulus: [u64; LIMBS]) -> Result<Self, FeError> {
        debug_assert!(LIMBS + 2 <= SCRATCH, "limb count exceeds scratch width");
        if modulus.iter().all(|&w| w == 0) {
            return Err(FeError::ZeroModulus);
        }
        if modulus[0] & 1 == 0 {
            return Err(FeError::EvenModulus);
        }
        // n0 = -p^-1 mod 2^64 by Newton iteration on the low limb; x doubles
        // its precision per step and one seed bit suffices for odd p, so six
        // steps cover all 64 bits. Wrapping ops are the algorithm (the
        // iteration computes mod 2^64 by construction).
        let mut inv: u64 = 1;
        let low = modulus[0];
        let _ = low;
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        inv = inv.wrapping_mul(2_u64.wrapping_sub(low.wrapping_mul(inv)));
        let n0 = inv.wrapping_neg();

        // r1 = 2^(64L) mod p by repeated doubling — plain domain, each step
        // bounded by 2p so one conditional subtract suffices.
        // Start from 1 mod p, which is 0 for the modulus 1: every stored
        // constant must be a residue.
        let mut acc = [0_u64; LIMBS];
        acc[0] = u64::from(modulus[0] != 1 || modulus[1..].iter().any(|&w| w != 0));
        for _ in 0..(64 * LIMBS) {
            acc = Self::shl1_reduce(&acc, &modulus);
        }
        let r1 = Fe::from_limbs(acc);
        // The corpus primes all exceed R/2, where R mod p == R - p; assert
        // the computed value against that identity (DESIGN: check, never
        // assume the shortcut).
        if (LIMBS > 0) && (modulus[LIMBS - 1] >> 63) == 1 {
            debug_assert_eq!(r1, Self::r_complement(&modulus));
        }

        // r2 = R^2 mod p: continue the same doubling walk from r1 for
        // another 64L doublings (setup only; 2^(128L) mod p).
        let mut r2l = *r1.limbs();
        for _ in 0..(64 * LIMBS) {
            r2l = Self::shl1_reduce(&r2l, &modulus);
        }
        let r2 = Fe::from_limbs(r2l);
        Ok(Self {
            modulus,
            n0,
            r1,
            r2,
        })
    }

    /// The modulus, plain-domain limbs.
    #[must_use]
    pub const fn modulus(&self) -> &[u64; LIMBS] {
        &self.modulus
    }

    /// `n0 = -p^-1 mod 2^64`.
    #[must_use]
    pub const fn n0(&self) -> u64 {
        self.n0
    }

    /// `r1 = R mod p` — the Montgomery image of the unit; `mul(x, r1)`
    /// identity in Montgomery chain terms.
    #[must_use]
    pub const fn r1(&self) -> Fe<LIMBS> {
        self.r1
    }

    /// `r2 = R^2 mod p` — the Montgomery entry multiplier.
    #[must_use]
    pub const fn r2(&self) -> Fe<LIMBS> {
        self.r2
    }

    /// `2^(64L) - p`, valid as `R mod p` exactly when `p > R/2`; used only
    /// by the debug assertion in [`Self::new`] and tests.
    #[must_use]
    fn r_complement(p: &[u64; LIMBS]) -> Fe<LIMBS> {
        let mut comp = [0_u64; LIMBS];
        let mut borrow = false;
        for (out, m) in comp.iter_mut().zip(p.iter()) {
            let (d, b) = 0_u64.borrowing_sub(*m, borrow);
            *out = d;
            borrow = b;
        }
        Fe::from_limbs(comp)
    }

    /// `2x mod p` for `x < p`: shift left by one bit into `L+1` limbs, then
    /// one conditional subtract (the double of a residue is `< 2p`).
    fn shl1_reduce(x: &[u64; LIMBS], p: &[u64; LIMBS]) -> [u64; LIMBS] {
        let mut wide = [0_u64; SCRATCH];
        let mut carry = 0_u64;
        for (i, out) in wide.iter_mut().enumerate().take(LIMBS) {
            let (v, c) = x[i].carrying_add(x[i], carry == 1);
            *out = v;
            carry = u64::from(c);
        }
        wide[LIMBS] = carry;
        Self::reduce_wide(&mut wide, p);
        let mut out = [0_u64; LIMBS];
        out.copy_from_slice(&wide[..LIMBS]);
        out
    }

    /// One conditional subtract of `p` from a `L+1`-limb value known to be
    /// `< 2p`; leaves the result `< p` in the low `L` limbs. `wide` is the
    /// fixed [`SCRATCH`] buffer; only the first `LIMBS + 1` words are
    /// meaningful and the rest stay zero.
    fn reduce_wide(wide: &mut [u64; SCRATCH], modulus: &[u64; LIMBS]) {
        let hi = wide[LIMBS];
        let mut low = [0_u64; LIMBS];
        low.copy_from_slice(&wide[..LIMBS]);
        let take = (hi != 0) || Fe::<LIMBS>::cmp_limbs(&low, modulus).is_ge();
        if take {
            let mut borrow = false;
            for pos in 0..LIMBS {
                let (diff, under) = wide[pos].borrowing_sub(modulus[pos], borrow);
                wide[pos] = diff;
                borrow = under;
            }
            let (diff, under) = wide[LIMBS].borrowing_sub(u64::from(borrow), false);
            wide[LIMBS] = diff;
            debug_assert!(!under, "hi borrow underflow");
        }
        debug_assert_eq!(wide[LIMBS], 0, "reduced value must fit");
    }

    /// Raw CIOS product of two limb arrays (no domain semantics): returns
    /// `a * b / R mod p`. The hot loop of the entire program (DESIGN 3.2).
    ///
    /// Per word `b_i`: one multiply-accumulate sweep over the operand window
    /// via [`mac_word`], then one reduce sweep with the same primitive; the
    /// 64-bit carry chain cannot overflow (`t + a*b + c < 2^128`).
    #[must_use]
    pub fn mont_mul_raw(a: Fe<LIMBS>, b: Fe<LIMBS>, p: [u64; LIMBS], n0: u64) -> Fe<LIMBS> {
        mul_kernel(&a, &b, &p, n0)
    }

    /// [`Self::mul`] expanded at the call site. The walk kernel issues seven
    /// multiplies per step from three tight loops; called out of line, each
    /// one pays the call, the operand spills and a store-to-load stall on
    /// the returned element. Reserved for those loops — every expansion is
    /// several hundred bytes of code.
    #[expect(
        clippy::inline_always,
        reason = "measured: the out-of-line call costs about a tenth of the walk step at the seven hot sites; the hint alone does not inline a body this size"
    )]
    #[inline(always)]
    #[must_use]
    pub fn mul_inline(&self, a: &Fe<LIMBS>, b: &Fe<LIMBS>) -> Fe<LIMBS> {
        mul_kernel(a, b, &self.modulus, self.n0)
    }

    /// Montgomery multiplication `a * b * R^-1 mod p`; both operands are
    /// Montgomery residues and so is the result (the domain is closed).
    #[must_use]
    pub fn mul(&self, a: &Fe<LIMBS>, b: &Fe<LIMBS>) -> Fe<LIMBS> {
        Self::mont_mul_raw(*a, *b, self.modulus, self.n0)
    }

    /// Addition `a + b mod p`, delegating to the [`Fe`] primitive with this
    /// modulus (operands are residues in either documented domain; the
    /// result stays in the same one).
    #[must_use]
    pub fn add(&self, a: &Fe<LIMBS>, b: &Fe<LIMBS>) -> Fe<LIMBS> {
        a.add(b, &self.modulus)
    }

    /// Subtraction `a - b mod p` (see [`Self::add`]).
    #[must_use]
    pub fn sub(&self, a: &Fe<LIMBS>, b: &Fe<LIMBS>) -> Fe<LIMBS> {
        a.sub(b, &self.modulus)
    }

    /// Negation `-a mod p` (see [`Self::add`]).
    #[must_use]
    pub fn neg(&self, a: &Fe<LIMBS>) -> Fe<LIMBS> {
        a.neg(&self.modulus)
    }

    /// Montgomery squaring: `a^2 * R^-1 mod p` via the CIOS product with
    /// both operands `a` (the sibling `opt/ec-extended` branch measured the
    /// previous dedicated diagonal-fold kernel at ~2.4x [`Self::mul`]'s cost
    /// on this field — its wide-square accumulation plus a stand-alone REDC
    /// round cost more than the interleaved CIOS schedule it replaced, and
    /// no restructured variant (row-ripple, comba, offset-window REDC,
    /// literal-width unrolling) measured better than plain delegation, so
    /// the kernel now is the product). Bit-identical results: squaring is
    /// the product of equal operands.
    #[must_use]
    pub fn sqr(&self, a: Fe<LIMBS>) -> Fe<LIMBS> {
        Self::mont_mul_raw(a, a, self.modulus, self.n0)
    }

    /// Stand-alone REDC over the scratch window: reduces the `2L`-word
    /// square to `a^2 * R^-1 mod p` in `L` shift rounds. Each round proves
    /// `value < 2^(64(2L-r)) + 2^(64L)`, so the top carry word is a single
    /// bit and the final value is `< 2p` counted with that bit — closed by
    /// the shared one-shot conditional subtract. This is the exact
    /// reduction the in-test two-pass oracle mirrors. Test-only: `W` must
    /// be at least `2 * LIMBS`, which nothing but the oracle tests arrange.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn redc_wide<const W: usize>(&self, mut t: [u128; W]) -> Fe<LIMBS> {
        for _ in 0..LIMBS {
            let scale = low_word(t[0]).wrapping_mul(self.n0);
            let mut carry = (t[0] + u128::from(scale) * u128::from(self.modulus[0])) >> 64;
            for pos in 1..LIMBS {
                let sum = t[pos] + u128::from(scale) * u128::from(self.modulus[pos]) + carry;
                t[pos - 1] = u128::from(low_word(sum));
                carry = sum >> 64;
            }
            for pos in LIMBS..2 * LIMBS {
                let sum = t[pos] + carry;
                t[pos - 1] = u128::from(low_word(sum));
                carry = sum >> 64;
            }
            // t[2L-1] receives the top word (0 or 1); the previous top bit
            // joins the round through `carry` (it sat in t[2L-1] already).
            t[2 * LIMBS - 1] = carry;
            debug_assert!(carry < 2, "REDC top carry exceeded one bit");
        }
        let top = t[LIMBS];
        let mut out = [0_u64; LIMBS];
        for (slot, word) in out.iter_mut().zip(t.iter()) {
            *slot = low_word(*word);
        }
        finalize::<LIMBS>(out, top, 0, self.modulus)
    }

    /// Montgomery entry: `x * R^2 * R^-1 = x * R mod p` (plain in, Montgomery out).
    #[must_use]
    pub fn to_mont(&self, x: &Fe<LIMBS>) -> Fe<LIMBS> {
        self.mul(x, &self.r2())
    }

    /// Montgomery exit: `xhat * 1 * R^-1 = x mod p` (Montgomery in, plain out).
    #[must_use]
    pub fn from_mont(&self, x: &Fe<LIMBS>) -> Fe<LIMBS> {
        self.mul(x, &Fe::from_limbs(one_limbs::<LIMBS>()))
    }

    /// The Montgomery one, as a plain-domain limb array (`R mod p`).
    #[must_use]
    pub fn one_plain(&self) -> [u64; LIMBS] {
        *self.r1().limbs()
    }

    /// True when the plain-domain limbs equal zero.
    #[must_use]
    pub fn is_zero_limbs(x: &[u64; LIMBS]) -> bool {
        x.iter().all(|w| *w == 0)
    }

    /// Parse a decimal string into plain limbs (the decimal boundary). Accepts
    /// leading zeros; an empty string is zero.
    ///
    /// # Errors
    ///
    /// [`FeError::InvalidDecimal`] for any character outside `0..=9`,
    /// [`FeError::DecimalOverflow`] when the value needs more than
    /// `64 * LIMBS` bits.
    pub fn from_dec(s: &str) -> Result<Fe<LIMBS>, FeError> {
        let mut out = [0_u128; LIMBS];
        for ch in s.chars() {
            let digit = match ch.to_digit(10) {
                Some(v) => u64::from(v),
                None => return Err(FeError::InvalidDecimal),
            };
            // out = out*10 + digit, u128 limbs with carry
            let mut carry = u128::from(digit);
            for slot in &mut out {
                let total = *slot * 10 + carry;
                *slot = u128::from(low_word(total));
                carry = total >> 64;
            }
            if carry != 0 {
                return Err(FeError::DecimalOverflow);
            }
        }
        let mut limbs = [0_u64; LIMBS];
        for (slot, word) in limbs.iter_mut().zip(out.iter()) {
            *slot = low_word(*word);
        }
        Ok(Fe::from_limbs(limbs))
    }

    /// Render plain limbs as a canonical decimal string (no leading zeros).
    #[must_use]
    pub fn to_dec(x: &Fe<LIMBS>) -> String {
        if Self::is_zero_limbs(x.limbs()) {
            return String::from("0");
        }
        let mut cur: [u128; LIMBS] = {
            let mut c = [0_u128; LIMBS];
            for (c1, w) in c.iter_mut().zip(x.limbs().iter()) {
                *c1 = u128::from(*w);
            }
            c
        };
        let mut chunks: Vec<u32> = Vec::new();
        while !Self::is_zero_limbs_u128(&cur) {
            // long division of the base-2^64 limb number by 10^9
            const BASE: u128 = 1_u128 << 64;
            const DIV: u128 = 1_000_000_000;
            let mut rem = 0_u128;
            for w in cur.iter_mut().rev() {
                let v = rem * BASE + *w;
                *w = v / DIV;
                rem = v % DIV;
            }
            chunks.push(u32::try_from(rem).unwrap_or(u32::MAX));
        }
        let mut s = String::new();
        if let Some(last) = chunks.pop() {
            use core::fmt::Write as _;
            let _ = write!(s, "{last}");
        }
        for c in chunks.iter().rev() {
            use core::fmt::Write as _;
            let _ = write!(s, "{c:09}");
        }
        s
    }

    /// Zero test over the u128 scratch used by [`Self::to_dec`].
    #[must_use]
    fn is_zero_limbs_u128(x: &[u128; LIMBS]) -> bool {
        x.iter().all(|w| *w == 0)
    }

    /// Modular inverse in the Montgomery domain: `x R -> x^-1 R`. `inv(0)`
    /// is defined as 0, and so is the inverse of an element that shares a
    /// factor with a composite modulus.
    ///
    /// The algorithm is the Bernstein-Yang divstep iteration in its
    /// variable-time batched form. Each round runs 62 divsteps on the low
    /// words of `(f, g)`, starting from `(p, x)`, and collects them in a
    /// 2x2 transition matrix; the matrix is then applied once to the
    /// full-width pair and once, modulo `p`, to the coefficient pair
    /// `(d, e)`. That is one multi-limb pass per 62 bits of progress where a
    /// binary xgcd makes one per bit.
    #[must_use]
    pub fn inv(&self, x: &Fe<LIMBS>) -> Fe<LIMBS> {
        let zero = Fe::from_limbs([0_u64; LIMBS]);
        if Self::is_zero_limbs(x.limbs()) {
            return zero;
        }
        let modulus = &self.modulus;
        // f and g are signed, two's complement, one limb wider than p.
        let width = LIMBS + 1;
        let mut fval = [0_u64; SCRATCH];
        let mut gval = [0_u64; SCRATCH];
        fval[..LIMBS].copy_from_slice(modulus);
        gval[..LIMBS].copy_from_slice(x.limbs());
        // Invariant: d * x = f * R^2 and e * x = g * R^2 (mod p), with x the
        // stored (Montgomery) value. At g = 0, f = +-1 the coefficient d is
        // +-R^2 / x, which is the Montgomery image of the inverse.
        let mut dco = [0_u64; LIMBS];
        let mut eco = *self.r2.limbs();
        let mut delta = 1_i64;
        // The iteration needs fewer than 3 divsteps per input bit.
        let rounds = (3 * 64 * LIMBS) / 62 + 2;
        for _ in 0..rounds {
            let (next, matrix) = divsteps62(delta, fval[0], gval[0]);
            delta = next;
            apply_matrix(&mut fval, &mut gval, matrix, width);
            let neg_d = sub_limbs(modulus, &dco);
            let neg_e = sub_limbs(modulus, &eco);
            let next_d = combine_mod(
                matrix[0], matrix[1], &dco, &neg_d, &eco, &neg_e, modulus, self.n0,
            );
            eco = combine_mod(
                matrix[2], matrix[3], &dco, &neg_d, &eco, &neg_e, modulus, self.n0,
            );
            dco = next_d;
            if gval[..width].iter().all(|&w| w == 0) {
                break;
            }
        }
        // Now g = 0 and f = +-gcd(p, x); only +-1 has an inverse.
        let done = gval[..width].iter().all(|&w| w == 0);
        let negative = fval[width - 1] >> 63 == 1;
        let unit = if negative {
            fval[..width].iter().all(|&w| w == u64::MAX)
        } else {
            fval[0] == 1 && fval[1..width].iter().all(|&w| w == 0)
        };
        if !(done && unit) {
            return zero;
        }
        if negative && !Self::is_zero_limbs(&dco) {
            Fe::from_limbs(sub_limbs(modulus, &dco))
        } else {
            Fe::from_limbs(dco)
        }
    }

    /// The inverse by binary extended GCD — the previous kernel, kept as
    /// the independent oracle for [`Self::inv`].
    #[cfg(test)]
    #[must_use]
    pub(crate) fn inv_xgcd(&self, x: &Fe<LIMBS>) -> Fe<LIMBS> {
        if Self::is_zero_limbs(x.limbs()) {
            return Fe::from_limbs([0_u64; LIMBS]);
        }
        let plain = self.from_mont(x);
        let inverse = self.inv_plain(&plain);
        self.mul(&inverse, &self.r2())
    }

    /// Plain-domain modular inverse via binary extended GCD
    /// (x nonzero; `inv(0)` handled by the caller).
    ///
    /// The loop tracks exact bit lengths `za`/`zb` instead of re-scanning
    /// whole limb arrays for zero each pass, strips trailing zero bits in
    /// one `trailing_zeros`-sized block instead of one shift per bit, and
    /// keeps both tracks (values and coefficients) as bare limb arrays
    /// updated in place — every Fe round-trip in the old shape was two
    /// array copies per bit (profiling: `inv` was 117x a `mul`, 27% of the
    /// 2E solve self-time).
    #[cfg(test)]
    fn inv_plain(&self, x: &Fe<LIMBS>) -> Fe<LIMBS> {
        let modulus = self.modulus;
        // value tracks: `acc_a` starts at x, `acc_b` at p; coefficient tracks
        // `coef_a`/`coef_b` satisfy acc == coef * x (mod p) throughout.
        let mut acc_a = *x.limbs();
        let mut acc_b = modulus;
        let mut coef_a = one_limbs::<LIMBS>();
        let mut coef_b = [0_u64; LIMBS];
        let mut za = bit_len(&acc_a);
        let mut zb = bit_len(&modulus);
        while za > 0 && zb > 0 {
            // Both tracks are nonzero here (zeroing one exits below), so the
            // trailing-zero count is bounded by the tracked bit length.
            let ka = ctz_limbs(&acc_a, za);
            if ka > 0 {
                shr_block(&mut acc_a, ka);
                za -= ka;
                for _ in 0..ka {
                    halve_in_place(&mut coef_a, &modulus);
                }
            }
            let kb = ctz_limbs(&acc_b, zb);
            if kb > 0 {
                shr_block(&mut acc_b, kb);
                zb -= kb;
                for _ in 0..kb {
                    halve_in_place(&mut coef_b, &modulus);
                }
            }
            if Fe::<LIMBS>::cmp_limbs(&acc_a, &acc_b).is_gt() {
                // acc_a > acc_b: subtract the smaller track from the larger.
                sub_in_place(&mut acc_a, &acc_b);
                sub_mod_in_place(&mut coef_a, &coef_b, &modulus);
                // odd - odd = even > 0, so `za` stays positive and exact.
                za = bit_len(&acc_a);
            } else {
                // acc_b >= acc_a; the difference may hit zero (acc_b == acc_a).
                sub_in_place(&mut acc_b, &acc_a);
                sub_mod_in_place(&mut coef_b, &coef_a, &modulus);
                zb = bit_len(&acc_b);
            }
        }
        if za == 0 {
            // acc_a == 0: the coefficient of x is `coef_b`.
            return Fe::from_limbs(coef_b);
        }
        Fe::from_limbs(coef_a)
    }

    /// Montgomery's batch inversion: prefix products, one [`Self::inv`],
    /// back-substitution pass. A zero input yields an all-zero output
    /// (documented; the walk's redraw rule keeps elements nonzero).
    #[must_use]
    pub fn batch_inverse<const N: usize>(&self, xs: &[Fe<LIMBS>; N]) -> [Fe<LIMBS>; N] {
        let mut pref = [Fe::<LIMBS>::from_limbs([0_u64; LIMBS]); N];
        let mut acc = self.r1();
        for (slot, x) in pref.iter_mut().zip(xs.iter()) {
            acc = self.mul_inline(&acc, x);
            *slot = acc;
        }
        // acc == prod(x) in Montgomery domain; one shared inverse.
        let inv_all = self.inv(&acc);
        let mut run = inv_all;
        let mut out = [Fe::<LIMBS>::from_limbs([0_u64; LIMBS]); N];
        for k in (0..N).rev() {
            let before = if k == 0 { self.r1() } else { pref[k - 1] };
            out[k] = self.mul_inline(&run, &before);
            run = self.mul_inline(&run, &xs[k]);
        }
        out
    }
}

/// The CIOS product kernel: `a * b / R mod p` on limb arrays (see
/// [`MontParams::mont_mul_raw`] for the schedule). Always inlined into its
/// two callers: the out-of-line `mont_mul_raw` and the hot-loop
/// `mul_inline`.
#[expect(
    clippy::inline_always,
    reason = "one body, two deliberate expansions: the shared out-of-line multiply and the hot-loop inline multiply"
)]
#[inline(always)]
fn mul_kernel<const LIMBS: usize>(
    a: &Fe<LIMBS>,
    b: &Fe<LIMBS>,
    p: &[u64; LIMBS],
    n0: u64,
) -> Fe<LIMBS> {
    let src_a = a.limbs();
    let mut t = [0_u64; SCRATCH];
    for &word_b in b.limbs() {
        // t[0..=LIMBS] += a * word_b, carry rippling upward
        let mut carry = 0_u64;
        for k in 0..LIMBS {
            let (sum, over) = mac_word(t[k], word_b, src_a[k], carry);
            t[k] = sum;
            carry = over;
        }
        let (sum, over) = t[LIMBS].carrying_add(carry, false);
        t[LIMBS] = sum;
        t[LIMBS + 1] = u64::from(over);
        // one Montgomery reduce step: t = (t + m*p) / R; word 0 vanishes
        // by the choice of `m = t[0] * n0`, so its low half is discarded.
        let scale = t[0].wrapping_mul(n0);
        let (_, mut carry) = mac_word(t[0], scale, p[0], 0);
        for k in 1..LIMBS {
            let (sum, over) = mac_word(t[k], scale, p[k], carry);
            t[k - 1] = sum;
            carry = over;
        }
        let (joined, join_over) = t[LIMBS].carrying_add(carry, false);
        t[LIMBS - 1] = joined;
        t[LIMBS] = t[LIMBS + 1] + u64::from(join_over);
    }
    let mut out = [0_u64; LIMBS];
    for (slot, word) in out.iter_mut().zip(t.iter()) {
        *slot = *word;
    }
    // t[LIMBS + 1] is scratch: the last row's first-sweep carry, already
    // folded into t[LIMBS]. Only t[LIMBS] is part of the value.
    finalize::<LIMBS>(out, u128::from(t[LIMBS]), 0, *p)
}

/// One multiply-accumulate word step: `lhs * rhs + dst + carry`, as (low
/// word, full carry word). Every intermediate stays inside 64-bit words
/// (`lhs * rhs + dst + carry <= (2^64-1)^2 + 2(2^64-1) < 2^128`), so the
/// helper compiles to one widening multiply and two add-with-carry pairs
/// with no u128 spill — the shape the CIOS inner loop is tuned for
/// (DESIGN 3.2/3.3).
#[inline]
fn mac_word(dst: u64, lhs: u64, rhs: u64, carry: u64) -> (u64, u64) {
    lhs.carrying_mul_add(rhs, dst, carry)
}

/// Conditional final subtract shared by the CIOS and REDC paths: `extra`
/// carries the single bit above `2^(64L)`; composed value `< 2p` leaves the
/// result `< p` after at most one subtraction.
fn finalize<const LIMBS: usize>(
    mut out: [u64; LIMBS],
    extra: u128,
    extra2: u128,
    p: [u64; LIMBS],
) -> Fe<LIMBS> {
    debug_assert!(
        extra2 == 0 && extra < 2,
        "spill above 2^(64L) exceeded one bit"
    );
    let mut take = extra == 1;
    if !take {
        take = Fe::<LIMBS>::cmp_limbs(&out, &p).is_ge();
    }
    if take {
        let mut borrow = false;
        for (o, m) in out.iter_mut().zip(p.iter()) {
            let (d, b) = o.borrowing_sub(*m, borrow);
            *o = d;
            borrow = b;
        }
        let _ = borrow; // absorbed by `extra`; result stays below 2^(64L)
    }
    Fe::from_limbs(out)
}

/// Up to 62 divsteps on the low words of `(f, g)` (`f` odd). Returns the
/// new `delta` and the transition matrix `[u, v, q, r]` with
/// `2^62 (f', g') = (u f + v g, q f + r g)`; only the low 62 bits of the
/// inputs can influence 62 steps, so the words wrap freely.
///
/// A divstep halves `g` when it is even, and otherwise first replaces
/// `(f, g)` by `(g, g - f)` when `delta > 0` or `g` by `g + f` when not —
/// either way `g` becomes even. Runs of halvings are taken in one shift.
fn divsteps62(mut delta: i64, f0: u64, g0: u64) -> (i64, [i64; 4]) {
    let (mut m00, mut m01, mut m10, mut m11) = (1_i64, 0_i64, 0_i64, 1_i64);
    let (mut flow, mut glow) = (f0, g0);
    let mut left = 62_u32;
    loop {
        // Halvings: the zero run of g, capped at the steps left.
        let zeros = (glow | (u64::MAX << left)).trailing_zeros();
        glow >>= zeros;
        m00 <<= zeros;
        m01 <<= zeros;
        delta += i64::from(zeros);
        left -= zeros;
        if left == 0 {
            break;
        }
        // g is odd here; the next halving is counted by the next shift.
        if delta > 0 {
            delta = -delta;
            let swapped = glow.wrapping_sub(flow);
            flow = glow;
            glow = swapped;
            (m00, m01, m10, m11) = (m10, m11, m10 - m00, m11 - m01);
        } else {
            glow = glow.wrapping_add(flow);
            m10 += m00;
            m11 += m01;
        }
    }
    (delta, [m00, m01, m10, m11])
}

/// `(f, g) <- (u f + v g, q f + r g) / 2^62` on signed two's complement
/// values of `width` limbs. The division is exact by construction of the
/// matrix, and the results fit the width because `|u| + |v|` and
/// `|q| + |r|` are at most `2^62`.
fn apply_matrix(
    fval: &mut [u64; SCRATCH],
    gval: &mut [u64; SCRATCH],
    matrix: [i64; 4],
    width: usize,
) {
    let [m00, m01, m10, m11] = matrix.map(i128::from);
    let mut carry_f = 0_i128;
    let mut carry_g = 0_i128;
    let mut wide_f = [0_u64; SCRATCH];
    let mut wide_g = [0_u64; SCRATCH];
    for pos in 0..width {
        // The top limb carries the sign; the rest are plain digits.
        let (digit_f, digit_g) = if pos == width - 1 {
            (
                i128::from(fval[pos].cast_signed()),
                i128::from(gval[pos].cast_signed()),
            )
        } else {
            (i128::from(fval[pos]), i128::from(gval[pos]))
        };
        carry_f += m00 * digit_f + m01 * digit_g;
        carry_g += m10 * digit_f + m11 * digit_g;
        wide_f[pos] = low_word(carry_f.cast_unsigned());
        wide_g[pos] = low_word(carry_g.cast_unsigned());
        carry_f >>= 64;
        carry_g >>= 64;
    }
    wide_f[width] = low_word(carry_f.cast_unsigned());
    wide_g[width] = low_word(carry_g.cast_unsigned());
    for pos in 0..width {
        fval[pos] = (wide_f[pos] >> 62) | (wide_f[pos + 1] << 2);
        gval[pos] = (wide_g[pos] >> 62) | (wide_g[pos + 1] << 2);
    }
}

/// `a - b` on limb arrays, wrapping (callers pass `b <= a`).
fn sub_limbs<const LIMBS: usize>(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> [u64; LIMBS] {
    let mut out = [0_u64; LIMBS];
    let mut borrow = false;
    for pos in 0..LIMBS {
        let (diff, under) = a[pos].borrowing_sub(b[pos], borrow);
        out[pos] = diff;
        borrow = under;
    }
    out
}

/// `(a d + b e) / 2^62 mod p` for matrix entries `a`, `b` and residues
/// `d`, `e` (with their negations `p - d`, `p - e` supplied, so every
/// product is taken on magnitudes). A multiple of `p` chosen through `n0`
/// clears the low 62 bits before the shift — one Montgomery step of 62
/// bits. With `|a| + |b| <= 2^62` the shifted value is below `2p`, so one
/// conditional subtract reduces it.
fn combine_mod<const LIMBS: usize>(
    coef_d: i64,
    coef_e: i64,
    dco: &[u64; LIMBS],
    neg_d: &[u64; LIMBS],
    eco: &[u64; LIMBS],
    neg_e: &[u64; LIMBS],
    modulus: &[u64; LIMBS],
    n0: u64,
) -> [u64; LIMBS] {
    let lhs = if coef_d < 0 { neg_d } else { dco };
    let rhs = if coef_e < 0 { neg_e } else { eco };
    let (mag_a, mag_b) = (coef_d.unsigned_abs(), coef_e.unsigned_abs());
    let low = mag_a
        .wrapping_mul(lhs[0])
        .wrapping_add(mag_b.wrapping_mul(rhs[0]));
    let fold = low.wrapping_mul(n0) & ((1_u64 << 62) - 1);
    let mut wide = [0_u64; LIMBS];
    let mut carry = 0_u128;
    for pos in 0..LIMBS {
        let acc = u128::from(mag_a) * u128::from(lhs[pos])
            + u128::from(mag_b) * u128::from(rhs[pos])
            + u128::from(fold) * u128::from(modulus[pos])
            + carry;
        wide[pos] = low_word(acc);
        carry = acc >> 64;
    }
    let top = low_word(carry);
    let mut out = [0_u64; LIMBS];
    for pos in 0..LIMBS - 1 {
        out[pos] = (wide[pos] >> 62) | (wide[pos + 1] << 2);
    }
    out[LIMBS - 1] = (wide[LIMBS - 1] >> 62) | (top << 2);
    if top >> 62 != 0 || Fe::<LIMBS>::cmp_limbs(&out, modulus).is_ge() {
        out = sub_limbs(&out, modulus);
    }
    out
}

/// The plain-domain image of the unit: limbs of `1` (not all-ones; the
/// Montgomery one is `r1`, see [`MontParams::one_plain`]).
pub(crate) fn one_limbs<const LIMBS: usize>() -> [u64; LIMBS] {
    let mut o = [0_u64; LIMBS];
    o[0] = 1;
    o
}

/// Exact bit length of a limb array (0 for zero). The xgcd loop tracks this
/// per track so termination needs no full-array zero scans.
#[cfg(test)]
fn bit_len<const LIMBS: usize>(a: &[u64; LIMBS]) -> usize {
    for (idx, w) in a.iter().enumerate().rev() {
        if *w != 0 {
            let hi = 64 - (*w).leading_zeros() as usize; // u32 -> usize widens
            return idx * 64 + hi;
        }
    }
    0
}

/// Count of trailing zero bits, capped by the tracked bit length (the
/// caller guarantees the value is nonzero with exactly `cap` bits).
#[cfg(test)]
fn ctz_limbs<const LIMBS: usize>(a: &[u64; LIMBS], cap: usize) -> usize {
    let mut k = 0_usize;
    for w in a {
        if *w == 0 {
            k += 64;
            if k >= cap {
                return cap;
            }
        } else {
            return k + (*w).trailing_zeros() as usize; // u32 -> usize widens
        }
    }
    cap
}

/// Right shift by an arbitrary bit count: whole limbs first, then the
/// sub-word remainder folded through a top-down carry pass.
#[cfg(test)]
fn shr_block<const LIMBS: usize>(a: &mut [u64; LIMBS], k: usize) {
    let limbs = (k / 64).min(LIMBS);
    let bits = k % 64;
    if limbs > 0 {
        a.copy_within(limbs..LIMBS, 0);
        a[LIMBS - limbs..LIMBS].fill(0);
    }
    if bits > 0 {
        let mut carry = 0_u64;
        for w in a.iter_mut().rev() {
            let next = *w & ((1_u64 << bits) - 1);
            *w = (*w >> bits) | (carry << (64 - bits));
            carry = next;
        }
    }
}

/// `coef / 2 mod p` in place: the odd case pre-conditioned by `+p`
/// (`coef + p < 2p`, one carry bit folded into the shift). Used on the xgcd
/// coefficient track where the value is a residue mod `p`.
#[cfg(test)]
fn halve_in_place<const LIMBS: usize>(coef: &mut [u64; LIMBS], modulus: &[u64; LIMBS]) {
    let mut top = 0_u64;
    if coef.first().copied().unwrap_or(1) & 1 == 1 {
        let mut carry = false;
        for (slot, addend) in coef.iter_mut().zip(modulus.iter()) {
            let (total, over) = slot.carrying_add(*addend, carry);
            *slot = total;
            carry = over;
        }
        top = u64::from(carry);
    }
    let mut high = top;
    for slot in coef.iter_mut().rev() {
        let low_bit = *slot & 1;
        *slot = (*slot >> 1) | (high << 63);
        high = low_bit;
    }
    debug_assert_eq!(high, 0, "halve carry escaped the limb width");
}

/// `a -= b` on limb arrays (`a` is the wider-or-equal track; two's-complement
/// borrow propagates the wrap bit).
#[cfg(test)]
fn sub_in_place<const LIMBS: usize>(a: &mut [u64; LIMBS], b: &[u64; LIMBS]) {
    let mut borrow = false;
    for (slot, subtrahend) in a.iter_mut().zip(b.iter()) {
        let (word, under) = (*slot).borrowing_sub(*subtrahend, borrow);
        *slot = word;
        borrow = under;
    }
}

/// `a -= b mod p` in place for residues (difference `> -p`: one conditional
/// add-back). Same contract as the value tracks: both inputs are in `[0, p)`.
#[cfg(test)]
fn sub_mod_in_place<const LIMBS: usize>(
    a: &mut [u64; LIMBS],
    b: &[u64; LIMBS],
    modulus: &[u64; LIMBS],
) {
    let mut borrow = false;
    for (slot, subtrahend) in a.iter_mut().zip(b.iter()) {
        let (word, under) = (*slot).borrowing_sub(*subtrahend, borrow);
        *slot = word;
        borrow = under;
    }
    if borrow {
        let mut carry = false;
        for (slot, addend) in a.iter_mut().zip(modulus.iter()) {
            let (word, over) = slot.carrying_add(*addend, carry);
            *slot = word;
            carry = over;
        }
    }
}
