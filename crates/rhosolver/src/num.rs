//! Wide-integer helpers at the parse/validation boundary.
//!
//! The field layer is const-generic and total; this module owns the
//! width-agnostic front porch: decimal/hex lexical conversion into an
//! 8-limb scratch, minimal-width selection, small modular residues, the
//! primality screen (trial division + one Fermat round), and the
//! Montgomery modpow the lambda setup needs. Nothing here is hot path.

use fe::MontParams;

/// Parse scratch width: every input value must fit `2^512`, the largest
/// production field (`L = 8`).
pub(crate) const WIDE: usize = 8;

/// The widest prime field the v1 engine admits: 8 limbs = 512 bits.
pub(crate) const MAX_WIDTH: usize = WIDE;

/// A parsed wide unsigned integer, little-endian limbs, value `< 2^512`.
pub(crate) type Wide = [u64; WIDE];

/// The zero wide integer.
pub(crate) const fn zero() -> Wide {
    [0_u64; WIDE]
}

/// True when every limb is zero.
pub(crate) fn is_zero(w: &[u64]) -> bool {
    w.iter().all(|limb| *limb == 0)
}

/// Lexical failure kinds, mapped onto `Error::Parse` by the caller with
/// field context.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum LexError {
    /// A character outside the declared radix (empty input is zero, not an
    /// error, matching `fe`'s decimal rule).
    BadDigit,
    /// The value does not fit in 512 bits.
    Overflow,
}

/// Parses a decimal string into the wide scratch (delegates to `fe`'s
/// tested 512-bit path; accepts leading zeros and the empty string).
pub(crate) fn parse_dec(text: &str) -> Result<Wide, LexError> {
    let fe = MontParams::<WIDE>::from_dec(text).map_err(|fe_err| match fe_err {
        // Zero/even-modulus "errors" cannot arise on the parse path: the
        // modulus constructors live elsewhere. One arm for all BadDigit.
        fe::FeError::InvalidDecimal | fe::FeError::ZeroModulus | fe::FeError::EvenModulus => {
            LexError::BadDigit
        }
        fe::FeError::DecimalOverflow => LexError::Overflow,
    })?;
    let mut out = zero();
    out.copy_from_slice(fe.limbs());
    Ok(out)
}

/// Parses an optional-`0x` hex string into the wide scratch. The `0x`
/// tolerance is deliberate; decimal remains the canonical form.
pub(crate) fn parse_hex_any(text: &str) -> Result<Wide, LexError> {
    let body = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))
        .unwrap_or(text);
    let mut out = zero();
    for ch in body.chars() {
        let digit = match ch.to_digit(16) {
            Some(d) => u64::from(d),
            None => return Err(LexError::BadDigit),
        };
        // out = out * 16 + digit, u128 limbs with carry.
        let mut carry = digit;
        for limb in &mut out {
            let v = (*limb << 4) | carry;
            carry = *limb >> 60;
            *limb = v;
        }
        if carry != 0 {
            return Err(LexError::Overflow);
        }
    }
    Ok(out)
}

/// Entry point: decimal, or `0x`-hex tolerated.
pub(crate) fn parse_any(text: &str) -> Result<Wide, LexError> {
    let trimmed = text.trim();
    // An empty field is damage, not zero.
    if trimmed.is_empty() {
        return Err(LexError::BadDigit);
    }
    if trimmed.len() > 2 && (trimmed.starts_with("0x") || trimmed.starts_with("0X")) {
        parse_hex_any(trimmed)
    } else {
        parse_dec(trimmed)
    }
}

/// Minimal width `L in 1..=MAX_WIDTH` with `value < 2^(64 L)`; `None` when
/// the value needs more than eight limbs.
#[must_use]
pub(crate) fn width_of(value: &Wide) -> Option<usize> {
    let mut last = 1_usize;
    for (idx, limb) in value.iter().enumerate() {
        if *limb != 0 {
            last = idx + 1;
        }
    }
    if last > MAX_WIDTH { None } else { Some(last) }
}

/// Truncates a wide value to `L` limbs; the caller has checked
/// [`width_of`] (high limbs are zero by construction).
pub(crate) fn truncate<const L: usize>(value: &Wide) -> fe::Fe<L> {
    let mut out = [0_u64; L];
    for (slot, limb) in out.iter_mut().zip(value.iter()) {
        *slot = *limb;
    }
    fe::Fe::from_limbs(out)
}

/// `value mod d` for a small `d >= 1` (u128 fold, high limb first).
#[must_use]
pub(crate) fn mod_small(value: &Wide, d: u64) -> u64 {
    let mut rem = 0_u128;
    for limb in value.iter().rev() {
        rem = ((rem << 64) | u128::from(*limb)) % u128::from(d);
    }
    u64::try_from(rem).unwrap_or(0)
}

/// In-place `value -= 1` (borrow chain; underflow wraps silently, callers
/// only decrement positive values).
pub(crate) fn dec1(value: &mut Wide) {
    let mut borrow = true;
    for limb in value.iter_mut() {
        let (d, b) = limb.borrowing_sub(u64::from(borrow), false);
        *limb = d;
        borrow = b;
        if !borrow {
            break;
        }
    }
}

/// In-place `value += 1` (mirror of [`dec1`]; callers only increment values
/// with headroom, which every wide modulus image has).
pub(crate) fn inc1(value: &mut Wide) {
    let mut carry = true;
    for limb in value.iter_mut() {
        let (d, b) = limb.overflowing_add(u64::from(carry));
        *limb = d;
        carry = b;
        if !carry {
            break;
        }
    }
}

/// In-place `value >>= 1`.
pub(crate) fn shr1(value: &mut Wide) {
    let mut carry = 0_u64;
    for limb in value.iter_mut().rev() {
        let next = *limb & 1;
        *limb = (*limb >> 1) | (carry << 63);
        carry = next;
    }
}

/// Montgomery square-and-multiply over the field: `base^exp mod p`. The
/// ladder scans every bit below the top set bit, squaring unconditionally
/// and multiplying on set bits; `p` supplies the Montgomery constants and
/// `r1` (the Montgomery unit) seeds the accumulator.
#[must_use]
pub(crate) fn modpow_mont<const L: usize>(
    p: &MontParams<L>,
    base_m: &fe::Fe<L>,
    exp: &Wide,
) -> fe::Fe<L> {
    let mut top = WIDE;
    while top > 0 && exp.get(top - 1).is_some_and(|limb| *limb == 0) {
        top -= 1;
    }
    let mut acc = p.r1();
    if top == 0 {
        return acc;
    }
    let top_limb = exp.get(top - 1).copied().unwrap_or(0);
    let top_bit = 63_u32.saturating_sub(top_limb.leading_zeros());
    let mut first = true;
    for idx in (0..top).rev() {
        let hi = if idx + 1 == top { top_bit } else { 63_u32 };
        for bit in (0..=hi).rev() {
            if !first {
                acc = p.sqr(acc);
            }
            first = false;
            let mask = 1_u64 << bit;
            if exp.get(idx).copied().unwrap_or(0) & mask != 0 {
                acc = p.mul(&acc, base_m);
            }
        }
    }
    acc
}

/// Trial primes below `10^6`, computed once (78 498 entries; the sieve is
/// setup-path only, shared by the primality screen and the partial
/// factorer).
pub(crate) fn trial_primes() -> &'static Vec<u32> {
    static PRIMES: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    PRIMES.get_or_init(|| {
        const LIMIT: usize = 1_000_000;
        let mut sieve = vec![true; LIMIT];
        if let Some(head) = sieve.get_mut(..2) {
            for slot in head {
                *slot = false;
            }
        }
        let mut out = Vec::new();
        for candidate in 2..LIMIT {
            if sieve.get(candidate).copied().unwrap_or(false) {
                out.push(u32::try_from(candidate).unwrap_or(2));
                let mut multiple = candidate * 2;
                while let Some(slot) = sieve.get_mut(multiple) {
                    *slot = false;
                    multiple += candidate;
                }
            }
        }
        out
    })
}

/// The Miller-Rabin witnesses: the first twelve primes. Together they are
/// a proof of primality below `3.3 * 10^24` and a strong probabilistic
/// test above it.
const MR_BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

/// The primality screen: trial division by the sieve primes, then
/// Miller-Rabin to the bases in [`MR_BASES`]. Carmichael numbers and
/// Fermat pseudoprimes fail it; a composite built to pass exactly these
/// twelve bases would not, which is why every loop downstream that relies
/// on primality is bounded on its own.
pub(crate) fn looks_prime(value: &Wide) -> bool {
    // 0 and 1 are not prime.
    if value.iter().skip(1).all(|limb| *limb == 0) && value[0] < 2 {
        return false;
    }
    // Even handling: 2 is the only even prime.
    if value[0] & 1 == 0 {
        return eq_wide(value, &small_wide(2));
    }
    for prime in trial_primes().iter().copied() {
        let d = u64::from(prime);
        if mod_small(value, d) == 0 {
            // Equality with the divisor itself is primality, not compositeness.
            return eq_wide(value, &small_wide(d));
        }
    }
    let Ok(p) = MontParams::<WIDE>::new(*value) else {
        return false;
    };
    // value - 1 = odd * 2^twos.
    let mut odd = *value;
    dec1(&mut odd);
    let mut twos = 0_u32;
    while odd[0] & 1 == 0 {
        shr1(&mut odd);
        twos += 1;
    }
    let one = p.r1();
    let minus_one = one.neg(p.modulus());
    MR_BASES.iter().all(|base| {
        let mut x = modpow_mont(
            &p,
            &p.to_mont(&fe::Fe::<WIDE>::from_limbs(small_wide(*base))),
            &odd,
        );
        if x == one || x == minus_one {
            return true;
        }
        for _ in 1..twos {
            x = p.sqr(x);
            if x == minus_one {
                return true;
            }
        }
        false
    })
}

/// Canonical decimal of a wide value (via the 512-bit `fe` renderer).
pub(crate) fn to_dec(value: &Wide) -> String {
    MontParams::<WIDE>::to_dec(&truncate::<WIDE>(value))
}

/// Wide image of a small `u64`.
pub(crate) fn small_wide(v: u64) -> Wide {
    let mut w = zero();
    w[0] = v;
    w
}

/// `a == b` on wide values (limb-wise; widths always WIDE here).
pub(crate) fn eq_wide(a: &Wide, b: &Wide) -> bool {
    a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

/// `value < modulus` on equal-width limbs.
#[must_use]
pub(crate) fn lt(value: &Wide, modulus: &Wide) -> bool {
    for (x, m) in value.iter().zip(modulus.iter()).rev() {
        match x.cmp(m) {
            core::cmp::Ordering::Less => return true,
            core::cmp::Ordering::Greater => return false,
            core::cmp::Ordering::Equal => {}
        }
    }
    false
}

/// `u64` modular exponentiation (the `n`-side, u128 scratch: products of
/// residues `< 2^128`).
#[must_use]
pub(crate) fn powmod_u64(base: u64, exp: u64, m: u64) -> u64 {
    if m == 1 {
        return 0;
    }
    let modulus = u128::from(m);
    let mut acc = 1_u128;
    let mut bas = u128::from(base) % modulus;
    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * bas % modulus;
        }
        bas = bas * bas % modulus;
        e >>= 1;
    }
    u64::try_from(acc).unwrap_or(0)
}

/// Modular inverse mod `m` via iterated ext-GCD (`i128` scratch, mirror of
/// `rho::scalar::inv_n` kept local to avoid a private-dependency shape).
#[must_use]
pub(crate) fn inv_u64(value: u64, modulus: u64) -> Option<u64> {
    let (mut old_r, mut cur_r) = (i128::from(value), i128::from(modulus));
    let (mut old_s, mut cur_s) = (1_i128, 0_i128);
    while cur_r != 0 {
        let quotient = old_r / cur_r;
        let (next_r, next_s) = (old_r - quotient * cur_r, old_s - quotient * cur_s);
        old_r = cur_r;
        cur_r = next_r;
        old_s = cur_s;
        cur_s = next_s;
    }
    if old_r != 1 || modulus == 0 {
        return None;
    }
    let inv = if old_s < 0 {
        old_s + i128::from(modulus)
    } else {
        old_s
    };
    u64::try_from(inv)
        .ok()
        .filter(|inv| *inv < modulus || modulus == 1)
}
