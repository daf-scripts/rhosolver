//! Runtime subgroup-order derivation: the order `n` of the generator is
//! computed at load, never trusted from storage.
//!
//! Pipeline:
//! 1. CM group order: `#E = p + 1 - 2u` where `p = u^2 + v^2` is the
//!    two-square decomposition (Cornacchia after Tonelli-Shanks) and `u`
//!    is the primary leg — the signed leg congruent to `1 mod 4`. The
//!    conjugate `p + 1 + 2u` (the quadratic twist) rides along as the
//!    second candidate; the candidate that annihilates the generator is
//!    the group order — proved through the caller's `kills` probe
//!    (`s * G == infinity`), never assumed.
//! 2. Small-prime stripping of `#E` (trial division by the sieve), with
//!    multiplicities.
//! 3. Exact order by descent: starting from `#E`, every prime factor is
//!    divided out for as long as the quotient still annihilates the
//!    generator. The unfactored cofactor is first tried as a whole — when
//!    the generator's order does not reach into it, it is dropped with one
//!    probe and never factored. Otherwise it is split by ECM and the parts
//!    are treated the same way, until every part is dropped or prime. The
//!    result is the exact order, prime or composite, with its
//!    factorization.
//!
//! ECM here is stage 1 only, on Montgomery curves in x-only `(X : Z)`
//! form, so no inversion modulo the composite is ever needed: a random
//! `a24` and a random `x` always name a point on some curve (or its
//! twist). Its cost follows the size of the factor found, not of the
//! cofactor: a 63-bit factor takes on the order of `10^8` modular
//! multiplications where Pollard rho takes `10^10`, and independent curves
//! parallelize linearly.
//!
//! All wide integer helpers live here on the crate-wide 8-limb scratch.
//! Every operation is explicit-carry/borrow (no wrapping-by-luck), the
//! module never panics, and failures are typed strings the caller maps
//! onto the error taxonomy. ECM runs in the Montgomery domain of the
//! cofactor modulus — `MontParams` admits any odd modulus, and the domain
//! bijection preserves gcds (`gcd(x R mod m, m) = gcd(x, m)` for odd `m`),
//! so factor extraction needs no domain conversions.

use core::cmp::Ordering;
use core::num::NonZeroUsize;

use fe::MontParams;

use crate::num::{self, Wide};
use crate::solver::sqrt_fe;

/// The ECM schedule, cheapest level first: `(B1, curves)`. A level finds a
/// prime factor `f` when some curve's group order over `F_f` is
/// `B1`-powersmooth. The first two levels clear factors up to roughly 40
/// bits almost at once; the `2^14` and `2^16` levels carry the 56- to
/// 64-bit orders the engine can solve; the last level is the safety margin
/// and bounds the work spent before a cofactor is declared out of reach.
const ECM_LEVELS: [(u32, u32); 5] = [
    (1 << 10, 16),
    (1 << 12, 32),
    (1 << 14, 128),
    (1 << 16, 512),
    (1 << 18, 512),
];

/// Stage-1 primes between gcd checkpoints. Frequent enough that two prime
/// factors rarely surface in the same window (which would hand back the
/// whole modulus instead of a proper factor), rare enough that the gcds
/// stay a few percent of a curve.
const ECM_CHECK_EVERY: u32 = 64;

/// The derivation seed schedule (deterministic: derived orders do not
/// depend on run-to-run randomness).
const DERIVE_SEED: u64 = 0x5248_4F5F_4445_5249;

// ---------- wide limb helpers (explicit carry/borrow) ----------

/// The zero value.
fn zero() -> Wide {
    num::zero()
}

/// Wide image of a small `u64`.
fn small(v: u64) -> Wide {
    num::small_wide(v)
}

/// Three-way comparison, most-significant limb first.
fn cmp(a: &Wide, b: &Wide) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()).rev() {
        match x.cmp(y) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

/// `a + b` on limbs; returns `(sum, carry-out)`.
fn add(a: &Wide, b: &Wide) -> (Wide, bool) {
    let mut out = zero();
    let mut carry = false;
    for (slot, (x, y)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
        let (v, c) = x.carrying_add(*y, carry);
        *slot = v;
        carry = c;
    }
    (out, carry)
}

/// `a - b` on limbs; returns `(difference, borrow-out)`.
fn sub(a: &Wide, b: &Wide) -> (Wide, bool) {
    let mut out = zero();
    let mut borrow = false;
    for (slot, (x, y)) in out.iter_mut().zip(a.iter().zip(b.iter())) {
        let (v, b) = x.borrowing_sub(*y, borrow);
        *slot = v;
        borrow = b;
    }
    (out, borrow)
}

/// `a << k`; bits above the limb width are discarded (callers guarantee
/// no loss or do not care about the dropped bits).
fn shl_bits(a: &Wide, k: usize) -> Wide {
    let limbs = (k / 64).min(num::WIDE);
    let bits = k % 64;
    let mut out = zero();
    for pos in (limbs..num::WIDE).rev() {
        out[pos] = a[pos - limbs];
    }
    if bits > 0 {
        let mut carry = 0_u64;
        for slot in out.iter_mut().take(num::WIDE).skip(limbs) {
            let next = *slot >> (64 - bits);
            *slot = (*slot << bits) | carry;
            carry = next;
        }
    }
    out
}

/// `a >> k` (mirror of [`shl_bits`]).
fn shr_bits(a: &Wide, k: usize) -> Wide {
    let limbs = (k / 64).min(num::WIDE);
    let bits = k % 64;
    let mut out = zero();
    // The limb transport is also the identity when `limbs == 0` (and an
    // empty copy when the whole width shifts out).
    out[..(num::WIDE - limbs)].copy_from_slice(&a[limbs..num::WIDE]);
    if bits > 0 {
        let mut carry = 0_u64;
        for pos in (0..num::WIDE).rev() {
            let next = out[pos] & ((1_u64 << bits) - 1);
            out[pos] = (out[pos] >> bits) | (carry << (64 - bits));
            carry = next;
        }
    }
    out
}

/// Exact bit length (0 for zero).
fn bit_len(a: &Wide) -> usize {
    for (idx, w) in a.iter().enumerate().rev() {
        if *w != 0 {
            return idx * 64 + (64 - w.leading_zeros() as usize);
        }
    }
    0
}

/// Count of trailing zero bits (the full width for zero).
fn ctz(a: &Wide) -> usize {
    for (idx, w) in a.iter().enumerate() {
        if *w != 0 {
            return idx * 64 + w.trailing_zeros() as usize;
        }
    }
    num::WIDE * 64
}

/// Full product `a * b` as sixteen limbs (schoolbook rows; the running
/// carry of row `i` lands in column `i + 8`, which no earlier row has
/// written, so no limb accumulation can escape the window).
fn mul_wide(a: &Wide, b: &Wide) -> [u64; 16] {
    let mut out = [0_u64; 16];
    for i in 0..num::WIDE {
        let mut carry = 0_u128;
        for j in 0..num::WIDE {
            let t = u128::from(a[i]) * u128::from(b[j]) + u128::from(out[i + j]) + carry;
            out[i + j] = (t & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = t >> 64;
        }
        let mut col = i + num::WIDE;
        while carry > 0 && col < 16 {
            let t = u128::from(out[col]) + carry;
            out[col] = (t & 0xFFFF_FFFF_FFFF_FFFF) as u64;
            carry = t >> 64;
            col += 1;
        }
        debug_assert!(carry == 0, "schoolbook carry escaped the 16-limb window");
    }
    out
}

/// Floor square root, binary restoring method: 256 compare/subtract
/// steps over the power-of-four ladder (the classical digit-by-digit
/// algorithm; the running values stay near `2 * sqrt(n)`, far inside the
/// limb width).
fn isqrt(value: &Wide) -> Wide {
    let len = bit_len(value);
    if len == 0 {
        return zero();
    }
    let mut bit = shl_bits(&small(1), 2 * ((len - 1) / 2));
    let mut rest = *value;
    let mut res = zero();
    while !num::is_zero(&bit) {
        let (trial, over) = add(&res, &bit);
        debug_assert!(!over, "isqrt trial overflow");
        if cmp(&rest, &trial) == Ordering::Less {
            res = shr_bits(&res, 1);
        } else {
            let (reduced, under) = sub(&rest, &trial);
            debug_assert!(!under, "isqrt subtract borrow");
            rest = reduced;
            let (bumped, over2) = add(&shr_bits(&res, 1), &bit);
            debug_assert!(!over2, "isqrt bump overflow");
            res = bumped;
        }
        bit = shr_bits(&bit, 2);
    }
    res
}

/// `(quotient, remainder)` of `dividend / divisor` (`divisor` nonzero) by
/// aligned repeated subtraction: one compare/subtract per bit position, at
/// most 512 passes over the limb array. Setup-path only.
fn divmod(dividend: &Wide, divisor: &Wide) -> (Wide, Wide) {
    debug_assert!(!num::is_zero(divisor), "division by zero");
    let mut quotient = zero();
    let mut remainder = *dividend;
    if cmp(&remainder, divisor) == Ordering::Less {
        return (quotient, remainder);
    }
    let shift = bit_len(&remainder) - bit_len(divisor);
    let mut probe = shl_bits(divisor, shift);
    for bitpos in (0..=shift).rev() {
        if cmp(&remainder, &probe) != Ordering::Less {
            let (next, under) = sub(&remainder, &probe);
            debug_assert!(!under, "divmod subtract borrow");
            remainder = next;
            quotient[bitpos / 64] |= 1_u64 << (bitpos % 64);
        }
        if bitpos > 0 {
            probe = shr_bits(&probe, 1);
        }
    }
    (quotient, remainder)
}

/// `(quotient, remainder)` of `value / divisor` for a small `divisor >= 1`
/// (per-limb base-2^64 long division, u128 scratch; the remainder is
/// always `< divisor`).
fn divmod_small(value: &Wide, divisor: u64) -> (Wide, u64) {
    let mut quotient = zero();
    let mut rem: u128 = 0;
    let wide_divisor = u128::from(divisor);
    for pos in (0..num::WIDE).rev() {
        let cur = (rem << 64) | u128::from(value[pos]);
        quotient[pos] = u64::try_from(cur / wide_divisor).unwrap_or(u64::MAX);
        rem = cur % wide_divisor;
    }
    (quotient, u64::try_from(rem).unwrap_or(0))
}

/// Binary GCD on limb arrays (subtraction plus power-of-two stripping).
/// Every loop pass strips at least one bit from the combined operands, so
/// the pass count is bounded by the total width; the result is the exact
/// integer gcd and never exceeds the operands.
fn gcd(lhs: Wide, rhs: Wide) -> Wide {
    if num::is_zero(&lhs) {
        return rhs;
    }
    if num::is_zero(&rhs) {
        return lhs;
    }
    let shift = ctz(&lhs).min(ctz(&rhs));
    let mut odd_lhs = shr_bits(&lhs, ctz(&lhs));
    let mut odd_rhs = shr_bits(&rhs, ctz(&rhs));
    loop {
        match cmp(&odd_lhs, &odd_rhs) {
            Ordering::Equal => break,
            Ordering::Greater => {
                let (diff, under) = sub(&odd_lhs, &odd_rhs);
                debug_assert!(!under, "gcd subtract borrow");
                odd_lhs = shr_bits(&diff, ctz(&diff));
            }
            Ordering::Less => {
                let (diff, under) = sub(&odd_rhs, &odd_lhs);
                debug_assert!(!under, "gcd subtract borrow");
                odd_rhs = shr_bits(&diff, ctz(&diff));
            }
        }
    }
    shl_bits(&odd_lhs, shift)
}

// ---------- CM group order ----------

/// The CM group-order candidates for the prime `p`: `p + 1 - 2u` first
/// with `u` the primary leg (the signed leg `= 1 mod 4` of the
/// two-square decomposition of `p`), then the conjugate `p + 1 + 2u`
/// (the quadratic twist). The first orientation is the curve's own on
/// the corpus-verified class; the conjugate covers generators on the
/// twist class.
///
/// Errors: `p` not `1 mod 4` (no CM structure), the square root of `-1`
/// unavailable (composite `p`), or the decomposition inconsistent
/// (impossible for prime `p = 1 mod 4`; the check exists so garbage
/// fails loudly instead of silently).
pub(crate) fn group_orders(prime: &Wide) -> Result<Vec<Wide>, String> {
    if num::is_zero(prime) {
        return Err(String::from("the field modulus is zero"));
    }
    if prime[0] & 3 != 1 {
        return Err(String::from(
            "p is not 1 mod 4: no complex-multiplication structure",
        ));
    }
    let params = MontParams::<{ num::WIDE }>::new(*prime)
        .map_err(|err| format!("field setup failed: {}", err.message()))?;
    // sqrt(-1) in the Montgomery domain; the smaller plain root feeds the
    // Euclidean descent.
    let minus_one = fe::Fe::<{ num::WIDE }>::from_limbs(params.one_plain()).neg(params.modulus());
    let root = sqrt_fe(&minus_one, &params)
        .ok_or_else(|| String::from("square root of -1 failed (p composite?)"))?;
    let root_full = *params.from_mont(&root).limbs();
    let (complement, _) = sub(prime, &root_full);
    let root_min = if cmp(&root_full, &complement) == Ordering::Less {
        root_full
    } else {
        complement
    };
    // Cornacchia: the Euclidean sequence on (prime, root_min) stops at the
    // first value below isqrt(prime) — one leg of prime = u^2 + v^2.
    let bound = isqrt(prime);
    let mut dividend = *prime;
    let mut divisor = root_min;
    while cmp(&divisor, &bound) == Ordering::Greater {
        let (_, rem) = divmod(&dividend, &divisor);
        dividend = divisor;
        divisor = rem;
        if num::is_zero(&divisor) {
            return Err(String::from(
                "two-square decomposition failed (p composite?)",
            ));
        }
    }
    // The other leg and the representation check: leg^2 + other^2 == prime.
    let sq = mul_wide(&divisor, &divisor);
    let mut prime16 = [0_u64; 16];
    for (slot, limb) in prime16.iter_mut().zip(prime.iter()) {
        *slot = *limb;
    }
    let mut borrow = false;
    for pos in 0..16 {
        let (value, next_borrow) = prime16[pos].borrowing_sub(sq[pos], borrow);
        prime16[pos] = value;
        borrow = next_borrow;
    }
    if borrow {
        return Err(String::from("two-square decomposition inconsistent"));
    }
    let mut rest = zero();
    for (slot, limb) in rest.iter_mut().zip(prime16.iter()) {
        *slot = *limb;
    }
    let other = isqrt(&rest);
    let check = mul_wide(&other, &other);
    if check != prime16 {
        return Err(String::from("two-square decomposition inconsistent"));
    }
    // Exactly one leg is odd (p = 1 mod 4); the primary leg is the odd
    // one, signed to 1 mod 4.
    let odd_count = usize::from(divisor[0] & 1 == 1) + usize::from(other[0] & 1 == 1);
    if odd_count != 1 {
        return Err(String::from("two-square decomposition parity failure"));
    }
    let odd = if divisor[0] & 1 == 1 { divisor } else { other };
    let doubled = shl_bits(&odd, 1);
    let (plus_one, over) = add(prime, &small(1));
    if over {
        return Err(String::from("p + 1 overflows the limb width"));
    }
    let (minus_side, under) = sub(&plus_one, &doubled);
    let (plus_side, over2) = add(&plus_one, &doubled);
    // Candidate orientation by the primary congruence: u = 1 mod 4 gives
    // p + 1 - 2u first; an odd leg = 3 mod 4 means the primary
    // representative is its negation, flipping the pair.
    let minus_first = odd[0] & 3 == 1;
    let mut out = Vec::new();
    for (value, bad, primary) in [
        (minus_side, under, minus_first),
        (plus_side, over2, !minus_first),
    ] {
        if !bad && primary {
            out.push(value);
        }
    }
    for (value, bad, primary) in [
        (minus_side, under, !minus_first),
        (plus_side, over2, minus_first),
    ] {
        if !bad && !primary {
            out.push(value);
        }
    }
    if out.is_empty() {
        return Err(String::from(
            "both group-order candidates fall outside the limb width",
        ));
    }
    Ok(out)
}

/// `divisor > 0` divides `value`.
pub(crate) fn divisible(value: &Wide, divisor: &Wide) -> bool {
    if num::is_zero(divisor) {
        return false;
    }
    if cmp(value, divisor) == Ordering::Less {
        return num::is_zero(value);
    }
    let (_, rem) = divmod(value, divisor);
    num::is_zero(&rem)
}

/// The significant little-endian limb slice of a wide value (empty for
/// zero): the scalar view a caller multiplies by. The kills probe uses
/// this; the slice itself lives behind this module's bounds discipline.
pub(crate) fn probe_limbs(value: &Wide) -> &[u64] {
    if num::is_zero(value) {
        return &[];
    }
    let width = num::width_of(value).unwrap_or(0);
    &value[..width]
}

// ---------- cofactor stripping ----------

/// Divides every sieve prime out of `order`, returning the remaining
/// cofactor and the primes that divided it with their multiplicities.
fn strip_small(order: &Wide) -> (Wide, Vec<(u64, u32)>) {
    let mut m = *order;
    let mut hits: Vec<(u64, u32)> = Vec::new();
    for prime in num::trial_primes() {
        let d = u64::from(*prime);
        let mut exponent = 0_u32;
        loop {
            let (q, rem) = divmod_small(&m, d);
            if rem != 0 {
                break;
            }
            m = q;
            exponent += 1;
        }
        if exponent > 0 {
            hits.push((d, exponent));
        }
        if num::is_zero(&m) || num::eq_wide(&m, &small(1)) {
            break;
        }
    }
    (m, hits)
}

// ---------- ECM factoring ----------

/// A residue of the cofactor modulus, Montgomery domain.
type Residue = fe::Fe<{ num::WIDE }>;

/// The Montgomery context of the cofactor modulus.
type Ring = MontParams<{ num::WIDE }>;

/// A point of a Montgomery curve `B y^2 = x^3 + A x^2 + x` in x-only
/// projective form `(X : Z)`; `Z = 0` modulo a prime factor is the point
/// at infinity over that factor.
#[derive(Copy, Clone)]
struct XZ {
    x: Residue,
    z: Residue,
}

/// x-only doubling with `a24 = (A + 2) / 4`: 2 squarings, 3 multiplies.
fn x_double(pt: &XZ, a24: &Residue, ring: &Ring) -> XZ {
    let plus = ring.sqr(ring.add(&pt.x, &pt.z));
    let minus = ring.sqr(ring.sub(&pt.x, &pt.z));
    let cross = ring.sub(&plus, &minus);
    XZ {
        x: ring.mul(&plus, &minus),
        z: ring.mul(&cross, &ring.add(&minus, &ring.mul(a24, &cross))),
    }
}

/// x-only differential addition: `lhs + rhs` given `base = lhs - rhs`.
/// 2 squarings, 4 multiplies.
fn x_add(lhs: &XZ, rhs: &XZ, base: &XZ, ring: &Ring) -> XZ {
    let left = ring.mul(&ring.add(&lhs.x, &lhs.z), &ring.sub(&rhs.x, &rhs.z));
    let right = ring.mul(&ring.sub(&lhs.x, &lhs.z), &ring.add(&rhs.x, &rhs.z));
    XZ {
        x: ring.mul(&base.z, &ring.sqr(ring.add(&left, &right))),
        z: ring.mul(&base.x, &ring.sqr(ring.sub(&left, &right))),
    }
}

/// `k * pt` for `k >= 1` by the Montgomery ladder (the pair
/// `(j * pt, (j + 1) * pt)` differs by `pt` throughout, which is what the
/// differential addition needs).
fn x_mul(k: u64, pt: &XZ, a24: &Residue, ring: &Ring) -> XZ {
    let mut low = *pt;
    let mut high = x_double(pt, a24, ring);
    let top = 63_u32.saturating_sub(k.leading_zeros());
    for bit in (0..top).rev() {
        if (k >> bit) & 1 == 1 {
            low = x_add(&low, &high, pt, ring);
            high = x_double(&high, a24, ring);
        } else {
            high = x_add(&low, &high, pt, ring);
            low = x_double(&low, a24, ring);
        }
    }
    low
}

/// What a stage-1 checkpoint says about the running `Z`.
enum Checkpoint {
    /// `gcd(Z, m) = 1`: nothing yet, keep going.
    Coprime,
    /// A proper factor of the modulus.
    Factor(Wide),
    /// `gcd(Z, m) = m`: every prime factor surfaced in one window; this
    /// curve cannot separate them.
    Whole,
}

/// The gcd checkpoint on a running point.
fn checkpoint(pt: &XZ, modulus: &Wide) -> Checkpoint {
    let common = gcd(*pt.z.limbs(), *modulus);
    if cmp(&common, &small(1)) != Ordering::Greater {
        Checkpoint::Coprime
    } else if cmp(&common, modulus) == Ordering::Less {
        Checkpoint::Factor(common)
    } else {
        Checkpoint::Whole
    }
}

/// One ECM curve, stage 1 to `b1`: a random curve and point (both drawn
/// from the curve index, so the run is reproducible), multiplied by every
/// prime power `<= b1`, with gcd checkpoints along the way. `None` when
/// the curve finds nothing, cannot separate the factors, or another
/// worker has already won.
fn ecm_curve(
    ring: &Ring,
    modulus: &Wide,
    index: u64,
    b1: u32,
    found: &std::sync::atomic::AtomicBool,
) -> Option<Wide> {
    let mut stream = seed_state(index, u64::from(b1));
    let a24 = ring.to_mont(&Residue::from_limbs(wide_from_rng(&mut stream)));
    let start = ring.to_mont(&Residue::from_limbs(wide_from_rng(&mut stream)));
    let mut pt = XZ {
        x: start,
        z: ring.r1(),
    };
    let bound = u64::from(b1);
    let mut since = 0_u32;
    for prime in num::trial_primes() {
        let q = u64::from(*prime);
        if q > bound {
            break;
        }
        // The largest power of q within the bound (q, bound < 2^32: the
        // products stay far inside u64).
        let mut power = q;
        while power * q <= bound {
            power *= q;
        }
        pt = x_mul(power, &pt, &a24, ring);
        since += 1;
        if since == ECM_CHECK_EVERY {
            since = 0;
            match checkpoint(&pt, modulus) {
                Checkpoint::Coprime => {}
                Checkpoint::Factor(factor) => return Some(factor),
                Checkpoint::Whole => return None,
            }
            if found.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
        }
    }
    match checkpoint(&pt, modulus) {
        Checkpoint::Factor(factor) => Some(factor),
        Checkpoint::Coprime | Checkpoint::Whole => None,
    }
}

/// The `B1` bound of curve `index` in the schedule; `None` past its end.
fn level_of(index: u64) -> Option<u32> {
    let mut end = 0_u64;
    for (b1, curves) in ECM_LEVELS {
        end += u64::from(curves);
        if index < end {
            return Some(b1);
        }
    }
    None
}

/// One ECM worker: takes curve indices off the shared counter until a
/// factor is published or the schedule runs out.
fn ecm_worker(
    ring: &Ring,
    modulus: &Wide,
    next: &std::sync::atomic::AtomicU64,
    found: &std::sync::atomic::AtomicBool,
    winner: &std::sync::Mutex<Option<Wide>>,
) {
    use std::sync::atomic::Ordering as AtomicOrdering;
    while !found.load(AtomicOrdering::Relaxed) {
        let index = next.fetch_add(1, AtomicOrdering::Relaxed);
        let Some(b1) = level_of(index) else {
            return;
        };
        if let Some(factor) = ecm_curve(ring, modulus, index, b1, found) {
            if !found.swap(true, AtomicOrdering::SeqCst)
                && let Ok(mut slot) = winner.lock()
            {
                *slot = Some(factor);
            }
            return;
        }
    }
}

/// The exact square root of `m`, when `m` is a perfect square.
fn exact_sqrt(m: &Wide) -> Option<Wide> {
    let root = isqrt(m);
    let square = mul_wide(&root, &root);
    let (low, high) = square.split_at(num::WIDE);
    (low == m.as_slice() && num::is_zero(high)).then_some(root)
}

/// A proper factor of the odd composite `m`: its square root when `m` is
/// a perfect square, an ECM factor otherwise. The square case is not an
/// optimization — ECM cannot split a prime power. Once the point is at
/// infinity modulo the prime, the very next ladder steps square that
/// zero, so every checkpoint sees the whole modulus. Prime cubes and
/// higher powers above the sieve bound are not handled and end in the
/// caller's "could not split" refusal.
fn split(m: &Wide, jobs: NonZeroUsize) -> Option<Wide> {
    exact_sqrt(m).or_else(|| ecm_factor(m, jobs))
}

/// A proper factor of the odd composite `m` (no prime factor below the
/// sieve bound) by ECM, `jobs` workers over one shared curve schedule.
/// `None` when the schedule ran out first: every prime factor of `m` is
/// then beyond the reach of the last level with overwhelming probability.
/// Which factor comes back can depend on thread timing; the order
/// derivation built on top of it does not.
fn ecm_factor(m: &Wide, jobs: NonZeroUsize) -> Option<Wide> {
    let ring = Ring::new(*m).ok()?;
    let next = std::sync::atomic::AtomicU64::new(0);
    let found = std::sync::atomic::AtomicBool::new(false);
    let winner = std::sync::Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..jobs.get() {
            let (ring, next, found, winner) = (&ring, &next, &found, &winner);
            let _worker = scope.spawn(move || ecm_worker(ring, m, next, found, winner));
        }
    });
    winner
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// splitmix64 (public-domain mixer; wrapping ops are the algorithm).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE6_54C5);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A fresh stream state for `(curve index, level)`.
fn seed_state(idx: u64, attempt: u64) -> u64 {
    let mut state = DERIVE_SEED ^ idx.rotate_left(32) ^ attempt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let _ = splitmix64(&mut state);
    splitmix64(&mut state)
}

/// Eight fresh limbs from the stream.
fn wide_from_rng(state: &mut u64) -> Wide {
    let mut out = zero();
    for slot in &mut out {
        *slot = splitmix64(state);
    }
    out
}

// ---------- the derivation driver ----------

/// A derived subgroup order with its prime factorization.
pub(crate) struct Derived {
    /// The exact order of the generator.
    pub(crate) order: Wide,
    /// `(prime, exponent)` pairs with `prod prime^exponent == order`,
    /// ascending by prime.
    pub(crate) factors: Vec<(Wide, u32)>,
}

/// Adds one occurrence of `prime` to a factor list.
fn record(factors: &mut Vec<(Wide, u32)>, prime: Wide) {
    if let Some(entry) = factors
        .iter_mut()
        .find(|entry| num::eq_wide(&entry.0, &prime))
    {
        entry.1 += 1;
    } else {
        factors.push((prime, 1));
    }
}

/// Derives the exact order of the generator over the prime field `p`,
/// with its factorization. `kills` is the caller's `s * G == infinity`
/// probe; every claim about the generator goes through it.
///
/// The group order is the CM candidate that annihilates the generator.
/// From there the order is found by descent: each prime factor is divided
/// out while the quotient still annihilates the generator. A prime kept
/// at any point stays necessary to the end (a later, smaller annihilator
/// divides the one it was tested against), so the result is the exact
/// order. The unfactored cofactor is split by ECM only where the
/// generator's order reaches into it.
///
/// # Errors
///
/// A human-readable reason string for every failure mode (no CM
/// structure, no candidate annihilating the generator, a cofactor the
/// order reaches into that ECM cannot split); the caller maps it onto the
/// error taxonomy.
pub(crate) fn derive_order(
    p: &Wide,
    jobs: NonZeroUsize,
    kills: &mut dyn FnMut(&Wide) -> bool,
) -> Result<Derived, String> {
    let group = group_orders(p)?
        .into_iter()
        .find(|candidate| kills(candidate))
        .ok_or_else(|| String::from("no group-order candidate annihilates the generator"))?;
    let (cofactor, smalls) = strip_small(&group);
    let mut order = group;
    let mut factors: Vec<(Wide, u32)> = Vec::new();
    // The sieve primes: fully known, descend each by its multiplicity.
    for (q, exponent) in smalls {
        let mut kept = exponent;
        while kept > 0 {
            let (reduced, _) = divmod_small(&order, q);
            if !kills(&reduced) {
                break;
            }
            order = reduced;
            kept -= 1;
        }
        if kept > 0 {
            factors.push((small(q), kept));
        }
    }
    // The cofactor: parts of unknown structure, each dividing `order`.
    let mut pending: Vec<Wide> = Vec::new();
    if cmp(&cofactor, &small(1)) == Ordering::Greater {
        pending.push(cofactor);
    }
    while let Some(part) = pending.pop() {
        let (reduced, _) = divmod(&order, &part);
        if kills(&reduced) {
            // The generator's order does not reach into this part.
            order = reduced;
            continue;
        }
        if num::looks_prime(&part) {
            record(&mut factors, part);
            continue;
        }
        let Some(factor) = split(&part, jobs) else {
            return Err(format!(
                "the generator's order reaches into a {}-bit composite cofactor of the group order that ECM could not split",
                bit_len(&part)
            ));
        };
        let (rest, _) = divmod(&part, &factor);
        // The larger remainder goes on top: it is the part most likely to
        // drop whole, before any more factoring.
        pending.push(factor);
        pending.push(rest);
    }
    factors.sort_by(|lhs, rhs| cmp(&lhs.0, &rhs.0));
    Ok(Derived { order, factors })
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::cast_possible_truncation,
        reason = "the reference kernels split u128 products into 64-bit limbs by hand; the low-half casts are the point of the test"
    )]
    use super::*;

    /// Reference u128 arithmetic against small limb patterns.
    fn wide_of_u128(v: u128) -> Wide {
        let mut w = zero();
        w[0] = v as u64;
        w[1] = (v >> 64) as u64;
        w
    }

    #[test]
    fn add_sub_roundtrip_matches_u128_reference() {
        for (lhs, rhs) in [(1_u128, 2), (0xFFFF_FFFF_FFFF_FFFF, 1), (1_u128 << 100, 7)] {
            let wa = wide_of_u128(lhs);
            let wb = wide_of_u128(rhs);
            let (sum, over) = add(&wa, &wb);
            assert!(!over || lhs.checked_add(rhs).is_none());
            // the wrapped u128 sum is exactly the low 128 bits the wide
            // kernel must produce (the carry flag covers the rest)
            let expect = lhs.wrapping_add(rhs);
            assert_eq!(sum, wide_of_u128(expect));
            let (diff, under) = sub(&wa, &wb);
            assert_eq!(under, rhs > lhs);
            if rhs <= lhs {
                assert_eq!(diff, wide_of_u128(lhs - rhs));
            }
        }
    }

    #[test]
    fn shl_shr_bits_are_exact_transports() {
        let mut w = zero();
        w[0] = 0x0123_4567_89AB_CDEF;
        w[3] = 0xFEDC_BA98_7654_3210;
        for k in [0_usize, 1, 7, 63, 64, 65, 191, 511] {
            let up = shl_bits(&w, k);
            let down = shr_bits(&up, k);
            // bits lost to the width are exactly the ones shifted out
            let lost_up = if k == 0 {
                false
            } else {
                shr_bits(&w, 512 - k) != zero()
            };
            if !lost_up {
                assert_eq!(down, w, "k = {k}");
            }
        }
        assert_eq!(shr_bits(&w, 512), zero());
        assert_eq!(shl_bits(&w, 512), zero());
    }

    #[test]
    fn bit_len_and_ctz_match_reference() {
        let mut w = zero();
        w[0] = 1;
        assert_eq!(bit_len(&w), 1);
        assert_eq!(ctz(&w), 0);
        w[0] = 0;
        w[2] = 1_u64 << 40;
        assert_eq!(bit_len(&w), 169);
        assert_eq!(ctz(&w), 168);
        assert_eq!(bit_len(&zero()), 0);
        assert_eq!(ctz(&zero()), 512);
    }

    #[test]
    fn mul_wide_matches_u128_reference() {
        let a = wide_of_u128(0x1234_5678_9ABC_DEF0_DEAD_BEEF_CAFE_F00D);
        let b = wide_of_u128(0x0F0E_0D0C_0B0A_0908_1234_5678_9ABC_DEF0);
        let out = mul_wide(&a, &b);
        // limb 0 of the product is the low limb of a0*b0 alone
        let prod = u128::from(a[0]) * u128::from(b[0]);
        assert_eq!(out[0], (prod & 0xFFFF_FFFF_FFFF_FFFF) as u64);
        // limb 1 is the low limb of the bit-64 column: a0*b1 + a1*b0
        // plus the high limb of a0*b0 (no other term reaches below bit
        // 128; the wrapped sum is the column's low 128 bits)
        let cross = (u128::from(a[0]) * u128::from(b[1]))
            .wrapping_add(u128::from(a[1]) * u128::from(b[0]))
            .wrapping_add(prod >> 64);
        assert_eq!(out[1], (cross & 0xFFFF_FFFF_FFFF_FFFF) as u64);
        // small-value full-product case: the whole product fits u128, so
        // every limb and the zero tail are exact (the operands are sized
        // so column 0 carries into column 1, which carries into column 2)
        let mut small_a = zero();
        small_a[0] = 0x0000_FFFF_FFFF_FFFF;
        let mut small_b = zero();
        small_b[0] = 0x0002_0000;
        small_b[1] = 0x0000_7FFF;
        let full = mul_wide(&small_a, &small_b);
        let expect_full = ((u128::from(small_a[0]) * u128::from(small_b[1])) << 64)
            .wrapping_add(u128::from(small_a[0]) * u128::from(small_b[0]));
        assert_eq!(full[0], (expect_full & 0xFFFF_FFFF_FFFF_FFFF) as u64);
        assert_eq!(
            u128::from(full[1]) + (u128::from(full[2]) << 64),
            expect_full >> 64
        );
        assert!(
            full.iter().skip(3).all(|limb| *limb == 0),
            "the product spans exactly 3 limbs"
        );
    }

    /// Reference floor(sqrt) on u128 (binary digit-by-digit; exact).
    fn isqrt_u128(mut v: u128) -> u128 {
        if v == 0 {
            return 0;
        }
        let mut bit = 1_u128 << 126;
        while bit > v {
            bit >>= 2;
        }
        let mut root = 0_u128;
        while bit != 0 {
            if v >= root + bit {
                v -= root + bit;
                root = (root >> 1) + bit;
            } else {
                root >>= 1;
            }
            bit >>= 2;
        }
        root
    }

    /// Reference Euclid on u128.
    fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }

    #[test]
    fn isqrt_matches_reference_on_squares_and_neighbors() {
        for v in [
            0_u128,
            1,
            3,
            4,
            8,
            9,
            15,
            16,
            255,
            256,
            1_u128 << 100,
            (1_u128 << 100) + 12345,
        ] {
            let w = wide_of_u128(v);
            let root = isqrt(&w);
            let expect = isqrt_u128(v);
            assert_eq!(root, wide_of_u128(expect), "isqrt({v})");
        }
        // a genuinely wide square: (2^200 - 12345)^2 spans 5 limbs
        let mut base = zero();
        base[3] = 0xFFFF_FFFF_FFFF_FFFF;
        base[2] = 1_u64 << 32;
        let root_expect = sub(&base, &wide_of_u128(12345)).0;
        let sq = mul_wide(&root_expect, &root_expect);
        let mut sq8 = zero();
        let mut carry = 0_u64;
        for pos in 0..8 {
            let t = u128::from(sq[pos]) + u128::from(carry);
            sq8[pos] = t as u64;
            carry = (t >> 64) as u64;
        }
        assert!(bit_len(&sq8) > 300, "square must be wide");
        assert_eq!(isqrt(&sq8), root_expect, "wide square root");
    }

    #[test]
    fn divmod_matches_reference() {
        // small reference values via u128
        for (dividend, divisor) in [
            (12345_u128, 67),
            (0xFFFF_FFFF_FFFF_FFFF, 0x1000),
            (1_u128 << 90, 1_u128 << (40 + 3)),
        ] {
            let lhs = wide_of_u128(dividend);
            let rhs = wide_of_u128(divisor);
            let (quotient, remainder) = divmod(&lhs, &rhs);
            if let (Some(expect_quotient), Some(expect_remainder)) =
                (dividend.checked_div(divisor), dividend.checked_rem(divisor))
            {
                assert_eq!(
                    quotient,
                    wide_of_u128(expect_quotient),
                    "quotient {dividend}/{divisor}"
                );
                assert_eq!(
                    remainder,
                    wide_of_u128(expect_remainder),
                    "remainder {dividend}/{divisor}"
                );
            }
        }
        // zero and identity cases
        let (quotient, remainder) = divmod(&zero(), &wide_of_u128(7));
        assert_eq!((quotient, remainder), (zero(), zero()));
        let (quotient, remainder) = divmod(&wide_of_u128(7), &wide_of_u128(7));
        assert_eq!(quotient, wide_of_u128(1));
        assert_eq!(remainder, zero());
    }

    #[test]
    fn divmod_small_matches_mod_small() {
        for a in [0_u64, 1, 61, 0xFFFF_FFFF] {
            for d in [1_u64, 2, 3, 97, 999_983] {
                let w = wide_of_u128(u128::from(a));
                let (q, rem) = divmod_small(&w, d);
                assert_eq!(rem, a % d, "rem {a}/{d}");
                if a % d == 0 {
                    assert_eq!(q, wide_of_u128(u128::from(a / d)));
                }
            }
        }
        // the sieve remainder must agree with num::mod_small
        let w = wide_of_u128(123_456_789_012_345_678);
        let (_, rem) = divmod_small(&w, 999_983);
        assert_eq!(rem, num::mod_small(&w, 999_983));
    }

    #[test]
    fn gcd_matches_reference() {
        for (lhs, rhs) in [
            (0_u128, 5),
            (5, 0),
            (12, 18),
            (2_u128 << 64, 3_u128 << 63),
            (999_983, 123_457),
        ] {
            let wa = wide_of_u128(lhs);
            let wb = wide_of_u128(rhs);
            let found = gcd(wa, wb);
            let expect = gcd_u128(lhs, rhs);
            if expect > 0 {
                assert_eq!(found, wide_of_u128(expect), "gcd({lhs}, {rhs})");
            }
        }
    }

    #[test]
    fn divmod_is_exact_inverse_of_mul() {
        // random-ish wide values via splitmix64
        let mut state = 0xABCD_1234_DEAD_BEEF_u64;
        let lhs = wide_from_rng(&mut state);
        let mut divisor_value = wide_from_rng(&mut state);
        divisor_value[7] = 0; // keep the divisor well inside the width
        if num::is_zero(&divisor_value) {
            return;
        }
        let (quotient, remainder) = divmod(&lhs, &divisor_value);
        // lhs == quotient*divisor + remainder (as 16-limb arithmetic)
        let product = mul_wide(&quotient, &divisor_value);
        let mut acc = [0_u64; 16];
        let mut carry = 0_u128;
        for pos in 0..16 {
            let total = u128::from(product[pos])
                + u128::from(remainder.get(pos).copied().unwrap_or(0))
                + carry;
            acc[pos] = total as u64;
            carry = total >> 64;
        }
        let mut lhs16 = [0_u64; 16];
        for (slot, limb) in lhs16.iter_mut().zip(lhs.iter()) {
            *slot = *limb;
        }
        assert_eq!(acc, lhs16, "lhs == quotient*divisor + remainder");
        assert!(
            cmp(&remainder, &divisor_value) == Ordering::Less,
            "remainder < divisor"
        );
    }

    /// `(X1 : Z1) == (X2 : Z2)` as projective x-coordinates.
    fn same_x(lhs: &XZ, rhs: &XZ, ring: &Ring) -> bool {
        ring.mul(&lhs.x, &rhs.z) == ring.mul(&rhs.x, &lhs.z)
    }

    #[test]
    fn x_mul_composes_and_fixes_the_unit_multiple() {
        // 2^61 - 1 is prime: a field, so every curve operation is exact.
        let ring = Ring::new(wide_of_u128((1_u128 << 61) - 1)).expect("odd modulus");
        let mut state = 0x00EC_3141_5926_u64;
        let a24 = ring.to_mont(&Residue::from_limbs(wide_of_u128(u128::from(
            splitmix64(&mut state) >> 4,
        ))));
        let start = ring.to_mont(&Residue::from_limbs(wide_of_u128(u128::from(
            splitmix64(&mut state) >> 4,
        ))));
        let pt = XZ {
            x: start,
            z: ring.r1(),
        };
        assert!(
            same_x(&x_mul(1, &pt, &a24, &ring), &pt, &ring),
            "1 * P == P"
        );
        assert!(
            same_x(
                &x_mul(2, &pt, &a24, &ring),
                &x_double(&pt, &a24, &ring),
                &ring
            ),
            "2 * P is the doubling"
        );
        for (lhs, rhs) in [(2_u64, 3_u64), (3, 2), (5, 7), (64, 3), (97, 1021)] {
            let direct = x_mul(lhs * rhs, &pt, &a24, &ring);
            let staged = x_mul(rhs, &x_mul(lhs, &pt, &a24, &ring), &a24, &ring);
            assert!(
                same_x(&direct, &staged, &ring),
                "({lhs} * {rhs}) * P == {rhs} * ({lhs} * P)"
            );
        }
    }

    #[test]
    fn level_of_walks_the_schedule() {
        assert_eq!(level_of(0), Some(1 << 10));
        assert_eq!(level_of(15), Some(1 << 10));
        assert_eq!(level_of(16), Some(1 << 12));
        let total: u64 = ECM_LEVELS
            .iter()
            .map(|(_, curves)| u64::from(*curves))
            .sum();
        assert_eq!(level_of(total - 1), Some(1 << 18));
        assert_eq!(level_of(total), None);
    }

    #[test]
    fn strip_small_keeps_multiplicities() {
        // 1040 = 2^4 * 5 * 13 strips to nothing.
        let (rest, hits) = strip_small(&wide_of_u128(1040));
        assert_eq!(rest, wide_of_u128(1));
        assert_eq!(hits, vec![(2, 4), (5, 1), (13, 1)]);
        // 3^2 * 1000003: the prime above the sieve survives.
        let (rest, hits) = strip_small(&wide_of_u128(9 * 1_000_003));
        assert_eq!(rest, wide_of_u128(1_000_003));
        assert_eq!(hits, vec![(3, 2)]);
    }

    #[test]
    fn ecm_splits_composites_above_the_sieve() {
        let jobs = NonZeroUsize::MIN;
        for (lhs, rhs) in [
            (1_000_003_u128, 1_000_033_u128),
            (16_366_661, 204_171_641),
            (1_000_003, 3_230_436_697),
        ] {
            let modulus = wide_of_u128(lhs * rhs);
            let factor =
                ecm_factor(&modulus, jobs).unwrap_or_else(|| panic!("no factor of {lhs} * {rhs}"));
            assert!(
                factor == wide_of_u128(lhs) || factor == wide_of_u128(rhs),
                "a proper prime factor of {lhs} * {rhs}"
            );
        }
        // A prime square goes through the exact root, not ECM.
        let square = wide_of_u128(1_000_003 * 1_000_003);
        assert_eq!(exact_sqrt(&square), Some(wide_of_u128(1_000_003)));
        assert_eq!(split(&square, jobs), Some(wide_of_u128(1_000_003)));
        assert_eq!(exact_sqrt(&wide_of_u128(1_000_003 * 1_000_033)), None);
    }

    /// The derivation against a generator of known order: `s * G` is the
    /// identity exactly when the order divides `s`.
    fn derive_simulated(p: u128, order: u128) -> Derived {
        let target = wide_of_u128(order);
        derive_order(&wide_of_u128(p), NonZeroUsize::MIN, &mut |scalar: &Wide| {
            divisible(scalar, &target)
        })
        .unwrap_or_else(|err| panic!("p = {p}, order {order}: {err}"))
    }

    #[test]
    fn descent_finds_exact_prime_and_composite_orders() {
        // p = 1033: #E = 1040 = 2^4 * 5 * 13 (sieve primes only).
        for (order, factors) in [
            (1040_u128, vec![(2_u128, 4_u32), (5, 1), (13, 1)]),
            (260, vec![(2, 2), (5, 1), (13, 1)]),
            (13, vec![(13, 1)]),
            (2, vec![(2, 1)]),
            (1, vec![]),
        ] {
            let derived = derive_simulated(1033, order);
            assert_eq!(derived.order, wide_of_u128(order), "order {order}");
            let expect: Vec<(Wide, u32)> = factors
                .into_iter()
                .map(|(prime, exponent)| (wide_of_u128(prime), exponent))
                .collect();
            assert_eq!(derived.factors, expect, "factors of {order}");
        }
        // p = 4349: #E = 4436 = 2^2 * 1109.
        let derived = derive_simulated(4349, 1109);
        assert_eq!(
            (derived.order, derived.factors),
            (wide_of_u128(1109), vec![(wide_of_u128(1109), 1)])
        );
    }

    #[test]
    fn descent_reaches_into_the_cofactor_only_where_the_order_does() {
        // Fixture C of the order tests: the cofactor of #E holds a 26-bit
        // decoy prime, the 32-bit prime 3230436697, and a large rest.
        // Orders built from the two mid-size primes force the ECM split:
        // whatever the order does not need must be dropped, the rest kept.
        let p = num::parse_any("1534559458514931611661912872659127617074409").expect("constant");
        let group =
            num::parse_any("1534559458514931611660264520520512256648400").expect("constant");
        let (cofactor, _) = strip_small(&group);
        let big = wide_of_u128(3_230_436_697);
        assert!(
            divisible(&cofactor, &big),
            "the constructed order sits in the cofactor"
        );
        let (without_big, _) = divmod(&cofactor, &big);
        let decoy = ecm_factor(&without_big, NonZeroUsize::MIN).expect("the decoy prime");
        assert!(num::looks_prime(&decoy), "the decoy is prime");
        for target in [big, decoy, {
            let product = mul_wide(&big, &decoy);
            let mut low = zero();
            low.copy_from_slice(&product[..num::WIDE]);
            low
        }] {
            let derived = derive_order(&p, NonZeroUsize::MIN, &mut |scalar: &Wide| {
                divisible(scalar, &target)
            })
            .unwrap_or_else(|err| panic!("{err}"));
            assert_eq!(derived.order, target);
            let product = derived
                .factors
                .iter()
                .fold(wide_of_u128(1), |acc, (prime, exponent)| {
                    let mut out = acc;
                    for _ in 0..*exponent {
                        let wide = mul_wide(&out, prime);
                        out.copy_from_slice(&wide[..num::WIDE]);
                    }
                    out
                });
            assert_eq!(
                product, target,
                "the factor list multiplies back to the order"
            );
            assert!(
                derived
                    .factors
                    .iter()
                    .all(|(prime, _)| num::looks_prime(prime)),
                "every listed factor is prime"
            );
        }
    }

    #[test]
    fn group_orders_rejects_non_cm_moduli() {
        let mut w = zero();
        w[0] = 7; // 3 mod 4
        assert!(group_orders(&w).is_err());
        assert!(group_orders(&zero()).is_err());
    }
}
