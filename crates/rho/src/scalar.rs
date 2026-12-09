//! Coefficient arithmetic modulo the subgroup order `n`.
//!
//! `n < 2^64` throughout, so scalars are single `u64`s and every
//! operation is a `u64`/`u128` carry chain that is overflow-free by
//! construction — the mod-`n` adders use explicit carry selection, the
//! multiply reduces a `u128` product, and the inverse is a binary extended
//! GCD in `i128` scratch. All functions are total; only the inverse can
//! fail (a non-coprime operand), which the collision path treats as the
//! reference's degenerate skip.

/// `a + b mod n` for `a, b < n`. One carry-select: the sum of two residues
/// is `< 2n < 2^65`, so a single conditional subtract of `n` suffices (the
/// carried case subtracts modulo `2^64`, which is exact because the true
/// sum minus `n` still fits).
#[must_use]
pub fn add_n(a: u64, b: u64, n: u64) -> u64 {
    let (s, carry) = a.carrying_add(b, false);
    if carry || s >= n {
        s.wrapping_sub(n)
    } else {
        s
    }
}

/// `a − b mod n` for `a, b < n` (mirror of [`add_n`]).
#[must_use]
pub fn sub_n(a: u64, b: u64, n: u64) -> u64 {
    let (d, borrow) = a.borrowing_sub(b, false);
    if borrow { d.wrapping_add(n) } else { d }
}

/// `a · b mod n` for `a, b < n` via the exact `u128` product. The hot-path
/// uses are the two μ multiplies per automorphism canonicalization;
/// the u128 remainder is the compiler's divide sequence.
#[must_use]
pub fn mul_n(a: u64, b: u64, n: u64) -> u64 {
    let prod = u128::from(a) * u128::from(b);
    let rem = prod % u128::from(n);
    // rem < n < 2^64: the narrowing never loses a bit.
    u64::try_from(rem).unwrap_or(u64::MAX)
}

/// The modular inverse of `a` mod `n` by binary extended GCD, `None` when
/// `a` shares a factor with `n` (or is zero). The collision resolver maps
/// `None` to the degenerate-pair skip, matching the reference.
#[must_use]
pub fn inv_n(a: u64, n: u64) -> Option<u64> {
    if a == 0 || n == 0 {
        return None;
    }
    // Iterative ext-GCD in i128 scratch: |t| stays < n, products < n² < 2^128.
    let (mut old_r, mut r) = (i128::from(a), i128::from(n));
    let (mut old_s, mut s) = (1_i128, 0_i128);
    while r != 0 {
        let quot = old_r / r;
        let (nr, ns) = (old_r - quot * r, old_s - quot * s);
        old_r = r;
        r = nr;
        old_s = s;
        s = ns;
    }
    if old_r != 1 {
        return None; // gcd(a, n) != 1
    }
    let inv = if old_s < 0 {
        old_s + i128::from(n)
    } else {
        old_s
    };
    // inv < n < 2^64: the narrowing never loses a bit.
    Some(u64::try_from(inv).unwrap_or(0))
}

/// Integer square root (Newton, monotone from the floating estimate): the
/// `√n` of the expected-cost model `1.25·√n`. Exact for
/// every `u64`.
#[must_use]
pub fn isqrt(x: u64) -> u64 {
    if x < 2 {
        return x;
    }
    let mut g = x.max(1) / 2 + 1;
    loop {
        let q = x / g;
        let nxt = u64::midpoint(g, q);
        if nxt >= g {
            return g;
        }
        g = nxt;
    }
}

/// The distinguished-point bit count `t`: `clamp(bitlen(n)/2 − 13, 12, 26)`
/// by default, or the `--dp-bits` override clamped to `4..=64`; either way
/// capped at `bitlen(n)/2 − 2`. The cap keeps the DP spacing a factor of
/// four or more below `sqrt(n)`: past it a subgroup can hold too few
/// distinguished points for any walk to reach one — none at all for small
/// orders — and the run never terminates.
#[must_use]
pub fn dp_bits(n: u64, dp_bits_override: Option<u32>) -> u32 {
    let bits = 64 - n.leading_zeros();
    let wanted = dp_bits_override.map_or_else(
        || (bits / 2).saturating_sub(13).clamp(12, 26),
        |t| t.clamp(4, 64),
    );
    wanted.min((bits / 2).saturating_sub(2))
}

/// The low-`t`-bit mask of the DP predicate; `t = 64` saturates to the full
/// word (the shift `1 << 64` would otherwise overflow).
#[must_use]
pub fn dp_mask(t: u32) -> u64 {
    if t >= 64 { u64::MAX } else { (1_u64 << t) - 1 }
}

#[cfg(test)]
mod tests {
    use super::add_n;
    use super::dp_bits;
    use super::dp_mask;
    use super::inv_n;
    use super::isqrt;
    use super::mul_n;
    use super::sub_n;
    use crate::rng::SplitMix64;

    /// u128-model oracle over a seeded stream.
    #[test]
    fn add_sub_mul_match_u128_model() {
        let n = 61_760_995_553_426_173_u64;
        let mut s = SplitMix64::new(0xA5A5_5A5A_1234_5678);
        for _ in 0..2000 {
            let a = s.next_u64() % n;
            let b = s.next_u64() % n;
            let big = 1_u128 << 64;
            let modulus = u128::from(n);
            let widen = |v: u128| u64::try_from(v).unwrap_or(u64::MAX);
            assert_eq!(
                add_n(a, b, n),
                widen((u128::from(a) + u128::from(b)) % modulus)
            );
            let _ = big;
            assert_eq!(
                sub_n(a, b, n),
                widen((u128::from(a) + modulus - u128::from(b)) % modulus)
            );
            assert_eq!(
                mul_n(a, b, n),
                widen(u128::from(a) * u128::from(b) % modulus)
            );
        }
    }

    #[test]
    fn add_sub_wrap_paths() {
        // Values chosen to force both the carry and no-carry branches.
        let n = 0xFFFF_FFFF_FFFF_FFED_u64; // prime, near 2^64
        assert_eq!(add_n(n - 1, n - 1, n), n - 2);
        assert_eq!(add_n(0, 0, n), 0);
        assert_eq!(sub_n(0, 1, n), n - 1);
        assert_eq!(sub_n(5, 5, n), 0);
    }

    #[test]
    fn inv_n_matches_pow_reference_and_reports_coprime_failures() {
        let n = 61_760_995_553_426_173_u64;
        let mut s = SplitMix64::new(77);
        for _ in 0..500 {
            let a = s.next_u64() % n;
            let Some(inv) = inv_n(a, n) else {
                // a == 0 is the only non-invertible residue for prime n.
                assert_eq!(a, 0);
                continue;
            };
            assert_eq!(mul_n(a, inv, n), 1);
        }
        // Composite with a shared factor: gcd(6, 9) = 3.
        assert_eq!(inv_n(6, 9), None);
        assert_eq!(inv_n(0, 7), None);
        assert_eq!(inv_n(1, 7), Some(1));
    }

    #[test]
    fn isqrt_exact() {
        let sq = |v: u128| v * v;
        for x in 0_u64..10_000 {
            let r = u128::from(isqrt(x));
            assert!(
                sq(r) <= u128::from(x) && sq(r + 1) > u128::from(x),
                "isqrt({x})"
            );
        }
        // Large powers and neighbours.
        for k in [4_u32, 16, 31] {
            let v = 1_u64 << k;
            assert_eq!(isqrt(v * v - 1), v - 1);
            assert_eq!(isqrt(v * v), v);
            assert_eq!(isqrt(v * v + 1), v);
        }
        assert_eq!(isqrt(u64::MAX), 4_294_967_295);
    }

    #[test]
    fn dp_bits_reference_formula() {
        // anchor curve: bitlen 56 -> 15. Mid-size orders sit on the floor of
        // 12; small orders are capped at bitlen/2 - 2 so the subgroup still
        // holds distinguished points. The override obeys the same cap.
        let anchor = 61_760_995_553_426_173;
        assert_eq!(dp_bits(anchor, None), 15);
        assert_eq!(dp_bits((1 << 40) - 1, None), 12);
        assert_eq!(dp_bits(1 << 27, None), 12);
        assert_eq!(dp_bits((1 << 27) - 1, None), 11);
        assert_eq!(dp_bits(1109, None), 3);
        assert_eq!(dp_bits(1, None), 0);
        assert_eq!(dp_bits(anchor, Some(2)), 4);
        assert_eq!(dp_bits(anchor, Some(20)), 20);
        assert_eq!(dp_bits(anchor, Some(99)), 26);
        assert_eq!(dp_bits(1109, Some(20)), 3);
        assert_eq!(dp_mask(64), u64::MAX);
        assert_eq!(dp_mask(4), 0xF);
        assert_eq!(dp_mask(0), 0); // unreachable via the clamps; total anyway
    }
}
