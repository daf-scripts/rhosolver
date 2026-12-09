//! The automorphism constants.
//!
//! `i = z^((p-1)/4) mod p` for the smallest quadratic non-residue `z`
//! (Euler screen upward); `lambda` is a square root of `-1` mod `n` — the
//! exponent root for prime `n`, per-prime-power Hensel roots CRT-combined
//! otherwise — verified as `phi(G) = lambda G` with the `n - lambda`
//! substitution on the root-pair match. Any failure is a `String` reason
//! the caller surfaces as the plain-fallback warning.

use fe::MontParams;

use crate::num;

/// The engine-ready automorphism pair.
pub(crate) struct AutoSetup<const L: usize> {
    /// `lambda`, `lambda^2 == -1 (mod n)`, `phi = [lambda]` verified.
    pub(super) lambda: u64,
    /// `sqrt(-1) mod p`, Montgomery image.
    pub(super) i_sqrt: fe::Fe<L>,
}

/// Derives `(lambda, i)` or the plain-fallback reason. The verification
/// ladder runs on the curve actually in force (`curve_a` — the plain one
/// when the problem normalized, the true `a` on the general path).
pub(super) fn derive<const L: usize>(
    p: &MontParams<L>,
    g: &ec::Affine<L>,
    curve_a: &fe::Fe<L>,
    n: u64,
    factors: &[(u64, u32)],
) -> Result<AutoSetup<L>, String> {
    let i_sqrt = sqrt_minus_one_field::<L>(p)?;
    let lambda = lambda_mod_n(n, factors)?;
    // The order-4 check: phi(G) must be lambda G (or the root pair -lambda).
    let modulus = p.modulus();
    let phi = ec::Affine {
        x: g.x.neg(modulus),
        y: p.mul(&i_sqrt, &g.y),
    };
    for cand in [lambda, n - lambda] {
        if ec::mul_affine_a::<L>(g, &[cand], curve_a, p) == phi {
            return Ok(AutoSetup {
                lambda: cand,
                i_sqrt,
            });
        }
    }
    Err(String::from(
        "phi(G) matches neither lambda G nor -lambda G",
    ))
}

/// `i = z^((p-1)/4) mod p`, Montgomery image; `z` the smallest QNR by
/// Euler screening. Requires `p == 1 (mod 4)`.
fn sqrt_minus_one_field<const L: usize>(p: &MontParams<L>) -> Result<fe::Fe<L>, String> {
    let modulus = p.modulus();
    if modulus.first().copied().unwrap_or(0) & 3 != 1 {
        return Err(String::from(
            "field prime is 3 mod 4: no order-4 automorphism",
        ));
    }
    // Wide image of the modulus for the exponent arithmetic.
    let mut pw = [0_u64; num::WIDE];
    for (slot, limb) in pw.iter_mut().zip(modulus.iter()) {
        *slot = *limb;
    }
    // exp2 = (p-1)/2, exp4 = (p-1)/4.
    let mut exp2 = pw;
    num::dec1(&mut exp2);
    let mut exp4 = exp2;
    num::shr1(&mut exp2);
    num::shr1(&mut exp4);
    num::shr1(&mut exp4);
    // The smallest quadratic non-residue, Euler-tested upward.
    let minus_one = {
        let mut m = pw;
        num::dec1(&mut m);
        num::truncate::<L>(&m)
    };
    let mut found = None;
    for cand in 2_u64..=4096 {
        let base = p.to_mont(&fe::Fe::<L>::from_limbs(
            num::truncate::<L>(&num::small_wide(cand)).limbs_owned(),
        ));
        let leg = num::modpow_mont(p, &base, &exp2);
        // QNR <=> legendre == -1, i.e. the plain value p-1.
        if p.from_mont(&leg) == minus_one {
            found = Some(num::modpow_mont(p, &base, &exp4));
            break;
        }
    }
    found.ok_or_else(|| String::from("no quadratic non-residue below 4096 (unexpected)"))
}

/// A square root of `-1` mod `n` from the prime-power factorization: the
/// exponent root per `q == 1 (mod 4)` factor, Hensel-lifted, CRT-combined.
/// `None`-shaped impossibilities (a `3 mod 4` factor, `2^e` with `e >= 2`)
/// become the plain-fallback reason (the composite clause).
fn lambda_mod_n(n: u64, factors: &[(u64, u32)]) -> Result<u64, String> {
    // Pair-wise CRT merge over coprime prime-power moduli.
    let mut total = 0_u128;
    let mut modulus = 1_u128;
    for (q, e) in factors.iter().copied() {
        let root = match root_minus_one_prime_power(q, e) {
            Some(r) => u128::from(r),
            None => {
                return Err(if q == 2 {
                    String::from("factor 2^e (e >= 2): -1 has no square root")
                } else {
                    format!("prime factor {q} is 3 mod 4: -1 has no square root")
                });
            }
        };
        let qe = u128::checked_pow(u128::from(q), e)
            .ok_or_else(|| String::from("prime power exceeds 128 bits"))?;
        let qe64 = u64::try_from(qe).map_err(|_| String::from("prime power exceeds 64 bits"))?;
        let mmod = u64::try_from(modulus % qe).map_err(|_| String::from("CRT modulus overflow"))?;
        let minv = num::inv_u64(mmod, qe64)
            .ok_or_else(|| String::from("CRT inverse failed (factors not coprime)"))?;
        let diff = (root + qe - total % qe) % qe;
        let t = u128::from(minv) * diff % qe;
        total = (total + modulus * t) % (modulus * qe);
        modulus *= qe;
    }
    let lambda = total % u128::from(n);
    // Sanity: lambda^2 == -1 (mod n).
    let lhs = lambda * lambda % u128::from(n);
    if lhs != u128::from(n - 1) {
        return Err(String::from(
            "internal: CRT root does not square to -1 mod n",
        ));
    }
    u64::try_from(lambda).map_err(|_| String::from("lambda exceeds 64 bits"))
}

/// `r` with `r^2 == -1 (mod q^e)`; `None` when the prime has no such root
/// or the exponent form does not apply.
fn root_minus_one_prime_power(prime: u64, exponent: u32) -> Option<u64> {
    if prime == 2 {
        // -1 == 1 (mod 2); 2^2 and higher have no solution.
        return if exponent == 1 { Some(1) } else { None };
    }
    if prime % 4 != 1 {
        return None;
    }
    // Root mod prime: root = z^((prime-1)/4) for a QNR z.
    let half = (prime - 1) / 2;
    let quart = (prime - 1) / 4;
    let mut base_root = None;
    for z in 2_u64..=1000 {
        if num::powmod_u64(z, half, prime) == prime - 1 {
            base_root = Some(num::powmod_u64(z, quart, prime));
            break;
        }
    }
    let mut root = base_root?;
    // Hensel lift to prime^exponent.
    let mut pk = prime; // prime^k, the modulus root is currently good to
    // 2 * root can exceed 64 bits for primes of 2^63 and above.
    let doubled = u64::try_from(2 * u128::from(root) % u128::from(prime)).ok()?;
    let inv2 = num::inv_u64(doubled, prime)?;
    for _ in 1..exponent {
        let root_sq = u128::from(root) * u128::from(root) + 1; // < 2^128: root < q^e <= 2^64
        let corr = u64::try_from((root_sq / u128::from(pk)) % u128::from(prime)).unwrap_or(0);
        let term = (prime - (corr * inv2) % prime) % prime;
        let pkn = pk.checked_mul(prime)?; // prime^(k+1)
        let lifted = u128::from(root) + u128::from(term) * u128::from(pk);
        root = u64::try_from(lifted % u128::from(pkn)).ok()?;
        pk = pkn;
    }
    Some(root)
}
