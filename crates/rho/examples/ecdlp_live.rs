//! Probe: solve ecdlp.live supersingular daily challenges with the rho engine.
//!
//! ecdlp.live (github.com/grittygrease/ecdlp.live) publishes daily ECDLP
//! challenges whose public keys derive from `drand quicknet` randomness via
//! RFC 9380 hash-to-curve. Its SS-36 / SS-52 supersingular curves are
//! `y² = x³ + x` over 38/54-bit Crandall primes — the structural `a = 1`
//! class this workspace's engine targets, with `n < 2^64` — so
//! [`Engine::solve`] consumes them directly given `Q`.
//!
//! Usage: `cargo run --release -p rho --example ecdlp_live -- <curve> <round> <x-hex> <y-odd>`
//! where `<curve>` is `ss36` or `ss52` and `<y-odd>` is 0/1 (SEC 1
//! compression prefix parity). Prints the recovered `k` and verifies
//! `k·G == Q` in-process.

use std::num::NonZeroUsize;

use ec::{Affine, mul_affine};
use fe::{Fe, MontParams};
use rho::{Config, DpRecord, Engine, Mode};

/// `(p, gx, gy, n)` of ecdlp.live SS-36 (p = 2^38 − 3213, #E = 4n).
const SS36: (u64, u64, u64, u64) = (0x3f_ffff_f373, 5, 0x12_ef4e_02f8, 0xf_ffff_fcdd);
/// `(p, gx, gy, n)` of ecdlp.live SS-52 (p = 2^54 − 1341, #E = 4n).
const SS52: (u64, u64, u64, u64) = (
    0x3f_ffff_ffff_fac3,
    6,
    0x12_bd3a_d70c_8a42,
    0xf_ffff_ffff_feb1,
);

/// Plain-domain `a·b mod p`; the remainder is below `p`, so the narrowing
/// back to `u64` never truncates.
fn mul_mod(left: u64, right: u64, modulus: u64) -> u64 {
    let wide = u128::from(left) * u128::from(right) % u128::from(modulus);
    u64::try_from(wide).unwrap_or(0)
}

/// Plain-domain `base^exp mod p` by square-and-multiply (probe-path only).
fn pow_mod(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut acc = 1_u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = mul_mod(acc, base, modulus);
        }
        base = mul_mod(base, base, modulus);
        exp >>= 1;
    }
    acc
}

/// Recovers y from the compressed-point parity: p ≡ 3 (mod 4), so
/// y = ±x^((p+1)/4) and the parity picks the sign.
fn decompress(modulus: u64, x: u64, odd: bool) -> Option<u64> {
    let y2 = (mul_mod(x, mul_mod(x, x, modulus), modulus) + x) % modulus;
    let cand = pow_mod(y2, (modulus + 1) / 4, modulus);
    if mul_mod(cand, cand, modulus) == y2 {
        let y = if (cand & 1 == 1) == odd {
            cand
        } else {
            modulus - cand
        };
        Some(y)
    } else {
        None
    }
}

/// Lifts a plain-domain limb into the Montgomery domain.
fn to_mont(params: &MontParams<1>, value: u64) -> Fe<1> {
    params.mul(&Fe::from_limbs([value]), &params.r2())
}

/// Parses `<curve> <round> <x-hex> <y-odd>` CLI input into curve constants
/// and the affine challenge point.
fn parse(args: &[String]) -> Option<(u64, u64, u64, u64, u64, u64, String)> {
    let [_, curve, round, x_hex, odd] = args else {
        return None;
    };
    let (mod_p, gen_x, gen_y, order) = match curve.as_str() {
        "ss36" => SS36,
        "ss52" => SS52,
        _ => return None,
    };
    let q_x = u64::from_str_radix(x_hex.trim_start_matches("0x"), 16).ok()?;
    let odd = odd == "1";
    let q_y = decompress(mod_p, q_x, odd)?;
    Some((mod_p, gen_x, gen_y, order, q_x, q_y, round.clone()))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let Some((mod_p, gen_x, gen_y, order, q_x, q_y, round)) = parse(&args) else {
        eprintln!("usage: ecdlp_live <ss36|ss52> <round> <x-hex> <y-odd 0|1>");
        std::process::exit(1);
    };

    let params = match MontParams::<1>::new([mod_p]) {
        Ok(params) => params,
        Err(err) => {
            eprintln!("modulus setup failed: {err}");
            std::process::exit(1);
        }
    };
    let base = Affine {
        x: to_mont(&params, gen_x),
        y: to_mont(&params, gen_y),
    };
    let target = Affine {
        x: to_mont(&params, q_x),
        y: to_mont(&params, q_y),
    };
    let b_zero = Fe::<1>::from_limbs([0]);
    assert!(
        base.on_curve(&params.r1(), &b_zero, &params),
        "generator not on curve"
    );
    assert!(
        target.on_curve(&params.r1(), &b_zero, &params),
        "challenge point not on curve"
    );

    // 8 is statically nonzero; the MIN fallback (1 squad) is never taken.
    let jobs = NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN);
    let started = std::time::Instant::now();
    let outcome = match Engine::solve::<1>(
        &params,
        &base,
        &target,
        &params.r1(), // the Montgomery image of the structural a = 1
        order,
        Mode::Plain,
        Config {
            seed: 0x5eed_2026,
            jobs,
            dp_bits: None,
        },
        &|_rec: &DpRecord<1>| {},
    ) {
        Ok(outcome) => outcome,
        Err(err) => {
            eprintln!("solve failed: {err}");
            std::process::exit(1);
        }
    };

    // In-process verification: k·G must land exactly on Q.
    let back = mul_affine(&base, &[outcome.k], &params);
    assert_eq!(back.x, target.x, "k·G.x != Q.x");
    assert_eq!(back.y, target.y, "k·G.y != Q.y");
    let tele = outcome.telemetry;
    println!(
        "round={round} k=0x{:x} steps={} dps={} threads={} wall={:?} verified=on-curve",
        outcome.k,
        tele.steps,
        tele.dps,
        tele.threads,
        started.elapsed()
    );
}
