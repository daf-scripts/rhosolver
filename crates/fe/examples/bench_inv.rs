//! Micro-benchmark for the Montgomery field inversion (`inv`) against the
//! multiplication kernel it must amortize against, at the two production
//! limb widths: 384-bit (L=6) and 512-bit (L=8) field primes. Same
//! no-dev-dependency discipline as `bench_mul`: fixed operands,
//! wall-clock `Instant` timing, ns/op printed per case.
//!
//! Run: `cargo run --release --offline -p fe --example bench_inv`

use std::hint::black_box;
use std::time::Instant;

use fe::{Fe, MontParams};

/// Iterations per timed run: `inv` is far heavier than `mul`, so fewer
/// iterations keep the whole example well under a minute.
const ITERS: u64 = 100_000;

/// Warmup iterations before each timed run (page in, settle the branch
/// predictor, let the frequency governor ramp).
const WARMUP: u64 = 1_000;

/// The 384-bit anchor modulus, hex.
const P384_HEX: &str = "92ddcf14cb9e71f4489a2e9ba350ae29454d98cb93bdbcc07d62b502ea12238ee904a8b20d017197aae0c103b32713a9";

/// A 512-bit reference modulus, hex.
const P512_HEX: &str = "a412255832257452fee28a56888bd2061236d353455a3df7d8d95547ff4bd1a9ce36477a6915e039e74e994d6ce403ca769465020cc48d35da0acd3c7f3a3061";

/// Parses a `16*L`-char lowercase hex modulus into little-endian limbs.
/// The inputs are in-tree literals, so failures are programmer errors and
/// simply skip a limb rather than panicking inside library-style code.
fn parse_limbs<const L: usize>(hex: &str) -> [u64; L] {
    let mut out = [0_u64; L];
    for (idx, chunk) in hex.as_bytes().rchunks(16).enumerate() {
        let Ok(word) = u64::from_str_radix(core::str::from_utf8(chunk).unwrap_or_default(), 16)
        else {
            continue;
        };
        if let Some(slot) = out.get_mut(idx) {
            *slot = word;
        }
    }
    out
}

/// Times one kernel at one limb width and prints ns/op.
///
/// `chain` folds the accumulator: `acc = kernel(acc)` per iteration, a
/// serial dependency so LLVM cannot hoist or vectorize the loop away.
/// Inversion keeps the accumulator nonzero (`inv(0) = 0` is the only fixed
/// point, and the seed `r2` is nonzero), so the fold never degenerates.
fn bench_l<const L: usize>(
    label: &str,
    hex: &str,
    kernel_name: &str,
    chain: fn(&MontParams<L>, Fe<L>) -> Fe<L>,
) where
    Fe<L>: Copy,
{
    let Ok(params) = MontParams::<L>::new(parse_limbs::<L>(hex)) else {
        eprintln!("{label}: bad modulus literal, skipped");
        return;
    };
    // Montgomery-image operand from the params themselves: fixed, valid,
    // and nonzero (r2 = R^2 mod p).
    let start_val = params.r2();
    let mut acc = start_val;
    for _ in 0..WARMUP {
        acc = chain(&params, acc);
    }
    acc = black_box(acc);
    let start = Instant::now();
    for _ in 0..ITERS {
        acc = chain(&params, acc);
    }
    let elapsed = start.elapsed();
    let ns_per_op = elapsed.as_nanos() / u128::from(ITERS);
    // Sink the accumulator so the chain is observable; print one limb.
    let sink = black_box(acc).low();
    println!("{label:>8} {kernel_name:>4}: {ns_per_op:>6} ns/op (sink {sink:#018x})");
}

/// `mul` fold for [`bench_l`].
fn fold_mul<const L: usize>(params: &MontParams<L>, acc: Fe<L>) -> Fe<L> {
    params.mul(&acc, &params.r2())
}

/// `inv` fold for [`bench_l`].
fn fold_inv<const L: usize>(params: &MontParams<L>, acc: Fe<L>) -> Fe<L> {
    params.inv(&acc)
}

fn main() {
    bench_l::<6>("L=6", P384_HEX, "mul", fold_mul::<6>);
    bench_l::<6>("L=6", P384_HEX, "inv", fold_inv::<6>);
    bench_l::<8>("L=8", P512_HEX, "mul", fold_mul::<8>);
    bench_l::<8>("L=8", P512_HEX, "inv", fold_inv::<8>);
}
