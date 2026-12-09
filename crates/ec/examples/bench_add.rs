//! Micro-benchmark for the curve-op kernels: field mul/sqr ratio, Jacobian
//! doubling, Jacobian ⊕ affine (mixed) and Jacobian ⊕ Jacobian (full).
//!
//! Run: `cargo run --release --offline -p ec --example bench_add`.
//!
//! Each kernel runs a self-feeding loop (the result of iteration `i` is the
//! input of iteration `i + 1`, so no step can be constant-folded), takes the
//! best of several timed repetitions, and reports nanoseconds per operation.
//! The printed checksum folds the final state in so the whole loop stays
//! observable. Numbers are machine-stable only to a few percent; compare
//! minima across repetitions, not single runs.

use std::hint::black_box;
use std::time::Instant;

use ec::{Affine, Jac};
use fe::{Fe, MontParams};

/// The 2E problem modulus (384-bit prime, the corpus this benchmark targets).
const P_DEC: &str = "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241";
/// Generator x, plain decimal.
const GX_DEC: &str = "10910744922206512781156913169071750153028386884676208947062808346072531411270489432930252839559606812441712224597826";
/// Generator y, plain decimal.
const GY_DEC: &str = "19170993669917204517491618000619818679152109690172641868349612889930480365274675096509477191800826190959228181870174";

/// Iterations per timed repetition.
const ITERS: u64 = 200_000;
/// Warmup iterations (page the caches, settle the branch predictor).
const WARMUP: u64 = 20_000;
/// Timed repetitions; the minimum is reported.
const REPS: u32 = 5;

fn main() {
    let Some(p) = params() else { return };
    let Some(g) = generator(&p) else { return };
    let one = Fe::<6>::from_limbs([1, 0, 0, 0, 0, 0]);
    let a_mont = p.to_mont(&one);
    let zero = Fe::<6>::from_limbs([0; 6]);
    assert!(
        g.on_curve(&a_mont, &zero, &p),
        "benchmark generator must satisfy y^2 = x^3 + x"
    );

    let mul_ns = bench_field_mul(&p);
    let sqr_ns = bench_field_sqr(&p);
    let dbl_ns = bench_double(&p, &g);
    let madd_ns = bench_mixed_add(&p, &g);
    let fadd_ns = bench_full_add(&p, &g);
    println!("field_mul {mul_ns} ns/op");
    println!("field_sqr {sqr_ns} ns/op");
    println!("double    {dbl_ns} ns/op");
    println!("mixed_add {madd_ns} ns/op");
    println!("full_add  {fadd_ns} ns/op");
}

/// Montgomery params over the fixed 2E modulus; `None` never happens for the
/// fixed literals above but the parse is total.
fn params() -> Option<MontParams<6>> {
    let modulus = MontParams::<6>::from_dec(P_DEC).ok()?;
    let mut limbs = [0_u64; 6];
    for (slot, word) in limbs.iter_mut().zip(modulus.limbs().iter()) {
        *slot = *word;
    }
    MontParams::new(limbs).ok()
}

/// The 2E generator, Montgomery domain (`None` likewise unreachable).
fn generator(p: &MontParams<6>) -> Option<Affine<6>> {
    let x = p.to_mont(&MontParams::<6>::from_dec(GX_DEC).ok()?);
    let y = p.to_mont(&MontParams::<6>::from_dec(GY_DEC).ok()?);
    Some(Affine { x, y })
}

/// Best-of-REPS nanoseconds per operation for a self-feeding kernel.
fn best_ns(run: impl Fn(u64) -> u64) -> u64 {
    let _ = run(WARMUP);
    let mut best = u64::MAX;
    for _ in 0..REPS {
        let ns = run(ITERS);
        if ns < best {
            best = ns;
        }
    }
    best
}

/// Elapsed nanoseconds of `iters` calls, divided out with ceiling.
fn timed(start: Instant, iters: u64) -> u64 {
    let total = start.elapsed().as_nanos();
    u64::try_from(total).unwrap_or(u64::MAX).div_ceil(iters)
}

/// A fixed non-degenerate field operand (not on any special value).
fn field_operand() -> Fe<6> {
    Fe::<6>::from_limbs([
        0x1234_5678_9abc_def0,
        0xfedc_ba98_7654_3210,
        0x0f1e_2d3c_4b5a_6978,
        0x89ab_cdef_0123_4567,
        0x7fff_ffff_ffff_fffe,
        0x2fff_ffff_ffff_ffff,
    ])
}

fn bench_field_mul(p: &MontParams<6>) -> u64 {
    let b = field_operand();
    best_ns(|iters| {
        let mut x = b;
        let start = Instant::now();
        for _ in 0..iters {
            x = p.mul(&x, black_box(&b));
        }
        let ns = timed(start, iters);
        let _ = black_box(x);
        ns
    })
}

fn bench_field_sqr(p: &MontParams<6>) -> u64 {
    best_ns(|iters| {
        let mut x = field_operand();
        let start = Instant::now();
        for _ in 0..iters {
            x = p.sqr(x);
        }
        let ns = timed(start, iters);
        let _ = black_box(x);
        ns
    })
}

/// Repeated doubling: `acc` walks the 2^k-multiple chain of `g`.
fn bench_double(p: &MontParams<6>, g: &Affine<6>) -> u64 {
    best_ns(|iters| {
        let mut acc = Jac::from_affine(g, p);
        let start = Instant::now();
        for _ in 0..iters {
            acc = acc.double(p);
        }
        let ns = timed(start, iters);
        let _ = black_box(acc);
        ns
    })
}

/// Repeated mixed addition: `acc` accumulates `g`, one add per iteration.
fn bench_mixed_add(p: &MontParams<6>, g: &Affine<6>) -> u64 {
    best_ns(|iters| {
        let mut acc = Jac::from_affine(g, p);
        let start = Instant::now();
        for _ in 0..iters {
            acc.mixed_add(g, p);
        }
        let ns = timed(start, iters);
        let _ = black_box(acc);
        ns
    })
}

/// Repeated full addition: `ja` accumulates `jb` (a fixed second lift), one
/// add per iteration.
fn bench_full_add(p: &MontParams<6>, g: &Affine<6>) -> u64 {
    best_ns(|iters| {
        let mut ja = Jac::from_affine(g, p);
        let jb = Jac::from_affine(g, p);
        let start = Instant::now();
        for _ in 0..iters {
            ja = ja.full_add(&jb, p);
        }
        let ns = timed(start, iters);
        let _ = black_box(ja);
        let _ = black_box(jb);
        ns
    })
}
