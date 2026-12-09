//! The acceptance suite: the anchor-curve KATs (plain and automorphism),
//! the determinism pair, the coefficient-bookkeeping walk, the escape and
//! abandonment unit probes, the table redraw contract, the brute force,
//! and the small `b != 0` end-to-end solve.
//!
//! Problem constants are the workspace's reference decimals (the anchor
//! curve and the hidden-vector table); oracles are
//! in-`ec` group arithmetic — no external fixtures, no dev-dependencies.

use core::num::NonZeroUsize;
use std::sync::Mutex;

use fe::MontParams;

use crate::dp::DpRecord;
use crate::engine::{Config, Engine, EngineError, Mode, Outcome, brute_force};
use crate::rng::mix64;
use crate::squad::{Ctx, SQUAD_W, Shared};
use crate::table::WalkTable;

/// The anchor curve: `y² = x³ + x` over a 384-bit prime.
const ANCHOR_P: &str = "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241";
/// The anchor subgroup order.
const ANCHOR_N: u64 = 61_760_995_553_426_173;
/// The anchor generator x, decimal.
const ANCHOR_GX: &str = "10910744922206512781156913169071750153028386884676208947062808346072531411270489432930252839559606812441712224597826";
/// The anchor generator y, decimal.
const ANCHOR_GY: &str = "19170993669917204517491618000619818679152109690172641868349612889930480365274675096509477191800826190959228181870174";
/// The anchor public key x, decimal.
const ANCHOR_KX: &str = "14399230353963643339712940015954061581064239835926823517419716769613937039346822269422480779920783799484349086780408";
/// The anchor public key y, decimal.
const ANCHOR_KY: &str = "5484731395987446993229594927733430043632089703338918322171291299699820472711849119800714736923107362018017833200634";
/// The expected private exponent.
const ANCHOR_PRIV: u64 = 37_454_031_876_727_861;
/// `√−1` mod `p` (the automorphism constant, verified `i² = p−1` below).
const ANCHOR_I: &str = "5568328289492263081054944715774198824297995353023524452763126298851363426789058770297077967660160862359099175687615";
/// A root of `λ² ≡ −1 (mod n)` for the anchor curve. The eigen root actually
/// used by the auto mode is selected from it by `anchor_eigen_lambda`.
const ANCHOR_LAMBDA: u64 = 24_364_224_540_564_522;

/// The corpus hidden-vector prime (64-bit case): `a` and `b` below are the
/// documented nonzero pair.
const HV64_P: u64 = 0xFBB8_4F4E_CA9D_6C17;
/// Hidden-vector curve `a` (nonzero — exercises the `on_curve` `b` path with
/// a nonzero full parameter set).
const HV64_A: u64 = 0xD668;
/// Hidden-vector curve `b` (nonzero).
const HV64_B: u64 = 0x89C2;

type Fe6 = fe::Fe<6>;
type Mont6 = MontParams<6>;
type Aff6 = ec::Affine<6>;
type Aff1 = ec::Affine<1>;

fn anchor() -> (Mont6, Aff6, Aff6) {
    let p =
        Mont6::new(Mont6::from_dec(ANCHOR_P).expect("p parse").limbs_owned()).expect("p params");
    let gx = p.to_mont(&Mont6::from_dec(ANCHOR_GX).expect("ANCHOR_GX"));
    let gy = p.to_mont(&Mont6::from_dec(ANCHOR_GY).expect("ANCHOR_GY"));
    let kx = p.to_mont(&Mont6::from_dec(ANCHOR_KX).expect("ANCHOR_KX"));
    let ky = p.to_mont(&Mont6::from_dec(ANCHOR_KY).expect("ANCHOR_KY"));
    (p, Aff6 { x: gx, y: gy }, Aff6 { x: kx, y: ky })
}

/// Root acceptance, performed in the problem layer's role: verify
/// `phi(G) = lambda*G` with a scalar mul; if the point matches `−lambda`
/// instead, substitute `n − lambda` (the root pair). The engine contract
/// is that the passed `lambda` satisfies `phi = [lambda]`.
fn anchor_eigen_lambda(p: &Mont6, g: &Aff6) -> u64 {
    let i = anchor_i(p);
    let phi_x = g.x.neg(p.modulus());
    let phi_y = p.mul(&i, &g.y);
    let lam_g = ec::mul_affine(g, &[ANCHOR_LAMBDA], p);
    if lam_g.x == phi_x && lam_g.y == phi_y {
        ANCHOR_LAMBDA
    } else {
        crate::scalar::sub_n(0, ANCHOR_LAMBDA, ANCHOR_N)
    }
}

fn mont_p_minus_one(p: &Mont6) -> Fe6 {
    let one = Fe6::from_limbs({
        let mut l = [0_u64; 6];
        l[0] = 1;
        l
    });
    Mont6::from_dec(ANCHOR_P)
        .expect("p parse")
        .sub(&one, p.modulus())
}

fn anchor_i(p: &Mont6) -> Fe6 {
    p.to_mont(&Mont6::from_dec(ANCHOR_I).expect("ANCHOR_I"))
}

/// Anchor curve coefficient `a = 1` as a field element: the a=1 mainline
/// class; every test here runs the a = 1 engine path.
fn anchor_a(p: &Mont6) -> Fe6 {
    Fe6::from_limbs(p.one_plain())
}

fn sink_buf() -> (
    &'static Mutex<Vec<(u64, u64, u64)>>,
    impl Fn(&DpRecord<6>) + Sync + 'static,
) {
    let buf: &'static Mutex<Vec<(u64, u64, u64)>> = Box::leak(Box::new(Mutex::new(Vec::new())));
    let sink = move |rec: &DpRecord<6>| {
        if let Ok(mut guard) = buf.lock() {
            guard.push((*rec.x.limbs().first().unwrap_or(&0), rec.a, rec.b));
        }
    };
    (buf, sink)
}

fn sorted_key(v: &[(u64, u64, u64)]) -> Vec<(u64, u64, u64)> {
    let mut out = v.to_vec();
    out.sort_unstable();
    out
}

/// Collector type erased for the engine call: the engine takes `dyn Fn`.
fn run_anchor(mode: Mode<6>, jobs: usize, seed: u64) -> (Outcome, Vec<(u64, u64, u64)>) {
    let (p, g, k) = anchor();
    let (buf, sink) = sink_buf();
    let config = Config {
        seed,
        jobs: NonZeroUsize::new(jobs).unwrap_or(NonZeroUsize::MIN),
        dp_bits: None,
    };
    let outcome = Engine::solve(&p, &g, &k, &anchor_a(&p), ANCHOR_N, mode, config, &sink)
        .expect("anchor solves by construction");
    let records = buf.lock().map_or_default(|g| g.clone());
    (outcome, records)
}

#[test]
#[ignore = "long: a full anchor-curve solve; run with `cargo test --release -- --ignored`"]
fn anchor_plain_engine_kat() {
    let (outcome, records) = run_anchor(Mode::Plain, 4, 0x2E_2E_2E);
    assert_eq!(outcome.k, ANCHOR_PRIV, "plain-mode anchor discrete log");
    assert!(outcome.telemetry.steps > 0);
    assert!(outcome.telemetry.dps > 0, "the run must have mined DPs");
    assert_ne!(records, Vec::new());
    let tel = outcome.telemetry;
    println!(
        "anchor plain KAT: k={} telemetry={tel:?} dps_records={}",
        outcome.k,
        records.len()
    );
}

#[test]
#[ignore = "long: a full anchor-curve solve; run with `cargo test --release -- --ignored`"]
fn anchor_auto_engine_kat() {
    let (p, g, _k) = anchor();
    // The automorphism preconditions, re-checked on the constants:
    assert_eq!(
        crate::scalar::mul_n(ANCHOR_LAMBDA, ANCHOR_LAMBDA, ANCHOR_N),
        crate::scalar::sub_n(0, 1, ANCHOR_N),
        "lambda^2 == -1 mod n"
    );
    let i = anchor_i(&p);
    let p_minus_one = mont_p_minus_one(&p);
    assert_eq!(p.sqr(i), p.to_mont(&p_minus_one), "i^2 == -1 (mod p)");
    let mode = Mode::Auto {
        lambda: anchor_eigen_lambda(&p, &g),
        i_sqrt: i,
    };
    let (outcome, _records) = run_anchor(mode, 4, 0xA0_B0_C0);
    assert_eq!(outcome.k, ANCHOR_PRIV, "auto-mode anchor discrete log");
    assert!(outcome.telemetry.escapes > 0, "mitigation fired");
    let steps = u32::try_from(outcome.telemetry.steps).unwrap_or(1);
    let esc = u32::try_from(outcome.telemetry.escapes).unwrap_or(0);
    let rate = f64::from(esc) / f64::from(steps.max(1));
    let tel = outcome.telemetry;
    println!(
        "anchor auto KAT: k={} telemetry={tel:?} escape_rate={rate:.5}",
        outcome.k
    );
}

#[test]
#[ignore = "long: three full anchor-curve solves; run with `cargo test --release -- --ignored`"]
fn anchor_plain_determinism_same_seed() {
    let (a, rec_a) = run_anchor(Mode::Plain, 2, 0xDEAD_BEEF);
    let (b, rec_b) = run_anchor(Mode::Plain, 2, 0xDEAD_BEEF);
    assert_eq!(a.k, b.k);
    // Independent squads (no cross-squad rendezvous): the walk
    // streams are fixed by (seed, jobs), but WHICH squad's collision
    // resolves first follows scheduler skew, so counters and accepted sets
    // agree only approximately across runs. The `k` is exact.
    assert!(a.telemetry.steps > 0 && b.telemetry.steps > 0);
    assert!(!rec_a.is_empty() && !rec_b.is_empty());
    // And a different seed moves *something* (the table, hence the walk):
    let seed_b = 0xDEAD_BEEF_u64;
    let (c, rec_c) = run_anchor(Mode::Plain, 2, seed_b ^ 1);
    assert_eq!(c.k, ANCHOR_PRIV);
    assert_ne!(sorted_key(&rec_a), sorted_key(&rec_c));
}

#[test]
#[ignore = "long: two full anchor-curve solves; run with `cargo test --release -- --ignored`"]
fn anchor_auto_determinism_same_seed() {
    let (p, g, _k) = anchor();
    let eigen = anchor_eigen_lambda(&p, &g);
    let mode = move || Mode::<6>::Auto {
        lambda: eigen,
        i_sqrt: anchor_i(&anchor().0),
    };
    let (a, _rec_a) = run_anchor(mode(), 2, 0x1234_5678);
    let (b, _rec_b) = run_anchor(mode(), 2, 0x1234_5678);
    assert_eq!(a.k, b.k);
    // Independent squads: which squad's collision resolves first follows
    // scheduler skew — only the `k` is exact across runs.
    assert!(a.telemetry.steps > 0 && b.telemetry.steps > 0);
}

/// Bookkeeping: on a real 3000-step automorphism walk over the anchor curve, the tracked `(a, b)`
/// reproduces the walked point at every checkpoint — the bookkeeping
/// invariant. Every checkpoint also
/// asserts the state is the canonical class representative: the stored
/// point equals its own canonicalization with alias zero, and the stored
/// ordinate is the class's smaller stored ordinate under the 8-class
/// `{phi_j, −phi_j}` fold (`canonicalize8` — equal to the 4-class fold's,
/// which this walk exercises implicitly every step).
#[test]
fn auto_bookkeeping_walk_3000_steps() {
    // Same stack consideration as the plain twin: 3·`SQUAD_W` field-heavy
    // oracle calls per checkpoint window at `SQUAD_W` = 256 overflow the
    // default test-thread stack in debug builds.
    let handle = std::thread::Builder::new()
        .name("bookkeeping-auto-oracle".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(auto_bookkeeping_walk_3000_steps_inner)
        .expect("spawn oracle thread");
    handle.join().expect("oracle thread panicked");
}

fn auto_bookkeeping_walk_3000_steps_inner() {
    let (p, g, k) = anchor();
    let i_sq = anchor_i(&p);
    let lam = anchor_eigen_lambda(&p, &g);
    let table = WalkTable::build(
        &p,
        &g,
        &k,
        &anchor_a(&p),
        ANCHOR_N,
        Some((lam, i_sq)),
        0xAC6_AC6,
    );
    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_r: &DpRecord<6>| {};
    let ctx = Ctx::<6, true> {
        p: &p,
        g,
        k,
        curve_a: anchor_a(&p),
        table: &table,
        seed: 0xAC6_AC6,
        epoch: 0,
        n: ANCHOR_N,
        mu: crate::table::mu_table(lam, ANCHOR_N),
        i_sqrt: i_sq,
        mask: crate::scalar::dp_mask(crate::scalar::dp_bits(ANCHOR_N, None)),
        cap: crate::engine::walk_cap(crate::scalar::dp_bits(ANCHOR_N, None)),
        expect8: u64::MAX, // no abandonment: pure bookkeeping run
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };
    let mut squad = crate::squad::Squad::<6, true>::new(0, &ctx);
    let target_steps = 3000_u64;
    let mut checkpoints = 0_usize;
    // The oracle is O(SQUAD_W) scalar_muls per checkpoint; sampling the
    // checkpoint window keeps the audit bounded as SQUAD_W grows (a full
    // 256-walker checkpoint fires almost every batch now that batch == W).
    let checkpoint_sample = SQUAD_W.min(64);
    while shared.steps() < target_steps {
        squad.batch(&ctx);
        if shared.steps() % 100 < u64::try_from(SQUAD_W).unwrap_or(64) {
            for w in (0..SQUAD_W).step_by(SQUAD_W / checkpoint_sample) {
                let (sx, sy, sa, sb) = squad.walk_state(w);
                // The oracle: a·G + b·K, the long way.
                let pa = ec::scalar_mul(&g, &[sa], &p);
                let pb = ec::scalar_mul(&k, &[sb], &p);
                let sum = pa.full_add(&pb, &p).to_affine(&p);
                assert_eq!(
                    sum.x,
                    sx,
                    "walk {w}: a·G + b·K x matches at step {}",
                    shared.steps()
                );
                assert_eq!(sum.y, sy, "walk {w}: ... y matches");
                // The state is the canonical class representative: alias zero
                // under re-canonicalization (the fold fired on storage).
                let (cx, cy, j) = crate::walk::canonicalize(&sx, &sy, &p, &i_sq);
                assert_eq!(j, 0, "walk {w}: stored state is alias zero");
                assert_eq!((cx, cy), (sx, sy), "walk {w}: stored state is canonical");
                // The 8-class negation-extended fold agrees on the live
                // walk state: {phi_j, -phi_j} selects the same rep.
                let (x8, y8, j8) = crate::walk::canonicalize8(&sx, &sy, &p, &i_sq);
                assert_eq!(
                    (x8, y8, j8),
                    (sx, sy, 0),
                    "walk {w}: 8-class fold keeps the rep"
                );
                checkpoints += 1;
            }
        }
    }
    assert!(shared.steps() >= 3000);
    assert!(checkpoints >= 64 * 3, "covered the window (sampled)");
    // Escape telemetry on a real walk segment:
    println!(
        "bookkeeping telemetry: steps={} escapes={} restarts={}",
        shared.steps(),
        shared.escapes(),
        shared.restarts()
    );
}

/// The plain twin: on a real 3000-step negation-map walk over the anchor curve, the
/// tracked `(a, b)` reproduces the walked point at every checkpoint. This is
/// the sign-bookkeeping guard: walk-start canonicalization, the per-step
/// `{P, −P}` fold, and the canonical table storage must keep
/// `a·G + b·K == (x, y)` exact through every coefficient-negating flip.
#[test]
fn plain_negmap_bookkeeping_walk_3000_steps() {
    // The checkpoint oracle runs 2·`SQUAD_W` `scalar_mul`s per 100-step window;
    // at `SQUAD_W` = 256 that overflows the 2 MiB default test-thread stack in
    // debug builds (deep recursive scalar_mul + fat frames), so run on a
    // dedicated 64 MiB thread. (The engine's squad threads already get large
    // stacks via `Builder::spawn_scoped` defaults upstream.)
    let handle = std::thread::Builder::new()
        .name("bookkeeping-plain-oracle".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(plain_negmap_bookkeeping_walk_3000_steps_inner)
        .expect("spawn oracle thread");
    handle.join().expect("oracle thread panicked");
}

fn plain_negmap_bookkeeping_walk_3000_steps_inner() {
    let (p, g, k) = anchor();
    let table = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 0xAC6_AC7);
    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_rec: &DpRecord<6>| {};
    let ctx = Ctx::<6, false> {
        p: &p,
        g,
        k,
        curve_a: anchor_a(&p),
        table: &table,
        seed: 0xAC6_AC7,
        epoch: 0,
        n: ANCHOR_N,
        mu: [1, 0, 0, 0],
        i_sqrt: fe::Fe::from_limbs([0_u64; 6]),
        mask: crate::scalar::dp_mask(crate::scalar::dp_bits(ANCHOR_N, None)),
        cap: 0,
        expect8: 0,
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };
    let mut squad = crate::squad::Squad::<6, false>::new(0, &ctx);
    let target_steps = 3000_u64;
    let mut checkpoints = 0_usize;
    // Same O(SQUAD_W)-per-checkpoint consideration as the auto twin: sample.
    let checkpoint_sample = SQUAD_W.min(64);
    while shared.steps() < target_steps {
        squad.batch(&ctx);
        if shared.steps() % 100 < u64::try_from(SQUAD_W).unwrap_or(64) {
            for w in (0..SQUAD_W).step_by(SQUAD_W / checkpoint_sample) {
                let (sx, sy, sa, sb) = squad.walk_state(w);
                // The oracle: a·G + b·K, the long way. A negation flip with
                // un-negated coefficients (the sign-bookkeeping bug class)
                // breaks this identity at the very next checkpoint.
                let pa = ec::scalar_mul(&g, &[sa], &p);
                let pb = ec::scalar_mul(&k, &[sb], &p);
                let sum = pa.full_add(&pb, &p).to_affine(&p);
                assert_eq!(
                    sum.x,
                    sx,
                    "walk {w}: a·G + b·K x matches at step {}",
                    shared.steps()
                );
                assert_eq!(sum.y, sy, "walk {w}: ... y matches");
                // The stored ordinate is the class representative.
                assert_eq!(
                    sy,
                    crate::walk::plain_negation_y(&sy, &p),
                    "walk {w}: canonical ordinate"
                );
                checkpoints += 1;
            }
        }
    }
    assert!(shared.steps() >= 3000);
    assert!(checkpoints >= 64 * 3, "covered the window (sampled)");
}

/// The plain table stores negation-map representatives: the stored ordinate
/// is canonical, and the stored pair still satisfies
/// `alpha·G + beta·K == (px, py)` exactly (the canonical-storage contract).
#[test]
fn plain_table_stores_negation_representatives() {
    let (p, g, k) = anchor();
    let table = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 42);
    for s in 0..table.r {
        let px = *table.px.get(s).unwrap_or(&table.px[0]);
        let py = *table.py.get(s).unwrap_or(&table.py[0]);
        assert_eq!(
            py,
            crate::walk::plain_negation_y(&py, &p),
            "entry {s}: canonical ordinate stored"
        );
        let alpha = *table.alpha.get(s).unwrap_or(&0);
        let pa = ec::scalar_mul(&g, &[alpha], &p);
        let beta = *table.beta.get(s).unwrap_or(&0);
        let pb = ec::scalar_mul(&k, &[beta], &p);
        let sum = pa.full_add(&pb, &p).to_affine(&p);
        assert_eq!(sum.x, px, "entry {s}: alpha·G + beta·K x matches");
        assert_eq!(sum.y, py, "entry {s}: alpha·G + beta·K y matches");
    }
}

/// The M3 hot-path audit: the batch kernel holds the per-step field-op
/// budget (`<= 7` multiplications per walk-step).
#[test]
fn plain_batch_mul_budget_audit() {
    // Squad::batch keeps `[Fe; SQUAD_W]` batch locals; at `SQUAD_W` = 256 in
    // debug builds those exceed the default test-thread stack.
    let handle = std::thread::Builder::new()
        .name("batch-budget-audit".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(plain_batch_mul_budget_audit_inner)
        .expect("spawn audit thread");
    handle.join().expect("audit thread panicked");
}

fn plain_batch_mul_budget_audit_inner() {
    let (p, g, k) = anchor();
    let table = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 0xBEEF);
    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_r: &DpRecord<6>| {};
    let ctx = Ctx::<6, false> {
        p: &p,
        g,
        k,
        curve_a: anchor_a(&p),
        table: &table,
        seed: 0xBEEF,
        epoch: 0,
        n: ANCHOR_N,
        mu: [1_u64, 0, 0, 0],
        i_sqrt: fe::Fe::from_limbs([0_u64; 6]),
        mask: crate::scalar::dp_mask(crate::scalar::dp_bits(ANCHOR_N, None)),
        cap: crate::engine::walk_cap(crate::scalar::dp_bits(ANCHOR_N, None)),
        expect8: u64::MAX, // no abandonment: the audit measures the walk kernel, not reseeds
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };
    let mut squad = crate::squad::Squad::<6, false>::new(0, &ctx);
    crate::audit::reset();
    let batches = 2048_usize; // 2048 * SQUAD_W walk-steps
    for _ in 0..batches {
        squad.batch(&ctx);
    }
    let ops = crate::audit::total();
    let steps = u128::from(shared.steps());
    assert_eq!(
        steps,
        u128::try_from(batches).unwrap_or(1) * u128::try_from(SQUAD_W).unwrap_or(1)
    );
    let per_step = u128::from(ops) * 100 / steps; // fixed-point ×100
    assert!(per_step <= 700, "per-step field ops {per_step}/100 > 7");
    assert!(
        per_step >= 290,
        "per-step field ops {per_step}/100 below the structural 3"
    );
}

#[test]
fn escape_fires_on_a_forced_two_cycle_and_repeats_reseed() {
    let (p, g, k_pub) = anchor();
    let i = anchor_i(&p);
    let mu = crate::table::mu_table(anchor_eigen_lambda(&p, &g), ANCHOR_N);
    // Real anchor-curve points: G and 2G, alternated -> the ring sees period 2.
    let g2 = ec::mul_affine(&g, &[2], &p);
    let mut ctl = crate::walk::WalkCtl::<6>::new(crate::rng::SplitMix64::new(1));
    let mut escapes = 0_u64;
    let state_of = |pt: &Aff6, a: u64, b: u64| (pt.x, pt.y, a, b);
    let s1 = state_of(&g, 1, 0);
    let s2 = state_of(&g2, 2, 0);
    let mut state = s1;
    let _ = ctl.observe_auto(
        &mut state,
        &p,
        &anchor_a(&p),
        &i,
        &mu,
        ANCHOR_N,
        u64::MAX,
        u64::MAX,
        &mut escapes,
    );
    let mut state = s2;
    let _ = ctl.observe_auto(
        &mut state,
        &p,
        &anchor_a(&p),
        &i,
        &mu,
        ANCHOR_N,
        u64::MAX,
        u64::MAX,
        &mut escapes,
    );
    let mut state = s1;
    let v1 = ctl.observe_auto(
        &mut state,
        &p,
        &anchor_a(&p),
        &i,
        &mu,
        ANCHOR_N,
        u64::MAX,
        u64::MAX,
        &mut escapes,
    );
    let mut state = s2;
    let v2 = ctl.observe_auto(
        &mut state,
        &p,
        &anchor_a(&p),
        &i,
        &mu,
        ANCHOR_N,
        u64::MAX,
        u64::MAX,
        &mut escapes,
    );
    assert_eq!(escapes, 1, "exactly one escape once the cycle closes");
    assert!(!matches!(v1, crate::walk::StepVerdict::Reseed));
    // ... the escaped state doubled somewhere real: on curve, coefficient pair exact
    let (ex, ey, ea, eb) = state;
    let pt = Aff6 { x: ex, y: ey };
    assert!(pt.on_curve(&p.r1(), &fe::Fe::<6>::from_limbs([0; 6]), &p));
    let pa = ec::scalar_mul(&g, &[ea], &p);
    let pb = ec::scalar_mul(&k_pub, &[eb], &p);
    let sum = pa.full_add(&pb, &p).to_affine(&p);
    assert_eq!(sum.x, ex);
    assert_eq!(sum.y, ey);
    let _ = v2;
}

#[test]
fn walk_cap_and_expect8_abandon() {
    let (p, g, _k) = anchor();
    let i = anchor_i(&p);
    let mu = crate::table::mu_table(anchor_eigen_lambda(&p, &g), ANCHOR_N);
    let mut ctl = crate::walk::WalkCtl::<6>::new(crate::rng::SplitMix64::new(7));
    let mut escapes = 0_u64;
    let mut state = (g.x, g.y, 1, 0);
    ctl.tick();
    let v = ctl.observe_auto(
        &mut state,
        &p,
        &anchor_a(&p),
        &i,
        &mu,
        ANCHOR_N,
        0,
        0,
        &mut escapes,
    );
    assert_eq!(
        v,
        crate::walk::StepVerdict::Reseed,
        "cap 0 abandons any aged walk"
    );
}

#[test]
fn walk_cap_matches_the_formula() {
    assert_eq!(crate::engine::walk_cap(4), 20 * 16 + 64);
    assert_eq!(crate::engine::walk_cap(18), 20 * (1 << 18) + 64);
    assert_eq!(crate::engine::walk_cap(64), u64::MAX);
    assert_eq!(crate::engine::walk_cap(59), 20 * (1_u64 << 59) + 64);
}

#[test]
fn table_is_deterministic_and_redraw_holds() {
    let (p, g, k) = anchor();
    let i = anchor_i(&p);
    let plain_a = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 42);
    let plain_b = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 42);
    assert_eq!(plain_a.r, crate::table::R_PLAIN);
    assert_eq!(plain_a.px, plain_b.px);
    assert_eq!(plain_a.py, plain_b.py);
    assert_eq!(plain_a.alpha, plain_b.alpha);
    let plain_c = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 43);
    assert_ne!(plain_a.px, plain_c.px, "seed changes the table");
    for s in 0..plain_a.r {
        assert_ne!(
            crate::walk::plain_index(plain_a.px.get(s).unwrap_or(&plain_a.px[0])),
            s,
            "plain redraw: entry {s} not in its own partition"
        );
    }
    let lam = anchor_eigen_lambda(&p, &g);
    let auto_a = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, Some((lam, i)), 42);
    let auto_b = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, Some((lam, i)), 42);
    assert_eq!(auto_a.r, crate::table::R_AUTO);
    assert_eq!(auto_a.px, auto_b.px);
    for s in 0..auto_a.r {
        assert_ne!(
            crate::walk::auto_index(auto_a.px.get(s).unwrap_or(&auto_a.px[0])),
            s,
            "auto redraw: canonical entry {s} not in its own partition"
        );
        // Stored auto entries remain exact mu-images: the point equals
        // alpha·G + beta·K (canonical storage contract).
        let alpha = *auto_a.alpha.get(s).unwrap_or(&0);
        let pa = ec::scalar_mul(&g, &[alpha], &p);
        let beta = *auto_a.beta.get(s).unwrap_or(&0);
        let pb = ec::scalar_mul(&k, &[beta], &p);
        let sum = pa.full_add(&pb, &p).to_affine(&p);
        let px = auto_a.px.get(s).unwrap_or(&auto_a.px[0]);
        let py = auto_a.py.get(s).unwrap_or(&auto_a.py[0]);
        assert_eq!(&sum.x, px);
        assert_eq!(&sum.y, py);
    }
}

#[test]
fn mu_table_is_the_signed_power_row() {
    let mu = crate::table::mu_table(ANCHOR_LAMBDA, ANCHOR_N);
    assert_eq!(mu[0], 1);
    assert_eq!(mu[1], ANCHOR_LAMBDA);
    assert_eq!(mu[2], ANCHOR_N - 1);
    assert_eq!(mu[3], ANCHOR_N - ANCHOR_LAMBDA);
}

#[test]
fn mix64_anchors_the_index_and_history_hash() {
    // The exact reference constants, re-anchored here for the walk modules:
    assert_eq!(mix64(0), 2_848_140_789_993_131_495);
    assert_eq!(mix64(0xDEAD_BEEF), 18_068_158_345_130_623_876);
}

/// The 8-class negation-extended fold on real anchor-curve subgroup points: it selects
/// the same representative AND the same mu alias as the 4-class fold, so the
/// mu-image of the coefficients reproduces the representative exactly (the
/// bookkeeping contract survives the alias remap `−A_j ≡ A_(j+2)`).
/// Also asserts the class closure directly: negating any alias image lands
/// back in the 4-point orbit (phi² = −1 on this curve — `lambda² ≡ −1 (mod
/// n)`), which is why the 8-class fold cannot shrink the state space below
/// the `n/4` classes the auto walk already ranges over.
#[test]
fn anchor_auto_eight_class_fold_matches_four_class() {
    let (p, g, k) = anchor();
    let lam = anchor_eigen_lambda(&p, &g);
    let i_sq = anchor_i(&p);
    let mu = crate::table::mu_table(lam, ANCHOR_N);
    let mut stream = crate::rng::SplitMix64::new(crate::rng::label_hash(11, "eight-class"));
    for _ in 0..64 {
        let alpha = u64::try_from((u128::from(stream.next_u64()) * u128::from(ANCHOR_N)) >> 64)
            .unwrap_or(0);
        let beta = u64::try_from((u128::from(stream.next_u64()) * u128::from(ANCHOR_N)) >> 64)
            .unwrap_or(0);
        let raw = crate::table::affine_combo(alpha, beta, &g, &k, &p);
        // 4-class and 8-class folds agree exactly (point and alias).
        let (x4, y4, j4) = crate::walk::canonicalize(&raw.x, &raw.y, &p, &i_sq);
        let (x8, y8, j8) = crate::walk::canonicalize8(&raw.x, &raw.y, &p, &i_sq);
        assert_eq!(
            (x4, y4, j4),
            (x8, y8, j8),
            "8-class fold == 4-class fold on the anchor curve"
        );
        // The alias remap stays bookkeeping-exact: the mu image of the
        // coefficients lands on the representative.
        let img = crate::table::affine_combo(
            crate::scalar::mul_n(alpha, mu[j8], ANCHOR_N),
            crate::scalar::mul_n(beta, mu[j8], ANCHOR_N),
            &g,
            &k,
            &p,
        );
        assert_eq!(img.x, x8, "mu-image x, alias {j8}");
        assert_eq!(img.y, y8, "mu-image y, alias {j8}");
        // Class closure: the negation of any alias image is again an alias
        // image of the same orbit (negation = phi² on y² = x³ + x). Point
        // negation negates the ordinate only: -(x, y) = (x, -y).
        let modulus = p.modulus();
        for j in 0..4 {
            let img_j = crate::table::affine_combo(
                crate::scalar::mul_n(alpha, mu[j], ANCHOR_N),
                crate::scalar::mul_n(beta, mu[j], ANCHOR_N),
                &g,
                &k,
                &p,
            );
            let neg = ec::Affine {
                x: img_j.x,
                y: img_j.y.neg(modulus),
            };
            let imgs: Vec<ec::Affine<6>> = (0..4)
                .map(|t| {
                    let at = crate::scalar::mul_n(alpha, mu[t], ANCHOR_N);
                    let bt = crate::scalar::mul_n(beta, mu[t], ANCHOR_N);
                    crate::table::affine_combo(at, bt, &g, &k, &p)
                })
                .collect();
            assert!(
                imgs.contains(&neg),
                "negation of alias {j} stays in the orbit"
            );
        }
    }
}

/// The b != 0 acceptance: the corpus hidden-vector parameters pass
/// `on_curve` with their nonzero `(a, b)` pair, and a small `b != 0` curve
/// runs the engine end to end (the structural a=1 walk with a nonzero b).
#[test]
fn hidden_vector_b_nonzero_on_curve_and_small_b_nonzero_solve() {
    // Part 1 - the corpus hidden-vector parameters: the nonzero (a, b) pair
    // satisfies the curve equation, so points constructed on it pass the
    // `on_curve` b != 0 acceptance. The ordinate comes from the p % 4 == 3
    // square root (same construction part 2 uses); rejecting random (x, y)
    // pairs would need ~p iterations to land on the curve.
    let p64 = MontParams::<1>::new([HV64_P]).expect("odd prime");
    let a_mont = p64.to_mont(&fe::Fe::<1>::from_limbs([HV64_A]));
    let b_mont = p64.to_mont(&fe::Fe::<1>::from_limbs([HV64_B]));
    let sqrt_mod = |r: u64| -> Option<u64> {
        // HV64_P % 4 == 3: the root is r^((p+1)/4) when it checks out.
        let m = u128::from(HV64_P);
        let mut acc = 1_u128;
        let mut base = u128::from(r % HV64_P);
        let mut e = (u128::from(HV64_P) + 1) / 4;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % m;
            }
            base = base * base % m;
            e >>= 1;
        }
        let y = u64::try_from(acc).unwrap_or(0);
        if u128::from(y) * u128::from(y) % m == u128::from(r) {
            Some(y)
        } else {
            None
        }
    };
    let mut stream = crate::rng::SplitMix64::new(0x00C0_FFEE);
    let mut found = 0_usize;
    let mut gx = fe::Fe::<1>::from_limbs([0]);
    let mut gy = fe::Fe::<1>::from_limbs([0]);
    while found < 2 {
        let x = stream.next_u64() % HV64_P;
        let m = u128::from(HV64_P);
        let x3 = u128::from(x) * u128::from(x) % m * u128::from(x) % m;
        let rhs = (x3 + u128::from(HV64_A) * u128::from(x) + u128::from(HV64_B)) % m;
        let Some(y) = sqrt_mod(u64::try_from(rhs).unwrap_or(0)) else {
            continue;
        };
        if y == 0 {
            continue;
        }
        let pt = Aff1 {
            x: p64.to_mont(&fe::Fe::<1>::from_limbs([x])),
            y: p64.to_mont(&fe::Fe::<1>::from_limbs([y])),
        };
        if pt.on_curve(&a_mont, &b_mont, &p64) {
            if found == 0 {
                gx = pt.x;
                gy = pt.y;
            }
            found += 1;
        }
    }
    let g_hv = Aff1 { x: gx, y: gy };
    assert!(
        g_hv.on_curve(&a_mont, &b_mont, &p64),
        "HV64 membership with b != 0"
    );

    // Part 2 - a small a = 1, b != 0 curve, end to end through the engine.
    // The generator is any point whose ladder order is comfortably large;
    // the subgroup order IS the ladder order (no point counting).
    let p = 100_003_u64; // prime
    let pm = MontParams::<1>::new([p]).expect("small prime");
    let unit = pm.r1();
    let bb = pm.to_mont(&fe::Fe::<1>::from_limbs([2]));
    let sqrt_mod = |r: u64| -> Option<u64> {
        // p % 4 == 3: the root is r^((p+1)/4) when it checks out.
        let mut acc = 1_u128;
        let mut base = u128::from(r % p);
        let mut e = u128::from((p + 1) / 4);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % u128::from(p);
            }
            base = base * base % u128::from(p);
            e >>= 1;
        }
        let y = u64::try_from(acc).unwrap_or(0);
        if y * y % p == r { Some(y) } else { None }
    };
    let mut g_small = None;
    for x in 1_u64..200 {
        let rhs = (x * x % p * x + x + 2) % p;
        let Some(y) = sqrt_mod(rhs) else { continue };
        if y == 0 {
            continue;
        }
        let cand = Aff1 {
            x: pm.to_mont(&fe::Fe::<1>::from_limbs([x])),
            y: pm.to_mont(&fe::Fe::<1>::from_limbs([y])),
        };
        if !cand.on_curve(&unit, &bb, &pm) {
            continue;
        }
        // Ladder order: repeated Jacobian addition until the identity.
        let g_j = ec::Jac::<1>::from_affine(&cand, &pm);
        let mut acc = g_j;
        let mut order = 1_u64;
        while !acc.is_zero() && order <= 4 * p + 8 {
            acc = acc.full_add(&g_j, &pm);
            order += 1;
        }
        if order > 1000 {
            g_small = Some((cand, order));
            break;
        }
    }
    let Some((g_small, n_small)) = g_small else {
        panic!("no large-order point on the small b!=0 curve");
    };
    let kk = 123_456_u64 % n_small;
    let kk = if kk == 0 { 1 } else { kk };
    let k_target = ec::mul_affine(&g_small, &[kk], &pm);
    let (buf, sink) = sink_small();
    let config = Config {
        seed: 5,
        jobs: NonZeroUsize::MIN,
        dp_bits: Some(4),
    };
    let outcome = Engine::solve(
        &pm,
        &g_small,
        &k_target,
        &unit,
        n_small,
        Mode::<1>::Plain,
        config,
        &sink,
    )
    .expect("small b!=0 solve");
    assert_eq!(outcome.k, kk, "small-curve engine solve, b != 0");
    assert!(
        !buf.lock().map_or(true, |b| b.is_empty()),
        "sink saw records"
    );
    // Brute-force cross-check on the same instance.
    assert_eq!(
        brute_force(n_small, &g_small, &k_target, &unit, &pm),
        Some(kk)
    );
}

#[test]
fn small_b_nonzero_engine_progress() {
    // Diagnostic: ladder-order generator on the small b!=0 curve, then the
    // engine loop driven by hand with counters printed.
    let p = 100_003_u64;
    let pm = MontParams::<1>::new([p]).expect("small prime");
    let unit = pm.r1();
    let bb = pm.to_mont(&fe::Fe::<1>::from_limbs([2]));
    let sqrt_mod = |r: u64| -> Option<u64> {
        let mut acc = 1_u128;
        let mut base = u128::from(r % p);
        let mut e = u128::from((p + 1) / 4);
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % u128::from(p);
            }
            base = base * base % u128::from(p);
            e >>= 1;
        }
        let y = u64::try_from(acc).unwrap_or(0);
        if y * y % p == r { Some(y) } else { None }
    };
    let mut g_small = None;
    for x in 2_u64..50 {
        let rhs = (x * x % p * x + x + 2) % p;
        let Some(y) = sqrt_mod(rhs) else { continue };
        if y == 0 {
            continue;
        }
        let cand = Aff1 {
            x: pm.to_mont(&fe::Fe::<1>::from_limbs([x])),
            y: pm.to_mont(&fe::Fe::<1>::from_limbs([y])),
        };
        if !cand.on_curve(&unit, &bb, &pm) {
            continue;
        }
        let g_j = ec::Jac::<1>::from_affine(&cand, &pm);
        let mut acc = g_j;
        let mut order = 1_u64;
        while !acc.is_zero() && order <= 4 * p + 8 {
            acc = acc.full_add(&g_j, &pm);
            order += 1;
        }

        if order > 1000 {
            g_small = Some((cand, order));
            break;
        }
    }
    let Some((g, n)) = g_small else {
        panic!("no gen");
    };
    let kk = 123_u64 % n;
    let kk = if kk == 0 { 1 } else { kk };
    let target = ec::mul_affine(&g, &[kk], &pm);

    let table = WalkTable::build(&pm, &g, &target, &unit, n, None, 5);

    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_r: &DpRecord<1>| {};
    let ctx = Ctx::<1, false> {
        p: &pm,
        g,
        k: target,
        curve_a: unit,
        table: &table,
        seed: 5,
        n,
        epoch: 0,
        mu: [1, 0, 0, 0],
        i_sqrt: fe::Fe::from_limbs([0]),
        mask: 0xF,
        cap: 0,
        expect8: 0,
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };

    let mut squad = crate::squad::Squad::<1, false>::new(0, &ctx);

    for batch in 0..100_000 {
        if shared.stopping() {
            break;
        }
        squad.batch(&ctx);
        if batch % 500 == 0 {
            println!(
                "batch {batch} steps {} dps {}",
                shared.steps(),
                shared.dps()
            );
        }
    }

    assert_eq!(shared.result(), Some(kk));
}

fn sink_small() -> (
    &'static Mutex<Vec<(u64, u64, u64)>>,
    impl Fn(&DpRecord<1>) + Sync + 'static,
) {
    let buf: &'static Mutex<Vec<(u64, u64, u64)>> = Box::leak(Box::new(Mutex::new(Vec::new())));
    let sink = move |rec: &DpRecord<1>| {
        if let Ok(mut guard) = buf.lock() {
            guard.push((*rec.x.limbs().first().unwrap_or(&0), rec.a, rec.b));
        }
    };
    (buf, sink)
}

#[test]
fn phi_eigen_root_and_mul_conventions() {
    let (p, g, k) = anchor();
    let lam = anchor_eigen_lambda(&p, &g);
    // Jacobian addition agrees with the ladder on independent points.
    let g1 = ec::mul_affine(&g, &[1], &p);
    let g3 = ec::mul_affine(&g, &[3], &p);
    let g4 = ec::mul_affine(&g, &[4], &p);
    let sum = ec::Jac::from_affine(&g1, &p)
        .full_add(&ec::Jac::from_affine(&g3, &p), &p)
        .to_affine(&p);
    assert_eq!(sum, g4, "1G+3G == 4G");
    // affine_combo degenerate halves.
    assert_eq!(
        crate::table::affine_combo(5, 0, &g, &k, &p),
        ec::mul_affine(&g, &[5], &p)
    );
    assert_eq!(
        crate::table::affine_combo(0, 7, &g, &k, &p),
        ec::mul_affine(&k, &[7], &p)
    );
    // With the order-4 root, the mu image of a point's coefficients
    // reproduces the canonical representative exactly (the bookkeeping
    // contract the whole auto mode rests on).
    let i_sq = anchor_i(&p);
    let mu = crate::table::mu_table(lam, ANCHOR_N);
    let mut stream = crate::rng::SplitMix64::new(crate::rng::label_hash(7, "phi-pairs"));
    for _ in 0..8 {
        let alpha = u64::try_from((u128::from(stream.next_u64()) * u128::from(ANCHOR_N)) >> 64)
            .unwrap_or(0);
        let beta = u64::try_from((u128::from(stream.next_u64()) * u128::from(ANCHOR_N)) >> 64)
            .unwrap_or(0);
        let raw = crate::table::affine_combo(alpha, beta, &g, &k, &p);
        let (cx, cy, j) = crate::walk::canonicalize(&raw.x, &raw.y, &p, &i_sq);
        let img = crate::table::affine_combo(
            crate::scalar::mul_n(alpha, mu[j], ANCHOR_N),
            crate::scalar::mul_n(beta, mu[j], ANCHOR_N),
            &g,
            &k,
            &p,
        );
        assert_eq!(img.x, cx, "mu-image x, alias {j}");
        assert_eq!(img.y, cy, "mu-image y, alias {j}");
    }
}

#[test]
fn engine_rejects_zero_order() {
    let (p, g, k) = anchor();
    let config = Config {
        seed: 1,
        jobs: NonZeroUsize::MIN,
        dp_bits: None,
    };
    let noop = |_: &DpRecord<6>| {};
    let err = Engine::solve(
        &p,
        &g,
        &k,
        &anchor_a(&p),
        0,
        Mode::<6>::Plain,
        config,
        &noop,
    )
    .expect_err("zero order rejected");
    assert_eq!(err, EngineError::ZeroOrder);
}

#[test]
fn shared_result_slot_first_writer_wins() {
    let shared = Shared::new();
    assert_eq!(shared.result(), None);
    shared.solve_with(11);
    shared.solve_with(22);
    assert_eq!(shared.result(), Some(11));
    assert!(shared.stopping());
}

// ---------------------------------------------------------------------------
// Resume, the identity guards, the small-order scan, lazy canonicalization
// ---------------------------------------------------------------------------

/// `y^2 = x^3 + x + 2` over F(100003) with the first generator whose ladder
/// order exceeds the brute-force bound: `(params, G, order)`.
fn small_curve() -> (MontParams<1>, Aff1, u64) {
    let p = 100_003_u64;
    let pm = MontParams::<1>::new([p]).expect("small prime");
    let unit = pm.r1();
    let bb = pm.to_mont(&fe::Fe::<1>::from_limbs([2]));
    for x in 1_u64..p {
        let rhs = (x * x % p * x + x + 2) % p;
        // p = 3 mod 4: the candidate root is rhs^((p + 1) / 4).
        let mut y = 1_u64;
        let mut base = rhs;
        let mut e = p.div_ceil(4);
        while e > 0 {
            if e & 1 == 1 {
                y = y * base % p;
            }
            base = base * base % p;
            e >>= 1;
        }
        let cand = Aff1 {
            x: pm.to_mont(&fe::Fe::<1>::from_limbs([x])),
            y: pm.to_mont(&fe::Fe::<1>::from_limbs([y])),
        };
        if y == 0 || !cand.on_curve(&unit, &bb, &pm) {
            continue;
        }
        let mut acc = ec::Jac::<1>::from_affine(&cand, &pm);
        let mut order = 1_u64;
        while !acc.is_zero() {
            acc.mixed_add_a(&cand, &unit, &pm);
            order += 1;
        }
        if order > 4 * crate::engine::BRUTE_FORCE_MAX {
            return (pm, cand, order);
        }
    }
    panic!("no large-order point on the small curve");
}

/// The registry record of `a·G + b·K` (plain-domain coordinates).
fn record_of(coef_g: u64, coef_k: u64, base: &Aff1, key: &Aff1, pm: &MontParams<1>) -> DpRecord<1> {
    let pt = crate::table::combo_checked(coef_g, coef_k, base, key, &pm.r1(), pm)
        .expect("not the identity");
    let (px, py) = crate::dp::to_plain(&pt.x, &pt.y, pm);
    DpRecord {
        x: px,
        y: py,
        a: coef_g,
        b: coef_k,
        step: 0,
    }
}

#[test]
fn resume_resolves_at_once_when_prior_records_collide() {
    let (pm, g, n) = small_curve();
    let secret = 54_321_u64 % n;
    let k_pt = ec::mul_affine(&g, &[secret], &pm);
    // Two descriptions of one point: (a, b) and (a + secret, b - 1).
    let first = record_of(777, 4242, &g, &k_pt, &pm);
    let second = DpRecord {
        a: crate::scalar::add_n(first.a, secret, n),
        b: crate::scalar::sub_n(first.b, 1, n),
        ..first
    };
    assert_eq!(
        record_of(second.a, second.b, &g, &k_pt, &pm).x,
        first.x,
        "same point by construction"
    );
    let (buf, sink) = sink_small();
    let config = Config {
        seed: 5,
        jobs: NonZeroUsize::MIN,
        dp_bits: Some(4),
    };
    let outcome = Engine::resume(
        &pm,
        &g,
        &k_pt,
        &pm.r1(),
        n,
        Mode::<1>::Plain,
        config,
        &[first, second],
        &sink,
    )
    .expect("prior collision resolves");
    assert_eq!(outcome.k, secret);
    assert_eq!(outcome.telemetry.steps, 0, "no walk ran");
    assert!(
        buf.lock().is_ok_and(|b| b.is_empty()),
        "reloaded records are not echoed to the sink"
    );
}

#[test]
fn resume_walks_new_ground_against_the_reloaded_registry() {
    let (pm, g, n) = small_curve();
    let secret = 98_765_u64 % n;
    let k_pt = ec::mul_affine(&g, &[secret], &pm);
    let config = Config {
        seed: 11,
        jobs: NonZeroUsize::MIN,
        dp_bits: Some(4),
    };
    let collected = Mutex::new(Vec::new());
    let collect = |rec: &DpRecord<1>| {
        if let Ok(mut guard) = collected.lock() {
            guard.push(*rec);
        }
    };
    let fresh = Engine::solve(
        &pm,
        &g,
        &k_pt,
        &pm.r1(),
        n,
        Mode::<1>::Plain,
        config,
        &collect,
    )
    .expect("fresh solve");
    assert_eq!(fresh.k, secret);
    let prior = collected.lock().map_or_default(|guard| guard.clone());
    assert!(prior.len() > 4, "the fresh run logged distinguished points");
    // Every logged record satisfies the registry invariant.
    for rec in &prior {
        assert_eq!(
            record_of(rec.a, rec.b, &g, &k_pt, &pm),
            DpRecord { step: 0, ..*rec }
        );
    }
    let noop = |_rec: &DpRecord<1>| {};
    let resumed = Engine::resume(
        &pm,
        &g,
        &k_pt,
        &pm.r1(),
        n,
        Mode::<1>::Plain,
        config,
        &prior,
        &noop,
    )
    .expect("resumed solve");
    assert_eq!(resumed.k, secret, "the resumed run lands on the same k");
}

#[test]
fn a_resume_epoch_reroots_the_walk_starts() {
    let (pm, g, n) = small_curve();
    let k_pt = ec::mul_affine(&g, &[4321 % n], &pm);
    let table = WalkTable::build(&pm, &g, &k_pt, &pm.r1(), n, None, 11);
    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_rec: &DpRecord<1>| {};
    let start_of = |epoch: u64| {
        let ctx = Ctx::<1, false> {
            p: &pm,
            g,
            k: k_pt,
            curve_a: pm.r1(),
            table: &table,
            seed: 11,
            epoch,
            n,
            mu: [1, 0, 0, 0],
            i_sqrt: fe::Fe::from_limbs([0]),
            mask: 0xF,
            cap: u64::MAX,
            expect8: u64::MAX,
            registry: &registry,
            sink: &noop,
            shared: &shared,
        };
        let squad = crate::squad::Squad::<1, false>::new(0, &ctx);
        (squad.walk_state(0), squad.walk_state(SQUAD_W - 1))
    };
    // Replaying the same starts against a reloaded registry would only
    // retrace the old walks; a nonzero epoch must move every start, and
    // the same epoch must reproduce them.
    assert_ne!(
        start_of(0),
        start_of(7),
        "epoch 7 starts differ from a fresh run's"
    );
    assert_ne!(start_of(7), start_of(8), "each epoch has its own starts");
    assert_eq!(start_of(7), start_of(7), "an epoch is deterministic");
}

#[test]
fn identity_combinations_are_never_walk_points() {
    let (pm, g, n) = small_curve();
    let secret = 31_337_u64 % n;
    let k_pt = ec::mul_affine(&g, &[secret], &pm);
    // a + secret * b = 0 (mod n): the combination is the identity.
    for b in [1_u64, 2, 999] {
        let a = crate::scalar::sub_n(0, crate::scalar::mul_n(secret, b, n), n);
        assert!(
            crate::table::combo_checked(a, b, &g, &k_pt, &pm.r1(), &pm).is_none(),
            "{a}*G + {b}*K is the identity"
        );
    }
    assert!(crate::table::combo_checked(0, 0, &g, &k_pt, &pm.r1(), &pm).is_none());
    assert!(crate::table::combo_checked(1, 0, &g, &k_pt, &pm.r1(), &pm).is_some_and(|pt| pt == g));
}

#[test]
fn small_orders_are_scanned_not_walked() {
    let (pm, g, n) = small_curve();
    // A subgroup of small order: cofactor-multiply the generator.
    let small = (2..=crate::engine::BRUTE_FORCE_MAX)
        .rev()
        .find(|d| n % d == 0)
        .expect("the order has a small divisor");
    let base = ec::mul_affine(&g, &[n / small], &pm);
    let noop = |_rec: &DpRecord<1>| {};
    let config = Config {
        seed: 1,
        jobs: NonZeroUsize::MIN,
        dp_bits: None,
    };
    for secret in [1_u64, 2, small - 1] {
        let target = ec::mul_affine(&base, &[secret], &pm);
        assert_eq!(
            brute_force(small, &base, &target, &pm.r1(), &pm),
            Some(secret)
        );
        let outcome = Engine::solve(
            &pm,
            &base,
            &target,
            &pm.r1(),
            small,
            Mode::<1>::Plain,
            config,
            &noop,
        )
        .expect("scan");
        assert_eq!(
            (outcome.k, outcome.telemetry.steps),
            (secret, 0),
            "order {small}: solved without a walk"
        );
    }
    // A target outside the subgroup is a clean miss, not an endless run.
    assert_eq!(brute_force(small, &base, &g, &pm.r1(), &pm), None);
    assert_eq!(
        Engine::solve(
            &pm,
            &base,
            &g,
            &pm.r1(),
            small,
            Mode::<1>::Plain,
            config,
            &noop
        ),
        Err(EngineError::NoResult)
    );
}

#[test]
fn lazy_canonicalize_is_the_four_way_minimum() {
    let (p, _g, _k) = anchor();
    let i = anchor_i(&p);
    let modulus = p.modulus();
    let mut stream = crate::rng::SplitMix64::new(0x00CA_2026);
    let reference = |x: &Fe6, y: &Fe6| {
        let neg_x = x.neg(modulus);
        let iy = p.mul(&i, y);
        let cands = [
            (*x, *y),
            (neg_x, iy),
            (*x, y.neg(modulus)),
            (neg_x, iy.neg(modulus)),
        ];
        let mut best = 0_usize;
        for (j, cand) in cands.iter().enumerate().skip(1) {
            if crate::walk::xy_less(&cand.0, &cand.1, &cands[best].0, &cands[best].1) {
                best = j;
            }
        }
        (cands[best].0, cands[best].1, best)
    };
    let zero = fe::Fe::<6>::from_limbs([0; 6]);
    let check = |x: Fe6, y: Fe6| {
        assert_eq!(
            crate::walk::canonicalize(&x, &y, &p, &i),
            reference(&x, &y),
            "x = {x:?}, y = {y:?}"
        );
    };
    for _ in 0..4096 {
        let x = p.to_mont(&fe::Fe::<6>::from_limbs(core::array::from_fn(|_| {
            stream.next_u64() >> 1
        })));
        let y = p.to_mont(&fe::Fe::<6>::from_limbs(core::array::from_fn(|_| {
            stream.next_u64() >> 1
        })));
        check(x, y);
        // The ties: x = 0 (all abscissas equal) and y = 0 (ordinates equal).
        check(zero, y);
        check(x, zero);
    }
    check(zero, zero);
}

// ---------------------------------------------------------------------------
// Throughput probe
// ---------------------------------------------------------------------------

/// Nanoseconds per walk step of `squad.batch`, the minimum over `reps` timed
/// blocks of `batches` batches each (after a warm-up).
fn time_batches<const AUTO: bool>(ctx: &Ctx<'_, 6, AUTO>, reps: usize, batches: usize) -> f64 {
    let mut squad = crate::squad::Squad::<6, AUTO>::new(0, ctx);
    for _ in 0..64 {
        squad.batch(ctx);
    }
    let steps = u32::try_from(batches * SQUAD_W).unwrap_or(u32::MAX);
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let started = std::time::Instant::now();
        for _ in 0..batches {
            squad.batch(ctx);
        }
        best = best.min(started.elapsed().as_secs_f64() * 1e9 / f64::from(steps));
    }
    best
}

fn bench_walk_step_inner() {
    let (p, g, k) = anchor();
    let i_sq = anchor_i(&p);
    let lam = anchor_eigen_lambda(&p, &g);
    let bits = crate::scalar::dp_bits(ANCHOR_N, None);
    let shared = Shared::new();
    let registry = crate::dp::DpRegistry::new();
    let noop = |_r: &DpRecord<6>| {};
    let auto_table = WalkTable::build(
        &p,
        &g,
        &k,
        &anchor_a(&p),
        ANCHOR_N,
        Some((lam, i_sq)),
        0xBE_AC4,
    );
    let auto = Ctx::<6, true> {
        p: &p,
        g,
        k,
        curve_a: anchor_a(&p),
        table: &auto_table,
        seed: 0xBE_AC4,
        epoch: 0,
        n: ANCHOR_N,
        mu: crate::table::mu_table(lam, ANCHOR_N),
        i_sqrt: i_sq,
        mask: crate::scalar::dp_mask(bits),
        cap: crate::engine::walk_cap(bits),
        expect8: u64::MAX,
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };
    let plain_table = WalkTable::build(&p, &g, &k, &anchor_a(&p), ANCHOR_N, None, 0xBE_AC4);
    let plain = Ctx::<6, false> {
        p: &p,
        g,
        k,
        curve_a: anchor_a(&p),
        table: &plain_table,
        seed: 0xBE_AC4,
        epoch: 0,
        n: ANCHOR_N,
        mu: [1, 0, 0, 0],
        i_sqrt: fe::Fe::from_limbs([0_u64; 6]),
        mask: crate::scalar::dp_mask(bits),
        cap: crate::engine::walk_cap(bits),
        expect8: u64::MAX,
        registry: &registry,
        sink: &noop,
        shared: &shared,
    };
    println!(
        "bench_walk_step: auto {:.1} ns/step, plain {:.1} ns/step (384-bit anchor curve, one thread, minimum of 9 blocks)",
        time_batches(&auto, 9, 300),
        time_batches(&plain, 9, 300)
    );
}

/// Not a test: prints the single-thread step time of the batch kernel in
/// both modes, the number every hot-path change is judged by.
#[test]
#[ignore = "bench: prints ns per walk step; run with --release -- --ignored bench_walk_step --nocapture"]
fn bench_walk_step() {
    let handle = std::thread::Builder::new()
        .name("bench-walk-step".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(bench_walk_step_inner)
        .expect("spawn bench thread");
    handle.join().expect("bench thread panicked");
}
