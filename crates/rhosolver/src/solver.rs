//! Problem parsing, validation, and the width-erased solve facade.
//!
//! [`Prepared`] is the crate's workhorse: it parses one [`Problem`] against
//! the check battery, derives the automorphism constants, and dispatches
//! the const-generic engine/PH machinery behind a width-free API. The bin
//! never sees a limb count.

use core::num::NonZeroUsize;

use fe::MontParams;

use crate::derive;
use crate::error::{Check, Error};
use crate::lambda;
use crate::num::{self, Wide};
use crate::problem::Problem;
use crate::{Result, envelope};

/// The largest order the engine admits: scalars are single `u64`s
/// (`rho` crate docs).
const MAX_ORDER_BITS: u32 = 64;

/// How far the square-root routine looks for a quadratic non-residue
/// before concluding the modulus is not prime.
const NON_RESIDUE_SEARCH_MAX: u64 = 4096;

/// Knobs of one solve; the per-problem `mode`/`seed` overrides live on the
/// problem itself and win over `want_auto` / `seed` here.
#[derive(Copy, Clone, Debug)]
pub struct SolveOpts {
    /// Worker squads; one thread each.
    pub jobs: NonZeroUsize,
    /// Master seed when the problem does not override it.
    pub seed: u64,
    /// `false` reproduces the `--plain` CLI escape.
    pub want_auto: bool,
    /// The `--dp-bits` density override, verbatim for the engine.
    pub dp_bits: Option<u32>,
}

/// A solved problem: the verified scalar plus everything the envelope and
/// the DP log need. Width-free by construction.
#[derive(Clone, Debug)]
pub struct SolveOut {
    /// `k` with `kG == K`, `0 <= k < n`.
    pub k: u64,
    /// The in-process `kG == K` recheck (never trusted from a log).
    pub verified: bool,
    /// `"auto"` or `"plain"` — the mode that actually ran.
    pub mode_used: &'static str,
    /// Engine counters (steps/batches/dps/escapes/restarts/threads).
    pub telemetry: rho::Telemetry,
    /// Human-readable annotations (auto fallback, composite route).
    pub notes: Vec<String>,
}

/// Fully-parsed raw values, width-agnostic, shared by every typed path.
pub(crate) struct Parsed {
    p: Wide,
    a: Wide,
    b: Wide,
    gx: Wide,
    gy: Wide,
    kx: Wide,
    ky: Wide,
    /// The supplied subgroup order, when the document carries one; absent,
    /// the order is derived at load (see [`derive::derive_order`]).
    n: Option<u64>,
    /// The supplied factorization entries (lexically parsed, `> 1`,
    /// 64-bit); validated against the established order in
    /// [`prepare_typed`].
    factors_given: Option<Vec<u64>>,
}

// The automorphism constants in engine-ready form: `lambda::AutoSetup<L>`.

/// The typed core: every const-generic fact of one problem.
struct Inner<const L: usize> {
    p: MontParams<L>,
    g: ec::Affine<L>,
    k: ec::Affine<L>,
    n: u64,
    /// Prime-power factorization `(q, e)` with `prod q^e == n`.
    factors: Vec<(u64, u32)>,
    /// The curve coefficient actually in force: the plain one when the
    /// problem normalized onto the a = 1 class, the true `a` otherwise
    /// (the engine's general-a ladder path).
    curve_a: fe::Fe<L>,
    /// `Ok` when the automorphism machinery is usable; `Err` carries the
    /// plain-fallback reason (the warning path).
    auto: core::result::Result<lambda::AutoSetup<L>, String>,
    n_is_prime: bool,
}

impl<const L: usize> Inner<L> {
    /// Whether the automorphism constants derived (`Ok` half of `auto`).
    const fn auto_ok(&self) -> bool {
        self.auto.is_ok()
    }

    /// The established subgroup order (supplied-and-proved or derived).
    const fn order(&self) -> u64 {
        self.n
    }

    /// Whether the prime-`n` engine fast path applies.
    const fn prime_path(&self) -> bool {
        self.n_is_prime
    }
    /// The engine path: one direct `Engine::solve` (the prime-`n` fast
    /// path).
    fn run_engine(
        &self,
        auto: Option<&lambda::AutoSetup<L>>,
        opts: &SolveOpts,
    ) -> Result<rho::Outcome> {
        let mode = match auto {
            None => rho::Mode::Plain,
            Some(a) => rho::Mode::Auto {
                lambda: a.lambda,
                i_sqrt: a.i_sqrt,
            },
        };
        let config = rho::Config {
            seed: opts.seed,
            jobs: opts.jobs,
            dp_bits: opts.dp_bits,
        };
        // The engine reports every accepted distinguished point; nothing
        // here keeps them.
        let sink = |_rec: &rho::DpRecord<L>| {};
        rho::Engine::solve::<L>(
            &self.p,
            &self.g,
            &self.k,
            &self.curve_a,
            self.n,
            mode,
            config,
            &sink,
        )
        .map_err(|engine_err| match engine_err {
            rho::EngineError::ZeroOrder => Error::Unsupported {
                reason: String::from("subgroup order is zero"),
            },
            rho::EngineError::NoResult => Error::NoSolution,
        })
    }

    /// The in-process verification: `kG == K`, compared projectively. The
    /// identity equals no affine `K` — its affine image is the zero pair,
    /// a genuine 2-torsion point on every `b = 0` curve.
    fn verify(&self, k: u64) -> bool {
        ec::mul_equals_a::<L>(&self.g, &[k], &self.curve_a, &self.k, &self.p)
    }

    /// One discrete log in a prime-order `q` subgroup, plain walk. The
    /// engine scans orders up to its brute-force bound and walks beyond.
    /// `target` is not the identity (the caller handles a zero digit).
    fn dlog_prime(
        &self,
        base: &ec::Affine<L>,
        target: &ec::Jac<L>,
        q: u64,
        seed: u64,
        jobs: NonZeroUsize,
    ) -> Option<u64> {
        let config = rho::Config {
            seed,
            jobs,
            dp_bits: None,
        };
        let sink = |_rec: &rho::DpRecord<L>| {};
        let target_aff = target.to_affine(&self.p);
        let outcome = rho::Engine::solve::<L>(
            &self.p,
            base,
            &target_aff,
            &self.curve_a,
            q,
            rho::Mode::Plain,
            config,
            &sink,
        )
        .ok()?;
        Some(outcome.k)
    }

    /// The Pohlig-Hellman driver: prime-power lifts digit
    /// by digit, CRT at the end, in-process verification.
    fn solve_composite(&self, seed: u64, jobs: NonZeroUsize) -> Result<SolveOut> {
        let mut acc = 0_u128;
        for (q, e) in self.factors.iter().copied() {
            let qe = prime_power(q, e)?;
            let m = self.n / qe;
            // gamma = (n/q^e) G, order q^e; h = (n/q^e) K = k gamma.
            let gamma_j = ec::scalar_mul_a::<L>(&self.g, &[m], &self.curve_a, &self.p);
            let gamma = gamma_j.to_affine(&self.p);
            let h_j = ec::scalar_mul_a::<L>(&self.k, &[m], &self.curve_a, &self.p);
            // gamma_1 = q^(e-1) gamma, order q — the digit-lift base.
            let qem1 = if e == 0 { 1_u64 } else { q.pow(e - 1) };
            let g1_j = ec::scalar_mul_a::<L>(&gamma, &[qem1], &self.curve_a, &self.p);
            let g1 = g1_j.to_affine(&self.p);
            // Hensel digits.
            let mut x = 0_u128;
            let hj = h_j;
            for j in 0..e {
                let shift = power(q, e - 1 - j)?;
                // r = h - x*gamma  (x < q^e <= 2^64: single-limb scalar)
                let xu = u64::try_from(x).unwrap_or(0);
                let xg = ec::scalar_mul_a::<L>(&gamma, &[xu], &self.curve_a, &self.p);
                let rx = xg.x;
                let ry = xg.y.neg(self.p.modulus());
                let r = hj.full_add_a(
                    &ec::Jac {
                        x: rx,
                        y: ry,
                        z: xg.z,
                    },
                    &self.curve_a,
                    &self.p,
                );
                let c = if r.is_zero() {
                    0_u64
                } else {
                    let r_aff = r.to_affine(&self.p);
                    let t = ec::scalar_mul_a::<L>(&r_aff, &[shift], &self.curve_a, &self.p);
                    if t.is_zero() {
                        0_u64
                    } else {
                        let stream = rho::label_hash(seed, "ph");
                        let personal =
                            rho::mix64(rho::mix64(stream ^ q.rotate_left(1)) ^ u64::from(j));
                        self.dlog_prime(&g1, &t, q, personal, jobs)
                            .ok_or(Error::NoSolution)?
                    }
                };
                x += u128::from(c) * u128::from(power(q, j)?);
            }
            // CRT weight: m * m^-1 (mod q^e).
            let x = u64::try_from(x).map_err(|_| Error::NoSolution)?;
            let minv = num::inv_u64(m % qe, qe).ok_or(Error::NoSolution)?;
            let term = (u128::from(x) * u128::from(m)) % u128::from(self.n);
            let term = (term * u128::from(minv)) % u128::from(self.n);
            acc = (acc + term) % u128::from(self.n);
        }
        let k = u64::try_from(acc).map_err(|_| Error::Unsupported {
            reason: String::from("recombined exponent exceeds 64 bits"),
        })?;
        if !self.verify(k) {
            return Err(Error::NoSolution);
        }
        Ok(SolveOut {
            k,
            verified: true,
            mode_used: "plain",
            // A PH recombination runs no top-level walk; counters are the
            // honest zeros (the inner solves are sub-problems, not the run).
            telemetry: rho::Telemetry::default(),
            notes: vec![String::from("composite order: Pohlig-Hellman route")],
        })
    }

    /// Mode dispatch: composite orders take the PH route, prime orders the
    /// direct engine call with the resolved mode (auto fallback included).
    fn solve(&self, want_auto: bool, opts: &SolveOpts) -> Result<SolveOut> {
        if !self.n_is_prime {
            let mut out = self.solve_composite(opts.seed, opts.jobs)?;
            if want_auto {
                out.notes.push(String::from(
                    "mode auto ignored: composite order walks the Pohlig-Hellman route",
                ));
            }
            return Ok(out);
        }
        let mut notes = Vec::new();
        let mut auto = None;
        let mut mode_used = "plain";
        let scanned = self.n <= rho::BRUTE_FORCE_MAX;
        if scanned {
            notes.push(String::from("small order: linear scan, no walk"));
        }
        if want_auto && !scanned {
            match &self.auto {
                Ok(setup) => {
                    auto = Some(setup);
                    mode_used = "auto";
                }
                Err(reason) => {
                    notes.push(format!("auto unavailable, plain fallback: {reason}"));
                }
            }
        }
        let outcome = self.run_engine(auto, opts)?;
        if !self.verify(outcome.k) {
            return Err(Error::NoSolution);
        }
        Ok(SolveOut {
            k: outcome.k,
            verified: true,
            mode_used,
            telemetry: outcome.telemetry,
            notes,
        })
    }
}

/// `q^e` with overflow honesty (every real value divides `n < 2^64`).
fn prime_power(q: u64, e: u32) -> Result<u64> {
    power(q, e)
}

/// `q^e` as `u64`; `None`-shaped overflow maps to `Unsupported`.
fn power(q: u64, e: u32) -> Result<u64> {
    u64::checked_pow(q, e).ok_or(Error::Unsupported {
        reason: String::from("prime power exceeds 64 bits"),
    })
}

/// The width-erased handle returned by [`Prepared::prepare`].
pub struct Prepared {
    inner: PreparedE,
    /// The problem id, defaulted to `problem-N` when absent (N = the
    /// 0-based batch index).
    id: String,
    /// The echo block, precomputed in canonical decimal.
    echo: envelope::Echo,
    n: u64,
    /// Whether the automorphism mode resolved (the `Ok` half of `Inner::auto`).
    auto_ok: bool,
    /// Whether the prime-`n` engine fast path applies (composite orders walk
    /// the Pohling-Hellman driver regardless of the mode request).
    prime_path: bool,
    /// The per-problem mode override; `None` defers to the CLI.
    mode_req: Option<bool>,
    /// The per-problem seed override; `None` defers to the CLI.
    seed_req: Option<u64>,
}

impl core::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Prepared")
            .field("id", &self.id)
            .field("n", &self.n)
            .field("mode_req", &self.mode_req)
            .field("seed_req", &self.seed_req)
            .finish_non_exhaustive()
    }
}

enum PreparedE {
    W1(Box<Inner<1>>),
    W2(Box<Inner<2>>),
    W3(Box<Inner<3>>),
    W4(Box<Inner<4>>),
    W5(Box<Inner<5>>),
    W6(Box<Inner<6>>),
    W7(Box<Inner<7>>),
    W8(Box<Inner<8>>),
}

macro_rules! dispatch {
    ($self:expr, $m:ident $(, $arg:expr)*) => {
        match $self {
            PreparedE::W1(ref b) => b.$m($($arg),*),
            PreparedE::W2(ref b) => b.$m($($arg),*),
            PreparedE::W3(ref b) => b.$m($($arg),*),
            PreparedE::W4(ref b) => b.$m($($arg),*),
            PreparedE::W5(ref b) => b.$m($($arg),*),
            PreparedE::W6(ref b) => b.$m($($arg),*),
            PreparedE::W7(ref b) => b.$m($($arg),*),
            PreparedE::W8(ref b) => b.$m($($arg),*),
        }
    };
}

impl Prepared {
    /// Parses and validates one problem (the full battery) and derives
    /// every per-problem constant. The subgroup order is established
    /// here: a supplied order is proved (it must annihilate the
    /// generator and divide the derived group order), an absent one is
    /// derived (CM group order + cofactor factorization, `jobs`
    /// walkers). Never panics on hostile input; every failure is a typed
    /// [`Error`] the batch isolates.
    ///
    /// # Errors
    ///
    /// [`Error::Parse`] for lexical/schema damage, [`Error::Validate`] with
    /// the named [`Check`] for curve/order/factor failures, and
    /// [`Error::Unsupported`] outside the v1 engine envelope.
    pub fn prepare(problem: &Problem, index: usize, jobs: NonZeroUsize) -> Result<Self> {
        let parsed = parse_problem(problem)?;
        let id = problem
            .id
            .clone()
            .unwrap_or_else(|| format!("problem-{index}"));
        let inner = match num::width_of(&parsed.p) {
            Some(1) => PreparedE::W1(Box::new(prepare_typed::<1>(&parsed, jobs)?)),
            Some(2) => PreparedE::W2(Box::new(prepare_typed::<2>(&parsed, jobs)?)),
            Some(3) => PreparedE::W3(Box::new(prepare_typed::<3>(&parsed, jobs)?)),
            Some(4) => PreparedE::W4(Box::new(prepare_typed::<4>(&parsed, jobs)?)),
            Some(5) => PreparedE::W5(Box::new(prepare_typed::<5>(&parsed, jobs)?)),
            Some(6) => PreparedE::W6(Box::new(prepare_typed::<6>(&parsed, jobs)?)),
            Some(7) => PreparedE::W7(Box::new(prepare_typed::<7>(&parsed, jobs)?)),
            _ => PreparedE::W8(Box::new(prepare_typed::<8>(&parsed, jobs)?)),
        };
        let n = dispatch!(inner, order);
        Ok(Self {
            mode_req: problem.mode.map(crate::problem::Mode::wants_auto),
            seed_req: problem.seed,
            auto_ok: dispatch!(inner, auto_ok),
            prime_path: dispatch!(inner, prime_path),
            inner,
            id,
            echo: echo_of(&parsed),
            n,
        })
    }

    /// The problem id (input label or the `problem-N` default).
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The subgroup order `n`.
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// The echo block, canonical decimal.
    #[must_use]
    pub fn echo(&self) -> &envelope::Echo {
        &self.echo
    }

    /// The per-problem mode override, `None` when the CLI decides.
    #[must_use]
    pub const fn mode_req(&self) -> Option<bool> {
        self.mode_req
    }

    /// The per-problem seed override, `None` when the CLI decides.
    #[must_use]
    pub const fn seed_req(&self) -> Option<u64> {
        self.seed_req
    }

    /// Whether the automorphism machinery derived for this problem.
    #[must_use]
    pub const fn auto_ok(&self) -> bool {
        self.auto_ok
    }

    /// Whether the prime-`n` direct-engine path applies (`false` = the
    /// Pohling-Hellman composite driver runs and the mode is plain).
    #[must_use]
    pub const fn prime_path(&self) -> bool {
        self.prime_path
    }

    /// Solves the problem: the scalar `k` with `kG == K`, verified.
    ///
    /// # Errors
    ///
    /// [`Error::NoSolution`] when no verified `k` emerged;
    /// [`Error::Unsupported`] for out-of-envelope degeneracies.
    pub fn solve(&self, opts: &SolveOpts) -> Result<SolveOut> {
        let want_auto = self.mode_req.unwrap_or(opts.want_auto);
        let effective = SolveOpts {
            jobs: opts.jobs,
            seed: self.seed_req.unwrap_or(opts.seed),
            want_auto,
            dp_bits: opts.dp_bits,
        };
        dispatch!(self.inner, solve, want_auto, &effective)
    }

    /// The verification probe: `kG == K` by a fresh scalar mul.
    #[must_use]
    pub fn verify_k(&self, k: u64) -> bool {
        dispatch!(self.inner, verify, k)
    }
}

/// Lexical parse of every field plus the width-free validations.
pub(crate) fn parse_problem(problem: &Problem) -> Result<Parsed> {
    let field = |name: &str, raw: &str| -> Result<Wide> {
        num::parse_any(raw).map_err(|lex| match lex {
            num::LexError::BadDigit => Error::Parse {
                detail: format!("field `{name}`: not a decimal or 0x-hex integer: `{raw}`"),
            },
            num::LexError::Overflow => Error::Parse {
                detail: format!("field `{name}`: exceeds 512 bits"),
            },
        })
    };
    let p = field("p", &problem.p)?;
    let a = field("a", &problem.a)?;
    let b = field("b", &problem.b)?;
    let gx = field("g.x", &problem.g.x)?;
    let gy = field("g.y", &problem.g.y)?;
    let kx = field("k.x", &problem.k.x)?;
    let ky = field("k.y", &problem.k.y)?;
    // The subgroup order is optional: absent, it is derived at load.
    let n = match problem.n.as_deref() {
        Some(raw) => {
            let nw = field("n", raw)?;
            // Order gates: the engine's scalars are single u64 limbs.
            if nw.iter().skip(1).any(|limb| *limb != 0) {
                return Err(Error::Unsupported {
                    reason: format!("order n exceeds {MAX_ORDER_BITS} bits (engine scalar width)"),
                });
            }
            let value = nw.first().copied().unwrap_or(0);
            if value == 0 {
                return Err(Error::Unsupported {
                    reason: String::from("order n is zero"),
                });
            }
            if value == 1 {
                return Err(Error::Unsupported {
                    reason: String::from("order n == 1: degenerate subgroup"),
                });
            }
            Some(value)
        }
        None => None,
    };
    // Range gates: the field layer's `operands < p` invariant is enforced
    // here, once, at the boundary (the range check).
    for (name, value) in [
        ("a", &a),
        ("b", &b),
        ("g.x", &gx),
        ("g.y", &gy),
        ("k.x", &kx),
        ("k.y", &ky),
    ] {
        if !num::lt(value, &p) {
            return Err(Error::Parse {
                detail: format!("field `{name}`: value is not a residue modulo p"),
            });
        }
    }
    if num::is_zero(&p) {
        return Err(Error::Parse {
            detail: String::from("field `p`: the modulus is zero"),
        });
    }
    // Prime screen on the field modulus.
    if !num::looks_prime(&p) {
        return Err(Error::Validate {
            check: Check::PNotPrime,
            detail: String::from("field modulus p failed the trial-division + Fermat screen"),
        });
    }
    // The factorization list is lexically parsed here (shape errors are
    // Parse errors); its product is validated against the established
    // order in `prepare_typed`.
    let factors_given = match problem.factors.as_deref() {
        Some(list) => {
            if list.len() > 64 {
                return Err(Error::Parse {
                    detail: String::from("field `factors`: more than 64 entries"),
                });
            }
            let mut values = Vec::with_capacity(list.len());
            for (idx, raw) in list.iter().enumerate() {
                let wide_factor = num::parse_any(raw).map_err(|_| Error::Parse {
                    detail: format!("field `factors[{idx}]`: not an integer: `{raw}`"),
                })?;
                if wide_factor.iter().skip(1).any(|limb| *limb != 0) {
                    return Err(Error::Parse {
                        detail: format!("field `factors[{idx}]`: exceeds 64 bits"),
                    });
                }
                let value = wide_factor.first().copied().unwrap_or(0);
                if value <= 1 {
                    return Err(Error::Parse {
                        detail: format!("field `factors[{idx}]`: entries must be > 1"),
                    });
                }
                values.push(value);
            }
            Some(values)
        }
        None => None,
    };
    Ok(Parsed {
        p,
        a,
        b,
        gx,
        gy,
        kx,
        ky,
        n,
        factors_given,
    })
}

/// Resolves the factorization: the input list (lexically parsed at the
/// boundary) consistency-checked against the established `n`, or trial
/// division to `10^6` with a primality-checked cofactor.
fn factors_of(n: u64, given: Option<&[u64]>) -> Result<Vec<(u64, u32)>> {
    let mut acc: std::collections::BTreeMap<u64, u32> = std::collections::BTreeMap::new();
    if let Some(list) = given {
        let mut product = 1_u128;
        for value in list.iter().copied() {
            for (q, e) in factor_one(value)? {
                *acc.entry(q).or_insert(0) += e;
            }
            product = product.saturating_mul(u128::from(value));
        }
        if product != u128::from(n) {
            return Err(Error::Validate {
                check: Check::FactorizationIncomplete,
                detail: format!("supplied factors multiply to {product}, not n = {n}"),
            });
        }
    } else {
        let mut rest = n;
        for prime in num::trial_primes() {
            let d = u64::from(*prime);
            if d * d > rest {
                break;
            }
            let mut e = 0_u32;
            while rest.is_multiple_of(d) {
                rest /= d;
                e += 1;
            }
            if e > 0 {
                let _ = acc.insert(d, e);
            }
        }
        if rest > 1 {
            if num::looks_prime(&num::small_wide(rest)) {
                let _ = acc.insert(rest, 1);
            } else {
                // Trial division exhausted below 10^6 without a prime
                // cofactor: the refusal, as Unsupported.
                return Err(Error::Unsupported {
                    reason: format!("cofactor {rest} of n = {n} is composite; supply `factors`"),
                });
            }
        }
    }
    Ok(acc.into_iter().collect())
}

/// Trial-plus-Fermat factorization of one >1 value into `(prime, exp)` pairs.
fn factor_one(value: u64) -> Result<Vec<(u64, u32)>> {
    let mut out = Vec::new();
    let mut rest = value;
    for prime in num::trial_primes() {
        let d = u64::from(*prime);
        if d * d > rest {
            break;
        }
        let mut e = 0_u32;
        while rest.is_multiple_of(d) {
            rest /= d;
            e += 1;
        }
        if e > 0 {
            out.push((d, e));
        }
    }
    if rest > 1 {
        if num::looks_prime(&num::small_wide(rest)) {
            out.push((rest, 1));
        } else {
            return Err(Error::Validate {
                check: Check::FactorizationIncomplete,
                detail: format!("factor entry {value} has a composite cofactor {rest}"),
            });
        }
    }
    Ok(out)
}

/// Canonical decimal of a wide value.
fn dec(value: &Wide) -> String {
    num::to_dec(value)
}

/// The echo block from the parsed (canonicalized) values.
fn echo_of(parsed: &Parsed) -> envelope::Echo {
    envelope::Echo {
        p: dec(&parsed.p),
        g: crate::problem::XY {
            x: dec(&parsed.gx),
            y: dec(&parsed.gy),
        },
        k: crate::problem::XY {
            x: dec(&parsed.kx),
            y: dec(&parsed.ky),
        },
    }
}

/// The typed prepare: Montgomery domain lift, curve/order checks, automorphism
/// constants.
///
/// Wide-exponent modular power, Montgomery domain in and out; the exponent is
/// the crate-wide `num::Wide` little-endian limb vector (every value below the
/// modulus fits, `L <= num::WIDE` by the width dispatch).
fn pow_fe<const L: usize>(base: &fe::Fe<L>, exponent: &Wide, p: &MontParams<L>) -> fe::Fe<L> {
    let mut acc = fe::Fe::<L>::from_limbs(p.one_plain());
    for position in (0..64 * L).rev() {
        acc = p.sqr(acc);
        // Limb slots above the value's width are zero padding: the modulus
        // fits `L` limbs, so a missing limb reads as a zero bit.
        let limb = exponent.get(position / 64).copied().unwrap_or(0);
        if (limb >> (position % 64)) & 1 == 1 {
            acc = p.mul(&acc, base);
        }
    }
    acc
}

/// The modular square root (Tonelli-Shanks); `None` when `a` is zero or a
/// quadratic non-residue. Setup-path only — the exponentiations cost
/// `O(log^2 p)` field ops, negligible next to one scalar multiplication.
pub(crate) fn sqrt_fe<const L: usize>(a: &fe::Fe<L>, p: &MontParams<L>) -> Option<fe::Fe<L>> {
    let one = fe::Fe::<L>::from_limbs(p.one_plain());
    let mut pm1 = [0_u64; num::WIDE];
    for (slot, limb) in pm1.iter_mut().zip(p.modulus().iter()) {
        *slot = *limb;
    }
    num::dec1(&mut pm1);
    // Legendre screen: a^((p-1)/2) == 1.
    let mut e2 = pm1;
    num::shr1(&mut e2);
    if pow_fe(a, &e2, p) != one {
        return None;
    }
    // p - 1 = 2^s * q with q odd.
    let mut odd_part = pm1;
    let mut two_adicity = 0_u32;
    while odd_part[0] & 1 == 0 {
        num::shr1(&mut odd_part);
        two_adicity += 1;
    }
    if two_adicity == 1 {
        // p = 3 (mod 4): the closed-form square root a^((p+1)/4).
        let mut e = pm1;
        num::inc1(&mut e);
        num::inc1(&mut e);
        num::shr1(&mut e);
        num::shr1(&mut e);
        return Some(pow_fe(a, &e, p));
    }
    // The descent. z: the smallest quadratic non-residue, Euler-screened.
    let minus_one = one.neg(p.modulus());
    let mut candidate: u64 = 2;
    let zed = loop {
        // For a prime modulus half the residues qualify; running out means
        // the modulus is not prime, and the search must not spin forever.
        if candidate > NON_RESIDUE_SEARCH_MAX {
            return None;
        }
        let mut limbs = [0_u64; L];
        limbs[0] = candidate;
        let cand = p.to_mont(&fe::Fe::<L>::from_limbs(limbs));
        if pow_fe(&cand, &e2, p) == minus_one {
            break cand;
        }
        candidate += 1;
    };
    let mut zed_power = pow_fe(&zed, &odd_part, p);
    let mut residue = pow_fe(a, &odd_part, p);
    let mut root_exponent = odd_part;
    num::inc1(&mut root_exponent);
    num::shr1(&mut root_exponent);
    let mut root = pow_fe(a, &root_exponent, p);
    let mut order = two_adicity;
    while residue != one {
        // The least i with t^(2^i) = 1; the Tonelli-Shanks invariant keeps
        // i < m, the saturating distance only guards the u32 arithmetic.
        let mut found = 0_u32;
        let mut runner = residue;
        while runner != one {
            // The order of the residue is a power of two below 2^order for
            // a prime modulus; anything else is a composite modulus.
            if found >= order {
                return None;
            }
            runner = p.sqr(runner);
            found += 1;
        }
        let mut factor = zed_power;
        for _ in 0..order.saturating_sub(found + 1) {
            factor = p.sqr(factor);
        }
        order = found;
        zed_power = p.sqr(factor);
        residue = p.mul(&residue, &zed_power);
        root = p.mul(&root, &factor);
    }
    Some(root)
}

/// The smallest `u` with `u^4 = a`: two stacked square roots. `None` when `a`
/// is not a fourth power — the second level re-runs the Legendre screen on
/// the first root.
pub(crate) fn fourth_root<const L: usize>(a: &fe::Fe<L>, p: &MontParams<L>) -> Option<fe::Fe<L>> {
    let mid = sqrt_fe(a, p)?;
    sqrt_fe(&mid, p)
}

fn prepare_typed<const L: usize>(parsed: &Parsed, jobs: NonZeroUsize) -> Result<Inner<L>> {
    let modulus = num::truncate::<L>(&parsed.p);
    let p = MontParams::<L>::new(*modulus.limbs()).map_err(|fe_err| Error::Parse {
        detail: format!("field `p`: {}", fe_err.message()),
    })?;
    let a_m = p.to_mont(&num::truncate::<L>(&parsed.a));
    let b_m = p.to_mont(&num::truncate::<L>(&parsed.b));
    let g = ec::Affine {
        x: p.to_mont(&num::truncate::<L>(&parsed.gx)),
        y: p.to_mont(&num::truncate::<L>(&parsed.gy)),
    };
    let k = ec::Affine {
        x: p.to_mont(&num::truncate::<L>(&parsed.kx)),
        y: p.to_mont(&num::truncate::<L>(&parsed.ky)),
    };
    if !g.on_curve(&a_m, &b_m, &p) {
        return Err(Error::Validate {
            check: Check::PointNotOnCurve,
            detail: String::from("generator G is not on y^2 = x^3 + a*x + b"),
        });
    }
    if !k.on_curve(&a_m, &b_m, &p) {
        return Err(Error::Validate {
            check: Check::PublicNotOnCurve,
            detail: String::from("public key K is not on y^2 = x^3 + a*x + b"),
        });
    }
    // The engine ladder carries the curve coefficient directly (the a = 1
    // fast path branches inside `double_a`); a fourth-power `a` still folds
    // onto the plain class via the x = u^2 X, y = u^3 Y isomorphism — u^4 = a
    // turns the curve into y^2 = X^3 + X + b/u^6, exact and scalar-
    // preserving. Anything else (QNR `a`, `a = 0`, primes without a fourth
    // root) runs the general-a ladder unchanged.
    let one = fe::Fe::<L>::from_limbs(p.one_plain());
    let (g, k, curve_a) = if a_m == one || a_m.is_zero() {
        (g, k, a_m)
    } else if let Some(u) = fourth_root(&a_m, &p) {
        let u2 = p.sqr(u);
        let inv_u2 = p.inv(&u2);
        let u3 = p.mul(&u2, &u);
        let inv_u3 = p.inv(&u3);
        let g = ec::Affine {
            x: p.mul(&g.x, &inv_u2),
            y: p.mul(&g.y, &inv_u3),
        };
        let k = ec::Affine {
            x: p.mul(&k.x, &inv_u2),
            y: p.mul(&k.y, &inv_u3),
        };
        (g, k, one)
    } else {
        (g, k, a_m)
    };
    // Establish the subgroup order: derived when the document omits it,
    // cross-checked against the derived group order when it carries one
    // (an order is never trusted from storage). Both apply only to the
    // y^2 = x^3 + x CM class — the derivation computes that class's
    // group order — so any other curve shape keeps the full `n * G == O`
    // proof below as its order check.
    // Judged on the curve in force: a fourth-power `a` with `b = 0` has
    // been carried onto y^2 = x^3 + x by an isomorphism, which preserves
    // the group order.
    let cm_shape = curve_a == one && num::is_zero(&parsed.b);
    let (n, derived_factors) = if let Some(supplied) = parsed.n {
        // Where the CM structure exists, the supplied order must
        // divide a derived group-order candidate.
        if cm_shape && let Ok(candidates) = derive::group_orders(&parsed.p) {
            let wide = num::small_wide(supplied);
            if !candidates
                .iter()
                .any(|order| derive::divisible(order, &wide))
            {
                return Err(Error::Validate {
                    check: Check::OrderInconsistent,
                    detail: format!(
                        "supplied order {supplied} does not divide the derived group order"
                    ),
                });
            }
        }
        (supplied, None)
    } else {
        if !cm_shape {
            return Err(Error::Unsupported {
                reason: String::from(
                    "order derivation requires the y^2 = x^3 + x class (a = 1, b = 0)",
                ),
            });
        }
        let derived = {
            let mut kills = |scalar: &Wide| -> bool {
                let limbs = derive::probe_limbs(scalar);
                !limbs.is_empty() && ec::scalar_mul_a::<L>(&g, limbs, &curve_a, &p).is_zero()
            };
            derive::derive_order(&parsed.p, jobs, &mut kills).map_err(|reason| {
                Error::Unsupported {
                    reason: format!("subgroup order derivation failed: {reason}"),
                }
            })?
        };
        if num::is_zero(&derived.order) || num::eq_wide(&derived.order, &num::small_wide(1)) {
            return Err(Error::Unsupported {
                reason: String::from("derived subgroup order is degenerate (0 or 1)"),
            });
        }
        if num::width_of(&derived.order).is_some_and(|width| width > 1) {
            return Err(Error::Unsupported {
                reason: format!(
                    "derived subgroup order {} exceeds 64 bits (engine scalar width)",
                    dec(&derived.order)
                ),
            });
        }
        // The order fits one limb, so every prime factor does too.
        let factors: Vec<(u64, u32)> = derived
            .factors
            .iter()
            .map(|(prime, exponent)| (prime.first().copied().unwrap_or(0), *exponent))
            .collect();
        (derived.order.first().copied().unwrap_or(0), Some(factors))
    };
    let ng = ec::scalar_mul_a::<L>(&g, &[n], &curve_a, &p);
    if !ng.is_zero() {
        return Err(Error::Validate {
            check: Check::GeneratorOrderMismatch,
            detail: format!("nG != O for n = {n}"),
        });
    }
    // A derived order arrives with its factorization; a supplied list is
    // still checked against the established order.
    let factors = match (parsed.factors_given.as_deref(), derived_factors) {
        (None, Some(found)) => found,
        (given, _) => factors_of(n, given)?,
    };
    // `n` must be the exact order, not a multiple of it: for every prime
    // factor q, (n / q) * G is not the identity. A multiple would pass the
    // check above and send Pohlig-Hellman after digits that do not exist.
    for (q, _) in &factors {
        if ec::scalar_mul_a::<L>(&g, &[n / q], &curve_a, &p).is_zero() {
            return Err(Error::Validate {
                check: Check::GeneratorOrderMismatch,
                detail: format!(
                    "n = {n} is a proper multiple of the order of G: (n / {q}) * G == O"
                ),
            });
        }
    }
    // K must lie in the subgroup: n * K == O. Without this a foreign K is
    // walked forever, since no collision can ever resolve it.
    if !ec::scalar_mul_a::<L>(&k, &[n], &curve_a, &p).is_zero() {
        return Err(Error::Validate {
            check: Check::PublicNotInSubgroup,
            detail: format!("nK != O for n = {n}: K is not a multiple of G"),
        });
    }
    let n_is_prime = num::looks_prime(&num::small_wide(n));
    let auto = lambda::derive::<L>(&p, &g, &curve_a, n, &factors);
    Ok(Inner {
        p,
        g,
        k,
        n,
        factors,
        curve_a,
        auto,
        n_is_prime,
    })
}
