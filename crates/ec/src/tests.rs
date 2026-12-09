//! In-tree test suite for the `ec` crate (no dev-dependencies).
//!
//! Layers: known-answer tests against real corpus entries (embedded as
//! consts), seeded property tests (splitmix64, fixed seeds), a double-and-add
//! reference oracle, and the debug-build formula-count audit.

use crate::mul::{mul_affine, scalar_mul};
use crate::point::{Affine, Jac};
use fe::{Fe, MontParams};

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

/// Parses a decimal constant; the test boundary for `keys.json` strings.
fn dec<const LIMBS: usize>(s: &str) -> Fe<LIMBS> {
    MontParams::<LIMBS>::from_dec(s).expect("embedded decimal constants are valid")
}

/// Builds curve params from the decimal modulus of a KAT entry.
fn params_of<const LIMBS: usize>(m: &Fe<LIMBS>) -> MontParams<LIMBS> {
    MontParams::new(*m.limbs()).expect("embedded primes are odd and nonzero")
}

/// Montgomery image of a decimal constant.
fn mont<const LIMBS: usize>(s: &str, p: &MontParams<LIMBS>) -> Fe<LIMBS> {
    p.to_mont(&dec::<LIMBS>(s))
}

/// Seeded splitmix64 (the in-repo PRNG convention).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// One embedded corpus entry (decimal strings, verbatim).
struct Kat<const LIMBS: usize> {
    id: &'static str,
    p: &'static str,
    gx: &'static str,
    gy: &'static str,
    n: &'static str,
    privk: &'static str,
    px: &'static str,
    py: &'static str,
}

/// The 384-bit / 56-bit-n flagship pair.
const KAT_2E: Kat<6> = Kat {
    id: "2E",
    p: "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241",
    gx: "10910744922206512781156913169071750153028386884676208947062808346072531411270489432930252839559606812441712224597826",
    gy: "19170993669917204517491618000619818679152109690172641868349612889930480365274675096509477191800826190959228181870174",
    n: "61760995553426173",
    privk: "37454031876727861",
    px: "14399230353963643339712940015954061581064239835926823517419716769613937039346822269422480779920783799484349086780408",
    py: "5484731395987446993229594927733430043632089703338918322171291299699820472711849119800714736923107362018017833200634",
};

/// Second 384-bit entry, distinct prime.
const KAT_2F: Kat<6> = Kat {
    id: "2F",
    p: "27407396338439569164955230033365569790027808547807104696365020660004821507019814717465116357974159702372050777059873",
    gx: "25904051482675514500669093529301214170223884490017250779967799045498125858161801278923249219988634101342134538786052",
    gy: "17368622637199623459370355450886727695380052458605518871156173742379499927409697901891660320010128728180182665357867",
    n: "62443961168019161",
    privk: "29662783944176267",
    px: "10041352286586128940778441134697140947437132522963541282603223909964089228202203447893168630967079559592385624545192",
    py: "9292360790888709163192008500642345429180999836863864477254342335185874973743595440806854122467192796977299364198680",
};

/// 384-bit prime with a 70-bit order (widest n in the corpus
/// class exercised here).
const KAT_FE: Kat<6> = Kat {
    id: "FE",
    p: "21782971228112002125810473336838725345308036616026120243639513697227789232461459408261967852943809534324870610618161",
    gx: "10692194187797070010417373067833672857716423048889432566885309624149667762706899929433420143814127803064297378514651",
    gy: "14587399915883137990539191966406864676102477026583239850923355829082059124877792299572208431243410905713755917185109",
    n: "629063109922370885449",
    privk: "153862071918555979944",
    px: "3917395608307488535457389605368226854270150445881753750395461980792533894109091921400661704941484971683063487980768",
    py: "8858262671783403684463979458475735219807686373661776500155868309933327116988404547349319879900761946444470688332645",
};

/// 512-bit prime, 63-bit order.
const KAT_5A: Kat<8> = Kat {
    id: "5A",
    p: "10562920556476600174223203553624763158759224241690200395609486946570543757980521851146458516500451409335864053457189473296570712977858859585999979839497081",
    gx: "7001153264502603531568809091006890066238093206490706740054133060198019760090859987689015805782317128823647585142349315457499198272662472818714043462452903",
    gy: "5379780378477219053711555876878459214243674711784518156355184015695786277532464885846858297098947964642836892714492422913471742703229817151186461774623684",
    n: "5532044755580494717",
    privk: "2739897280441110808",
    px: "7581054250900465100241221249174490036171686256743764922844514529943814922537182958165791392786846977936233032863941877071806567396668766127251287523822606",
    py: "5631831699091940711241625425017356833183657380411816572111689187965538416134562629982530928101557014697032032310481274355673900378431834102530761513288622",
};

/// Second 512-bit entry, distinct prime.
const KAT_40: Kat<8> = Kat {
    id: "40",
    p: "8593089364081001067462414866654031030011369860377686076521185730682021902004001446804904031667686514463236003668466017626568697473954285995216040950902881",
    gx: "4059949146365219555765942623881117805902135583342215173483403715338700834444334843734013438929948804356102673557995327491778895286621343661027886194229423",
    gy: "2666176389066415236284652473344297039725375670348031203453175504900403049498614310424697925683808910311136608699171612232668547550268382836372320506920106",
    n: "5433982808887507657",
    privk: "449278429561237525",
    px: "7559615723586709586458106004507017059372166711271777511283228857051909257718309123926479472096584643986638698351587465542509690715985335205369481790178546",
    py: "7080073383749624161526624872543179425900008718862030231798273629479785989924538511939628398505421596500162321954578945975993952938126069166218024480096454",
};

/// Third distinct 384-bit prime.
const KAT_00: Kat<6> = Kat {
    id: "00",
    p: "22771656396649042914677651938348976006738044330885828909690000917475479649330897416453073715484777125675617411561753",
    gx: "2331577204679600027736694662072998192243212592890122053374825500297155761496269562314159428299171097610055218913705",
    gy: "3954018412338623664837114504916044126050878678856973124996251286784490174941479836757650135598751723409532967160444",
    n: "42464065991425877",
    privk: "38647306188807670",
    px: "19001842596799889735847089805697287001733951474617682470323383968715961244343387245639296624260576737647372909452518",
    py: "5073995932966536731583795294253584537145351666788650220967374102582334986751283480528872642160868858730405130413714",
};

/// Full known-answer pass for one embedded entry: membership of `g`/`pub`,
/// membership falsehoods for two hand-broken points, `priv·G == pub`, the
/// `mul_affine` alias, `n·G == O` (the generator-order check) and the
/// `k = 0 / k = 1` ladder edges.
fn run_kat<const LIMBS: usize>(k: &Kat<LIMBS>) {
    let p = params_of(&dec::<LIMBS>(k.p));
    let one = mont::<LIMBS>("1", &p);
    let bzero = mont::<LIMBS>("0", &p);
    let g = Affine {
        x: mont::<LIMBS>(k.gx, &p),
        y: mont::<LIMBS>(k.gy, &p),
    };
    let pubkey = Affine {
        x: mont::<LIMBS>(k.px, &p),
        y: mont::<LIMBS>(k.py, &p),
    };
    assert!(g.on_curve(&one, &bzero, &p), "{}: generator on curve", k.id);
    assert!(
        pubkey.on_curve(&one, &bzero, &p),
        "{}: public on curve",
        k.id
    );

    // Hand-broken points must fail the membership check (verified against the
    // source primes: y+1 and x+1 leave the curve for all six entries).
    let broken_y = Affine {
        x: pubkey.x,
        y: pubkey.y.add(&one, p.modulus()),
    };
    assert!(
        !broken_y.on_curve(&one, &bzero, &p),
        "{}: shifted y off curve",
        k.id
    );
    let broken_x = Affine {
        x: g.x.add(&one, p.modulus()),
        y: g.y,
    };
    assert!(
        !broken_x.on_curve(&one, &bzero, &p),
        "{}: shifted x off curve",
        k.id
    );

    // The KAT proper: scalar_mul(G, priv) == pub, both exit variants.
    let priv_limbs = dec::<LIMBS>(k.privk);
    let got = scalar_mul(&g, priv_limbs.limbs(), &p);
    assert!(!got.is_zero(), "{}: priv*G nonzero", k.id);
    assert_eq!(got.to_affine(&p), pubkey, "{}: priv*G == pub", k.id);
    assert_eq!(mul_affine(&g, priv_limbs.limbs(), &p), pubkey);

    // Generator order: nG == O through the same ladder.
    let n_limbs = dec::<LIMBS>(k.n);
    let order = scalar_mul(&g, n_limbs.limbs(), &p);
    assert!(order.is_zero(), "{}: nG == O", k.id);

    // Ladder edges.
    assert!(scalar_mul(&g, &[0], &p).is_zero(), "{}: 0*G == O", k.id);
    assert_eq!(
        scalar_mul(&g, &[1], &p).to_affine(&p),
        g,
        "{}: 1*G == G",
        k.id
    );
}

#[test]
fn kat_2e_384() {
    run_kat(&KAT_2E);
}

#[test]
fn kat_2f_384() {
    run_kat(&KAT_2F);
}

#[test]
fn kat_fe_384_wide_n() {
    run_kat(&KAT_FE);
}

#[test]
fn kat_5a_512() {
    run_kat(&KAT_5A);
}

#[test]
fn kat_40_512() {
    run_kat(&KAT_40);
}

#[test]
fn kat_00_384() {
    run_kat(&KAT_00);
}

// ---------------------------------------------------------------------------
// curve handles for the property tests
// ---------------------------------------------------------------------------

/// The 2E curve as `(params, G)` — the workhorse for the 6-limb properties.
fn curve_2e() -> (MontParams<6>, Affine<6>) {
    let p = params_of(&dec::<6>(KAT_2E.p));
    let g = Affine {
        x: mont::<6>(KAT_2E.gx, &p),
        y: mont::<6>(KAT_2E.gy, &p),
    };
    (p, g)
}

/// MSB-first double-and-add reference built only from `double` + `mixed_add`
/// — an independent ladder the wNAF scan must agree with.
fn naive_mul<const LIMBS: usize>(
    g: &Affine<LIMBS>,
    k: &[u64],
    p: &MontParams<LIMBS>,
) -> Jac<LIMBS> {
    let mut acc = Jac::zero();
    for limb in k.iter().rev() {
        for bit in (0..64).rev() {
            acc = acc.double(p);
            if (limb >> bit) & 1 == 1 {
                acc.mixed_add(g, p);
            }
        }
    }
    acc
}

fn same_point<const LIMBS: usize>(a: &Jac<LIMBS>, b: &Jac<LIMBS>, p: &MontParams<LIMBS>) -> bool {
    a.to_affine(p) == b.to_affine(p)
}

// ---------------------------------------------------------------------------
// group-law properties (LIMBS = 6, real 2E curve)
// ---------------------------------------------------------------------------

#[test]
fn group_law_addition_matches_scalar_sum() {
    let (p, g) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0001);
    for _ in 0..64 {
        let k1 = rng.next();
        let k2 = rng.next();
        let (lo, carry) = k1.carrying_add(k2, false);
        let hi = u64::from(carry);
        let a = scalar_mul(&g, &[k1], &p);
        let b = scalar_mul(&g, &[k2], &p);
        let sum = scalar_mul(&g, &[lo, hi], &p);
        assert!(same_point(&a.full_add(&b, &p), &sum, &p));
    }
}

#[test]
fn wnaf_matches_double_and_add_oracle() {
    let (p, g) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0002);
    for _ in 0..32 {
        let k = [rng.next(), rng.next()];
        assert!(same_point(
            &scalar_mul(&g, &k, &p),
            &naive_mul(&g, &k, &p),
            &p
        ));
    }
    // Boundary scalars on the real curve as well.
    for k in [0_u64, 1, 2, 3, 15, 16, 17] {
        assert!(same_point(
            &scalar_mul(&g, &[k], &p),
            &naive_mul(&g, &[k], &p),
            &p
        ));
    }
}

#[test]
fn mixed_add_agrees_with_full_add() {
    let (p, g) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0003);
    for _ in 0..48 {
        let a = scalar_mul(&g, &[rng.next(), rng.next()], &p);
        let b = scalar_mul(&g, &[rng.next(), rng.next()], &p);
        let mut mixed = a;
        mixed.mixed_add(&b.to_affine(&p), &p);
        assert!(same_point(&mixed, &a.full_add(&b, &p), &p));
        // ...and with the accumulator at infinity.
        let mut from_zero = Jac::zero();
        let b_aff = b.to_affine(&p);
        from_zero.mixed_add(&b_aff, &p);
        assert!(!from_zero.is_zero());
        assert_eq!(from_zero.to_affine(&p), b_aff);
    }
}

#[test]
fn jacobian_affine_round_trip() {
    let (p, g) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0004);
    for _ in 0..48 {
        let j = scalar_mul(&g, &[rng.next(), rng.next()], &p);
        if j.is_zero() {
            continue;
        }
        let aff = j.to_affine(&p);
        let lifted = Jac::from_affine(&aff, &p);
        assert!(!lifted.is_zero());
        assert!(aff.on_curve(&p.to_mont(&dec::<6>("1")), &p.to_mont(&dec::<6>("0")), &p));
        assert_eq!(lifted.to_affine(&p), aff);
    }
}

#[test]
fn infinity_identities() {
    let (p, g) = curve_2e();
    let j = scalar_mul(&g, &[0x1234_5678], &p);
    assert!(Jac::<6>::zero().is_zero());
    assert!(same_point(&j.full_add(&Jac::zero(), &p), &j, &p));
    assert!(same_point(&Jac::zero().full_add(&j, &p), &j, &p));
    let mut acc = Jac::zero();
    acc.mixed_add(&g, &p);
    assert_eq!(acc.to_affine(&p), g);
    // A point doubled onto itself through the full add equals `double`.
    assert!(same_point(&j.full_add(&j, &p), &j.double(&p), &p));
}

#[test]
fn doubling_matches_scalar_two() {
    let (p, g) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0005);
    for _ in 0..32 {
        let k = rng.next();
        let (lo, carry) = k.carrying_add(k, false);
        let hi = u64::from(carry);
        let direct = scalar_mul(&g, &[lo, hi], &p);
        let doubled = scalar_mul(&g, &[k], &p).double(&p);
        assert!(same_point(&direct, &doubled, &p));
    }
}

#[test]
fn associativity_fingerprint() {
    let (par, base) = curve_2e();
    let mut rng = Rng::new(0xDEBE_0006);
    for _ in 0..32 {
        let ja = scalar_mul(&base, &[rng.next()], &par);
        let jb = scalar_mul(&base, &[rng.next()], &par);
        let jc = scalar_mul(&base, &[rng.next()], &par);
        let left = ja.full_add(&jb, &par).full_add(&jc, &par);
        let right = ja.full_add(&jb.full_add(&jc, &par), &par);
        assert!(same_point(&left, &right, &par));
    }
}

// ---------------------------------------------------------------------------
// LIMBS = 2 genericity: a tiny y^2 = x^3 + x curve with a brute-forced order
// ---------------------------------------------------------------------------

/// `base^exp mod m`, plain u64 (values < 2^14 here: products < 2^28).
fn pow_small(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut acc = 1_u64;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = acc * base % m;
        }
        base = base * base % m;
        exp >>= 1;
    }
    acc
}

/// Brute-force order of `y^2 = x^3 + x` over F(10007): point counting by
/// quadratic-residue enumeration plus the point at infinity.
fn small_curve_order() -> u64 {
    let q = 10_007_u64;
    let mut count = 1_u64; // the point at infinity
    for x in 0..q {
        let rhs = (x * x % q * x + x) % q;
        if rhs == 0 {
            count += 1;
        } else if pow_small(rhs, (q - 1) / 2, q) == 1 {
            count += 2;
        }
    }
    count
}

#[test]
fn two_limbs_small_curve() {
    let par = params_of(&dec::<2>("10007"));
    let base = Affine {
        x: mont::<2>("1", &par),
        y: mont::<2>("2641", &par),
    };
    let one = mont::<2>("1", &par);
    let zero = mont::<2>("0", &par);
    assert!(base.on_curve(&one, &zero, &par));

    // Known order by brute force, and the order kills the generator.
    let order = small_curve_order();
    assert_eq!(order, 10_008);
    let killed = scalar_mul(&base, &[order], &par);
    assert!(killed.is_zero(), "nG == O on the 2-limb curve");
    assert!(!scalar_mul(&base, &[order - 1], &par).is_zero());

    // The whole property battery in the generic 2-limb path.
    let mut rng = Rng::new(0xDEBE_0007);
    for _ in 0..48 {
        let k1 = rng.next();
        let k2 = rng.next();
        let (lo, carry) = k1.carrying_add(k2, false);
        let hi = u64::from(carry);
        let ja = scalar_mul(&base, &[k1], &par);
        let jb = scalar_mul(&base, &[k2], &par);
        let sum = scalar_mul(&base, &[lo, hi], &par);
        assert!(same_point(&ja.full_add(&jb, &par), &sum, &par));

        let klimbs = [rng.next(), rng.next()];
        assert!(same_point(
            &scalar_mul(&base, &klimbs, &par),
            &naive_mul(&base, &klimbs, &par),
            &par
        ));

        let mut mixed = ja;
        // `to_affine` of infinity is the zero pair, which on b = 0 curves is
        // the real 2-torsion point — not the identity. The mixed-vs-full
        // comparison is therefore meaningful for non-infinity `jb` only;
        // infinity handling has its own dedicated test.
        if !jb.is_zero() {
            mixed.mixed_add(&jb.to_affine(&par), &par);
            assert!(same_point(&mixed, &ja.full_add(&jb, &par), &par));
        }
    }

    // Batch conversion agrees with the single-point path, zeros included.
    let pts = [
        scalar_mul(&base, &[1], &par),
        scalar_mul(&base, &[2], &par),
        Jac::zero(),
        scalar_mul(&base, &[3], &par),
    ];

    let batch = Jac::<2>::to_affine_batch(&pts, &par);
    assert_eq!(batch.len(), pts.len());
    assert_eq!(batch[2], Affine::origin());
    for (j, aff) in pts.iter().zip(batch.iter()) {
        assert_eq!(&j.to_affine(&par), aff);
    }
}

// ---------------------------------------------------------------------------
// debug-build formula-count audit (M2 exit evidence)
// ---------------------------------------------------------------------------

#[cfg(any(test, debug_assertions))]
mod audit {
    use super::curve_2e;
    use super::same_point;
    use crate::mul::scalar_mul;
    use crate::ops::{op_counts, reset_op_counts};
    use crate::point::{Affine, Jac};

    #[test]
    fn double_costs_9_mul_0_sqr() {
        let (p, g) = curve_2e();
        let j = Jac::from_affine(&g, &p);
        reset_op_counts();
        let _ = j.double(&p);
        let c = op_counts();
        assert_eq!(
            c.mul, 9,
            "documented doubling: 9 mul (squares ride the mul kernel)"
        );
        assert_eq!(c.sqr, 0, "documented doubling: no dedicated squarings");
        assert!(c.add > 0 && c.sub > 0);
    }

    #[test]
    fn double_z1_costs_6_mul() {
        let (p, g) = curve_2e();
        let j = Jac::from_affine(&g, &p);
        let one = fe::Fe::from_limbs(p.one_plain());
        reset_op_counts();
        let _ = j.double_z1_a(&one, &p);
        let c = op_counts();
        assert_eq!(c.mul, 6, "documented Z1=1 doubling: 6 mul");
        assert_eq!(c.sqr, 0, "documented Z1=1 doubling: no dedicated squarings");
    }

    #[test]
    fn mixed_add_costs_11_mul_0_sqr() {
        let (p, g) = curve_2e();
        // 2G + G: distinct, non-inverse, generic branch.
        let mut acc = scalar_mul(&g, &[2], &p);
        reset_op_counts();
        acc.mixed_add(&g, &p);
        let c = op_counts();
        assert_eq!(
            c.mul, 11,
            "documented mixed add: 11 mul (squares ride the mul kernel)"
        );
        assert_eq!(c.sqr, 0, "documented mixed add: no dedicated squarings");
    }

    #[test]
    fn full_add_costs_16_mul_0_sqr() {
        let (p, g) = curve_2e();
        let ja = scalar_mul(&g, &[3], &p);
        let jb = scalar_mul(&g, &[5], &p);
        reset_op_counts();
        let _ = ja.full_add(&jb, &p);
        let cnt = op_counts();
        assert_eq!(
            cnt.mul, 16,
            "documented full add: 16 mul (squares ride the mul kernel)"
        );
        assert_eq!(cnt.sqr, 0, "documented full add: no dedicated squarings");
    }

    #[test]
    fn coincidence_branches_behave() {
        let (p, g) = curve_2e();
        let j = Jac::from_affine(&g, &p);
        // P + P through the full add takes the H == 0, R == 0 branch.
        let doubled = j.full_add(&j, &p);
        assert!(same_point(&doubled, &j.double(&p), &p));
        // -P + P annihilates through the H == 0, R != 0 branch.
        let neg = Affine {
            x: g.x,
            y: g.y.neg(p.modulus()),
        };
        let mut acc = Jac::from_affine(&neg, &p);
        acc.mixed_add(&g, &p);
        assert!(acc.is_zero());
    }

    #[test]
    fn batch_conversion_matches_single_path() {
        let (p, g) = curve_2e();
        let pts = [
            scalar_mul(&g, &[11], &p),
            scalar_mul(&g, &[12], &p),
            Jac::zero(),
            scalar_mul(&g, &[13], &p),
            scalar_mul(&g, &[14], &p),
        ];
        let out = Jac::<6>::to_affine_batch(&pts, &p);
        assert_eq!(out.len(), 5);
        assert_eq!(out[2], Affine::origin());
        for (j, a) in pts.iter().zip(out.iter()) {
            assert_eq!(&j.to_affine(&p), a);
        }
    }
}

// ---------------------------------------------------------------------------
// Exhaustive small-curve oracle: every point, every scalar, general `a`
// ---------------------------------------------------------------------------

/// A point of a tiny curve in plain `u64` coordinates; `None` is infinity.
type Tiny = Option<(u64, u64)>;

/// The affine group law over `F_q` on `y^2 = x^3 + a x + b`, written out
/// independently of the crate (chord and tangent, Fermat inverses).
fn tiny_add(lhs: Tiny, rhs: Tiny, a: u64, q: u64) -> Tiny {
    let (Some((x1, y1)), Some((x2, y2))) = (lhs, rhs) else {
        return lhs.or(rhs);
    };
    if x1 == x2 && (y1 + y2) % q == 0 {
        return None;
    }
    let slope = if x1 == x2 {
        (3 * x1 * x1 + a) % q * pow_small(2 * y1 % q, q - 2, q) % q
    } else {
        (y2 + q - y1) % q * pow_small((x2 + q - x1) % q, q - 2, q) % q
    };
    let x3 = (slope * slope + 2 * q - x1 - x2) % q;
    Some((x3, (slope * ((x1 + q - x3) % q) + q - y1) % q))
}

/// Every affine point of the tiny curve.
fn tiny_points(a: u64, b: u64, q: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for x in 0..q {
        let rhs = (x * x % q * x + a * x + b) % q;
        for y in 0..q {
            if y * y % q == rhs {
                out.push((x, y));
            }
        }
    }
    out
}

fn tiny_lift(pt: (u64, u64), p: &MontParams<1>) -> Affine<1> {
    Affine {
        x: p.to_mont(&Fe::from_limbs([pt.0])),
        y: p.to_mont(&Fe::from_limbs([pt.1])),
    }
}

fn tiny_plain(j: &Jac<1>, p: &MontParams<1>) -> Tiny {
    if j.is_zero() {
        return None;
    }
    let aff = j.to_affine(p);
    Some((p.from_mont(&aff.x).low(), p.from_mont(&aff.y).low()))
}

/// The curves of the oracle sweep: `(q, a, b)`. They cover `a = 1`, `a = 0`,
/// fourth-power and non-fourth-power `a`, `b = 0` and `b != 0`; between
/// them their points take every small order, 3, 5 and 7 included.
const TINY_CURVES: [(u64, u64, u64); 6] = [
    (101, 1, 0),
    (103, 2, 3),
    (109, 0, 7),
    (113, 5, 0),
    (127, 1, 1),
    (131, 3, 0),
];

#[test]
fn scalar_mul_matches_the_oracle_for_every_point_and_scalar() {
    let mut orders = std::collections::BTreeSet::new();
    for (q, a, b) in TINY_CURVES {
        assert_ne!(
            (4 * a * a % q * a + 27 * b * b) % q,
            0,
            "curve over F({q}) must be nonsingular"
        );
        let p = MontParams::<1>::new([q]).expect("odd modulus");
        let a_m = p.to_mont(&Fe::from_limbs([a]));
        let mut seen = std::collections::BTreeSet::new();
        for (idx, pt) in tiny_points(a, b, q).into_iter().enumerate() {
            // The oracle's own order of the point.
            let mut order = 1_u64;
            let mut walk = Some(pt);
            while let Some(next) = tiny_add(walk, Some(pt), a, q) {
                walk = Some(next);
                order += 1;
            }
            order += 1;
            // One point per order and curve (plus the first few points):
            // the ladder's behaviour depends on the order, not the point.
            if !seen.insert(order) && idx >= 4 {
                continue;
            }
            let _ = orders.insert(order);
            let base = tiny_lift(pt, &p);
            let mut expect: Tiny = None;
            for k in 0..=(2 * order + 20) {
                let got = crate::mul::scalar_mul_a(&base, &[k], &a_m, &p);
                assert_eq!(
                    tiny_plain(&got, &p),
                    expect,
                    "{k} * {pt:?} on y^2 = x^3 + {a}x + {b} over F({q})"
                );
                assert_eq!(
                    crate::mul::mul_equals_a(&base, &[k], &a_m, &base, &p),
                    expect == Some(pt),
                    "mul_equals_a at k = {k}"
                );
                expect = tiny_add(expect, Some(pt), a, q);
            }
        }
    }
    for small in [2, 3, 4, 5, 6, 7, 9] {
        assert!(
            orders.contains(&small),
            "the sweep must include points of order {small}"
        );
    }
}

#[test]
fn additions_match_the_oracle_including_the_coincident_case() {
    for (q, a, b) in TINY_CURVES {
        let p = MontParams::<1>::new([q]).expect("odd modulus");
        let a_m = p.to_mont(&Fe::from_limbs([a]));
        let points = tiny_points(a, b, q);
        for lhs in points.iter().copied().take(40) {
            for rhs in points.iter().copied() {
                let expect = tiny_add(Some(lhs), Some(rhs), a, q);
                let left = Jac::from_affine(&tiny_lift(lhs, &p), &p);
                // A doubled-then-halved lift gives the left operand Z != 1.
                let scaled = Jac {
                    x: p.mul(&left.x, &p.to_mont(&Fe::from_limbs([4]))),
                    y: p.mul(&left.y, &p.to_mont(&Fe::from_limbs([8]))),
                    z: p.to_mont(&Fe::from_limbs([2])),
                };
                let right = tiny_lift(rhs, &p);
                let mut mixed = scaled;
                mixed.mixed_add_a(&right, &a_m, &p);
                assert_eq!(
                    tiny_plain(&mixed, &p),
                    expect,
                    "mixed {lhs:?} + {rhs:?} over F({q}), a = {a}"
                );
                let full = scaled.full_add_a(&Jac::from_affine(&right, &p), &a_m, &p);
                assert_eq!(
                    tiny_plain(&full, &p),
                    expect,
                    "full {lhs:?} + {rhs:?} over F({q}), a = {a}"
                );
            }
        }
    }
}

#[test]
fn the_identity_equals_no_affine_point() {
    let p = MontParams::<1>::new([101]).expect("odd modulus");
    let zero_pair = Affine {
        x: Fe::from_limbs([0]),
        y: Fe::from_limbs([0]),
    };
    // (0, 0) is the 2-torsion point of y^2 = x^3 + x: twice it is the
    // identity, which must not compare equal to the zero pair.
    let a_m = p.to_mont(&Fe::from_limbs([1]));
    assert!(crate::mul::mul_equals_a(
        &zero_pair,
        &[1],
        &a_m,
        &zero_pair,
        &p
    ));
    assert!(!crate::mul::mul_equals_a(
        &zero_pair,
        &[2],
        &a_m,
        &zero_pair,
        &p
    ));
    assert!(!crate::mul::mul_equals_a(
        &zero_pair,
        &[0],
        &a_m,
        &zero_pair,
        &p
    ));
    assert!(!Jac::<1>::zero().equals_affine(&zero_pair, &p));
}
