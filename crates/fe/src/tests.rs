//! In-tree test oracles (no dev-dependencies). The reference
//! implementations are the two-pass Montgomery product (full schoolbook
//! product, then stand-alone REDC) and a plain wide-integer model; the
//! streams come from an in-file splitmix64 so runs are deterministic.

use super::mont::one_limbs;
use super::{Fe, Fe384, Fe512, FeError, MontParams};

/// Oracle scratch caps (tests run L <= 8; the battery asserts the bound).
const T2: usize = 16;
const T3: usize = 26;
/// Wide scratch: `T2 + 1` words for the reduced-plus-top canonical form.
const WIDE: usize = 17;

/// Low 64-bit word of a wide accumulator (test oracle; values are masked
/// or bounded below `2^64` by construction before the single cast).
#[must_use]
const fn low64(v: u128) -> u64 {
    (v & 0xFFFF_FFFF_FFFF_FFFF) as u64
}

/// The splitmix64 finalizer stream: `z += 0x9E37...; z ^= z >> 30 ...`.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A residue in `[1, p)` for a `LIMBS`-limb modulus (rejection on the
    /// comparison, exact via the limb-array compare).
    fn residue_below<const LIMBS: usize>(&mut self, p: &[u64; LIMBS]) -> [u64; LIMBS] {
        // Mask to the modulus bit-width so narrow moduli terminate fast.
        let mut top = 0_usize;
        let mut topbits = 0_u32;
        for (k, w) in p.iter().enumerate() {
            if *w != 0 {
                top = k;
                topbits = 64 - w.leading_zeros();
            }
        }
        let bits = 64 * top + usize::try_from(u64::from(topbits)).unwrap_or(0);

        loop {
            let mut x = [0_u64; LIMBS];
            for (k, w) in x.iter_mut().enumerate() {
                let base = 64 * k;
                if base + 64 <= bits {
                    *w = self.next();
                } else if base < bits {
                    let rem = (bits - base).min(64);
                    *w = self.next() >> (64 - u32::try_from(rem).unwrap_or(63));
                } else {
                    *w = 0;
                }
            }
            if Fe::<LIMBS>::cmp_limbs(&x, p) == core::cmp::Ordering::Less
                && !MontParams::<LIMBS>::is_zero_limbs(&x)
            {
                return x;
            }
        }
    }
}

/// Reference: schoolbook product of two `L`-limb values into `2L` words.
fn ref_mul<const LIMBS: usize>(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> [u128; T2] {
    assert!(LIMBS * 2 <= T2 && LIMBS >= 1);
    let mut out = [0_u128; T2];
    for (i, ai) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, bj) in b.iter().enumerate() {
            let v = out[i + j] + u128::from(*ai) * u128::from(*bj) + carry;
            out[i + j] = v & 0xFFFF_FFFF_FFFF_FFFF;
            carry = v >> 64;
        }
        let mut k = i + LIMBS;
        while carry != 0 {
            let v = out[k] + carry;
            out[k] = v & 0xFFFF_FFFF_FFFF_FFFF;
            carry = v >> 64;
            k += 1;
        }
    }
    out
}

/// Reference: stand-alone REDC, L shift rounds; the top carry word is a
/// single bit (validated: value stays under `2^(64(2L-r)) + 2^(64L)`).
fn ref_redc<const LIMBS: usize>(mut t: [u128; T2], p: &[u64; LIMBS], n0: u64) -> [u128; WIDE] {
    assert!(LIMBS * 2 <= T2 && LIMBS >= 1);
    for _ in 0..LIMBS {
        let lead = t[0];
        let scale = low64(lead).wrapping_mul(n0);
        let modulus0 = p[0];
        let mut carry = (lead + u128::from(scale) * u128::from(modulus0)) >> 64;
        for j in 1..LIMBS {
            let v = t[j] + u128::from(scale) * u128::from(p[j]) + carry;
            t[j - 1] = v & 0xFFFF_FFFF_FFFF_FFFF;
            carry = v >> 64;
        }
        for k in LIMBS..2 * LIMBS {
            let v = t[k] + carry;
            t[k - 1] = v & 0xFFFF_FFFF_FFFF_FFFF;
            carry = v >> 64;
        }
        if let Some(slot) = t.get_mut(2 * LIMBS - 1) {
            *slot = carry;
        }
    }
    // Wide value: L low words + one top word; < 2^(64(L+1)) by the REDC bound.
    let mut wide = [0_u128; WIDE];
    for (w, v) in wide.iter_mut().zip(t.iter().take(LIMBS)) {
        *w = *v;
    }
    wide[LIMBS] = t[LIMBS];
    wide
}

/// Compare `wide` (L+1 words) against `p` (L words): Greater/Less/Equal.
fn wide_cmp<const LIMBS: usize>(wide: &[u128; WIDE], p: &[u64; LIMBS]) -> core::cmp::Ordering {
    let top = wide[LIMBS];
    if top != 0 {
        return core::cmp::Ordering::Greater;
    }
    for i in (0..LIMBS).rev() {
        let w = low64(wide[i]);
        let pv = p[i];
        match w.cmp(&pv) {
            core::cmp::Ordering::Equal => {}
            ord => return ord,
        }
    }
    core::cmp::Ordering::Equal
}

/// Subtract `p` from `wide` (L+1 words) in place; no borrow-out by contract.
fn wide_sub<const LIMBS: usize>(wide: &mut [u128; WIDE], p: &[u64; LIMBS]) {
    let mut borrow = 0_u128;
    for (i, word) in wide.iter_mut().enumerate().take(LIMBS) {
        let pv = u128::from(p[i]);
        let v = *word + (1_u128 << 64) - pv - borrow;
        *word = v & 0xFFFF_FFFF_FFFF_FFFF;
        borrow = u128::from(v >> 64 == 0);
    }
    wide[LIMBS] -= borrow;
}

/// Reference Montgomery product, two-pass: multiply full width, then REDC,
/// then canonicalize by repeated wide subtraction (robust, value < 4p).
fn ref_mont_mul<const LIMBS: usize>(
    a: &[u64; LIMBS],
    b: &[u64; LIMBS],
    p: &[u64; LIMBS],
    n0: u64,
) -> [u64; LIMBS] {
    let prod = ref_mul::<LIMBS>(a, b);
    let mut wide = ref_redc::<LIMBS>(prod, p, n0);
    while wide_cmp::<LIMBS>(&wide, p) != core::cmp::Ordering::Less {
        wide_sub::<LIMBS>(&mut wide, p);
    }
    let mut out = [0_u64; LIMBS];
    for (slot, word) in out.iter_mut().zip(wide.iter()) {
        *slot = low64(*word);
    }
    out
}

/// Reference wide reduce: `(hi, lo) mod p` by while-loop conditional
/// subtraction - structurally independent of the library's single-shot.
fn ref_reduce<const LIMBS: usize>(hi: u128, lo: &[u128; T2], p: &[u64; LIMBS]) -> [u64; LIMBS] {
    assert!(3 * LIMBS + 2 <= T3 && LIMBS >= 1);
    // value = lo + hi * 2^(128L); reduce hi first by shifting p? Simplest
    // exact model: build 3L-word value then long divide by repeated
    // subtract-shift (schoolbook), independent of Montgomery entirely.
    let mut v = [0_u128; T3];
    for (i, w) in lo.iter().enumerate() {
        v[i] = *w;
    }
    // hi * 2^(128L): place hi's two words at 2L..2L+2
    v[2 * LIMBS] = hi & 0xFFFF_FFFF_FFFF_FFFF;
    v[2 * LIMBS + 1] = hi >> 64;
    // long division by p, bit by bit from the top: remainder < 2^(64L+1)
    let mut rem = [0_u128; T3];
    let total_words = 3 * LIMBS + 2;
    for bit in (0..64 * (LIMBS + 2)).rev() {
        // rem = rem*2 + bit(v)
        let mut carry = (v[bit / 64] >> (bit % 64)) & 1;
        for slot in &mut rem {
            let shifted = (*slot << 1) | carry;
            *slot = shifted & 0xFFFF_FFFF_FFFF_FFFF;
            carry = shifted >> 64;
        }
        // if rem >= p: rem -= p (equality subtracts too)
        let mut ge = true;
        for k in (0..total_words).rev() {
            let pk = if k < LIMBS { u128::from(p[k]) } else { 0 };
            match rem[k].cmp(&pk) {
                core::cmp::Ordering::Greater => break,
                core::cmp::Ordering::Less => {
                    ge = false;
                    break;
                }
                core::cmp::Ordering::Equal => {}
            }
        }
        if ge {
            let mut borrow = false;
            for k in 0..total_words {
                let pk = if k < LIMBS { u128::from(p[k]) } else { 0 };
                let (d, b) = rem[k].borrowing_sub(pk, borrow);
                rem[k] = d;
                borrow = b;
            }
            debug_assert!(!borrow, "oracle reduce underflow");
        }
    }
    let mut out = [0_u64; LIMBS];
    for (slot, word) in out.iter_mut().zip(rem.iter()) {
        *slot = low64(*word);
    }
    out
}

/// The full property battery for one modulus width: every check DESIGN
/// section 12.1 demands, against both the two-pass oracle and, where the
/// width admits it, exact `u128` arithmetic.
fn battery<const LIMBS: usize>(modulus: [u64; LIMBS], rounds: usize, rng: &mut SplitMix64) {
    let par = MontParams::<LIMBS>::new(modulus)
        .unwrap_or_else(|exponent| panic!("modulus rejected: {exponent}"));
    let p = par.modulus();
    let n0 = par.n0();
    let one = par.one_plain();
    let zero = Fe::<LIMBS>::from_limbs([0_u64; LIMBS]);

    for _round in 0..rounds {
        let mut aval = Fe::<LIMBS>::from_limbs(rng.residue_below::<LIMBS>(p));
        let bval = Fe::<LIMBS>::from_limbs(rng.residue_below::<LIMBS>(p));
        let cval = Fe::<LIMBS>::from_limbs(rng.residue_below::<LIMBS>(p));
        // Force gcd(aval, p) == 1 for the inverse checks: aval <- aval * 2^exponent, aval
        // power of two times the random residue (p is odd), still spread
        // over the whole residue range.
        let exponent = rng.next() % 128;
        for _ in 0..exponent {
            aval = aval.add(&aval, p);
        }

        // --- Montgomery entry/exit round trip -----------------------------
        let am = par.to_mont(&aval);
        let back = par.from_mont(&am);
        assert_eq!(back, aval, "to_mont/from_mont round trip");

        // --- mul & sqr vs the two-pass oracle -----------------------------
        let prod = par.mul(&am, &par.to_mont(&bval));
        let expect = ref_mont_mul::<LIMBS>(am.limbs(), par.to_mont(&bval).limbs(), p, n0);
        assert_eq!(
            prod,
            Fe::<LIMBS>::from_limbs(expect),
            "mul vs two-pass oracle"
        );

        let sq = par.sqr(am);
        let expect_sq = ref_mont_mul::<LIMBS>(am.limbs(), am.limbs(), p, n0);
        assert_eq!(
            sq,
            Fe::<LIMBS>::from_limbs(expect_sq),
            "sqr vs two-pass oracle"
        );

        // --- algebraic fingerprints (domain-free identities) ---------------
        assert_eq!(par.mul(&am, &par.r1()), am, "x * R == x (mont one)");
        assert_eq!(par.mul(&am, &Fe::from_limbs(one)), am, "x * 1");
        assert_eq!(par.mul(&am, &zero), zero, "x * 0");
        assert_eq!(par.mul(&am, &bval), par.mul(&bval, &am), "commutativity");
        let ab = par.mul(&am, &par.to_mont(&bval));
        let bc = par.mul(&par.to_mont(&bval), &cval);
        assert_eq!(par.mul(&ab, &cval), par.mul(&am, &bc), "associativity");
        let sum_bc = par.add(&par.to_mont(&bval), &cval);
        assert_eq!(
            par.mul(&am, &sum_bc),
            par.add(&ab, &par.mul(&am, &cval)),
            "distributivity"
        );
        assert_eq!(par.sqr(am), par.mul(&am, &am), "sqr == x*x");
        assert_eq!(par.sqr(zero), zero, "0^2");
        assert_eq!(par.sqr(par.r1()), par.r1(), "1^2 mont");

        // --- add / sub / neg vs the independent wide model -----------------
        let (hi, lo) = wide_add::<LIMBS>(aval.limbs(), bval.limbs());
        let expect_add = ref_reduce::<LIMBS>(hi, &lo, p);
        assert_eq!(
            par.add(&aval, &bval),
            Fe::<LIMBS>::from_limbs(expect_add),
            "add vs wide model"
        );
        let sum = par.add(&aval, &bval);
        assert_eq!(par.sub(&sum, &bval), aval, "(aval+bval)-bval == aval");
        assert_eq!(par.sub(&aval, &aval), zero, "aval-aval");
        assert_eq!(par.add(&aval, &zero), aval, "aval+0");
        let diff = par.sub(&aval, &bval);
        assert_eq!(par.add(&diff, &bval), aval, "(aval-bval)+bval == aval");
        let neg_b = par.neg(&bval);
        assert_eq!(par.add(&bval, &neg_b), zero, "bval + (-bval) == 0");
        assert_eq!(par.neg(&neg_b), bval, "-(-bval) == bval");
        assert_eq!(par.neg(&zero), zero, "-0");

        // --- inv vs plain-domain xgcd cross Fernat: x * x^-1 == 1 ----------
        let inv_a = par.inv(&am);
        assert_eq!(par.mul(&am, &inv_a), par.r1(), "aval * aval^-1 == mont 1");
        let inv_b = par.inv(&par.to_mont(&bval));
        assert_eq!(
            par.mul(&par.to_mont(&bval), &inv_b),
            par.r1(),
            "bval * bval^-1"
        );
        assert_eq!(par.inv(&zero), zero, "inv(0) defined as 0");

        // --- batch vs per-element ------------------------------------------
        // every batch element forced coprime (product of p-coprimes stays
        // coprime), so the shared inverse exists for composite test moduli
        let mut cp = |v: Fe<LIMBS>| {
            let mut w = v;
            for _ in 0..(rng.next() % 97) {
                w = w.add(&w, p);
            }
            if w.is_zero() {
                w = Fe::<LIMBS>::from_limbs(one_limbs::<LIMBS>());
            }
            w
        };
        let xs = [
            cp(am),
            cp(par.to_mont(&bval)),
            cp(cval),
            par.r1(),
            cp(par.mul(&am, &cval)),
            cp(par.sub(&am, &par.to_mont(&bval))),
            cp(par.add(&am, &cval)),
            cp(aval),
        ];
        let batched = par.batch_inverse::<8>(&xs);
        for (got, x) in batched.iter().zip(xs.iter()) {
            assert_eq!(*got, par.inv(x), "batch vs per-element inverse");
        }
        let single = [am];
        assert_eq!(
            par.batch_inverse::<1>(&single)[0],
            par.inv(&am),
            "batch of one"
        );

        // --- decimal boundary ----------------------------------------------
        if LIMBS <= 2 {
            // u128-exact model: value < 2^128 fits
            let val = u128_from_limbs::<LIMBS>(aval.limbs());
            let s = MontParams::<LIMBS>::to_dec(&aval);
            let reparsed = MontParams::<LIMBS>::from_dec(&s)
                .unwrap_or_else(|exponent| panic!("reparse {exponent}"));
            assert_eq!(reparsed, aval, "dec round trip small");
            let expect_dec = u128_to_string(val);
            assert_eq!(s, expect_dec, "to_dec vs u128 model");
        }
    }

    // --- from_dec/to_dec on canonical fixtures incl. edge encodings ----------
    for s in [
        "0",
        "1",
        "2",
        "10",
        "18446744073709551615",
        "18446744073709551616",
        "340282366920938463463374607431768211455",
        "0000000123",
        "123",
    ] {
        let v = match MontParams::<LIMBS>::from_dec(s) {
            Ok(x) => x,
            // wider than the limb width: legal to skip for narrow moduli
            Err(FeError::DecimalOverflow) => continue,
            Err(exponent) => panic!("parse {s}: {exponent}"),
        };
        if Fe::<LIMBS>::cmp_limbs(v.limbs(), p) == core::cmp::Ordering::Less {
            let rt = MontParams::<LIMBS>::to_dec(&v);
            let canonical = s.trim_start_matches('0');
            let canonical = if canonical.is_empty() { "0" } else { canonical };
            assert_eq!(rt, canonical, "canonical decimal round trip");
        } else {
            // beyond the modulus: still parseable, just not aval residue; skip
        }
    }
    // invalid inputs
    assert!(matches!(
        MontParams::<LIMBS>::from_dec("12a4"),
        Err(FeError::InvalidDecimal)
    ));
    // empty string parses as zero by definition
    assert_eq!(
        MontParams::<LIMBS>::from_dec("").unwrap_or_else(|exponent| panic!("empty: {exponent}")),
        Fe::<LIMBS>::from_limbs([0_u64; LIMBS]),
        "empty decimal is zero"
    );
}

/// Limb-wise `aval + bval` into `(carry, 2L words)` for the wide model.
fn wide_add<const LIMBS: usize>(a: &[u64; LIMBS], b: &[u64; LIMBS]) -> (u128, [u128; T2]) {
    let mut out = [0_u128; T2];
    let mut carry = 0_u128;
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        let v = u128::from(*x) + u128::from(*y) + carry;
        out[i] = v & 0xFFFF_FFFF_FFFF_FFFF;
        carry = v >> 64;
    }
    out[LIMBS] = carry;
    (0, out)
}

/// u128 -> decimal (the L<=2 oracle's rendering).
fn u128_to_string(mut v: u128) -> String {
    if v == 0 {
        return String::from("0");
    }
    let mut buf = [0_u8; 40];
    let mut n = 0;
    while v > 0 {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    let mut s = String::with_capacity(n);
    for k in (0..n).rev() {
        s.push(buf[k] as char);
    }
    s
}

/// limbs -> u128 (callers guarantee LIMBS <= 2).
fn u128_from_limbs<const LIMBS: usize>(limbs: &[u64; LIMBS]) -> u128 {
    let mut v = 0_u128;
    for (k, w) in limbs.iter().enumerate() {
        v |= u128::from(*w) << (64 * k);
    }
    v
}
/// The distinct 384-bit field primes of the corpus, deduplicated,
/// ascending.
const PRIMES384: [&str; 43] = [
    "20382341820853234423840825688329019101101189275426194204365984074203757959383616959383036631061239138112927267520089",
    "20540151207176407610392811638129548448205144944910278982948996576713892299586270552571422734441315161712142945629849",
    "20622394400536669015009109445778032002575716997347454488103759663466131824487696837925141032629668839547983981006673",
    "20943044253804132319169216830228672625270249954489249987858922604701634645918538145031729465712318342252126112985153",
    "21055788153165092719902120162764441840863916414168155711589396355396184787671893056148679610453574714946317283911601",
    "21262683770905544338571543505453061536845396135304775106786244478927459953699178453429809049886663583535515332608417",
    "21690482571471944131858536333908058782272452491831771308020961342630740764170913541267450561542337158596383516743897",
    "21782971228112002125810473336838725345308036616026120243639513697227789232461459408261967852943809534324870610618161",
    "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241",
    "22771656396649042914677651938348976006738044330885828909690000917475479649330897416453073715484777125675617411561753",
    "23565722542837335065074829499441916969523862484272548221564258250579409483831082603756318140516261012072179955607649",
    "23576896825148261563986794905854575022252138407149635186332207102431578828005131860154350053063599250972940889198609",
    "23971312951249835125727253564197976328111252475442288537785054438561546287783425046926796895043478372563040474056649",
    "24412280675538104642884792561502783185577987209710041026341163083973933860854736635268965257725055809364646140091249",
    "25066384285441205903273832649434882702712612496016407378135255151484493899841608613787340526409623217340548154752257",
    "25481707350880489563331220397252197864427149004368996522335270121024731904125866347924725777243159725371357561236729",
    "27407396338439569164955230033365569790027808547807104696365020660004821507019814717465116357974159702372050777059873",
    "27845658323610558342493324384410335947445989111503711636352684588775122083872122365066007826271926755322572707136313",
    "28688293616765795404141427476803815352899912533728694325464374376776313457785622361119232589082131818578591461837297",
    "29147266190978487142724331180857761358464152478756370901789788622663454507157070029841119463934333045189074823748017",
    "29904458140618354476427451017550930593422131725263169701409831912303561396966291922475820357156233696613726793819113",
    "30609238151955025112052355607151891160055473451727463357136290171496228014314319402618394255507642663056173045397961",
    "31123778862031392435299439090755153401162704597024288571183830527113563344679315725116915983118187065183839828632113",
    "31180364593374161260541214644085545950368042282359256671297134949278949227610474415915698419926523326596302438006769",
    "31648573662208007208411279340972174081655191771220726603117102285639562723584318781472781870749438532939445789762497",
    "32009921376317960221576065562805166480546341594240230869485042707378974118124593731053232945497329129143547457317801",
    "32354709286228852182518787575716369018376048992530369544020867305267989998685044938366506455565414707817181388680633",
    "32512713267117547802229004817342438100721689377119915617511876448957214358251584089752707605032440065201094448831881",
    "32570677563636890576365869186469870364879811420628282404959348810134494363087895710691433232743794272463480085754961",
    "34025505520977025383797421109353705207329755039923206461385189688570023154971691983118444196840659984974006014915457",
    "34434335923751399698518505516722285557281631663360135021571830978812886664047949565106992641249608613800031755822209",
    "34850883414891516310048088524473091032039735302322749072119923383901524249650054933039485488287948424536010614809529",
    "36344353935396613718356487407699793893725869238821772569108732609306670398289558080400955729328602471783395378286633",
    "36347478437802048537119868924527781602382983008254976074874612889097641729112752259090095081683689659920202493703297",
    "36883284215161242563310145090645358935159680728419347578246433941874667246014425073058641415639952085274328207007361",
    "36972713617917281884750914540945557203256304584341577847131541606985792593160647528404736364994609090002393518365297",
    "37184132387158636185823166107076967114138479407440093455278818158072422008561996049871236605258164895216434405941633",
    "37198856165827359239624523956448360398873513822648810088561724187860467287854220885995282969477483102943902841369153",
    "37296045993145557762887615869529446066927464675046163533740890434147377036252939859599505430619316010543536008593953",
    "37392568050767930319799988287205396758117017539972057881598316494924185591542182483195697473804013824755052059608001",
    "37861187394286237954223210768267876485159987135721389001525364888539928951972506513033460251773122312456256755333769",
    "37990732850765540949258158252123434514839333303742675794943500457245740454631544112729007639103771574156034280604393",
    "38505005783574214474412480744393764780948137723283702040743108245361618646062618204011087438273094275540438104519273",
];

/// The distinct 512-bit field primes of the corpus, deduplicated,
/// ascending.
const PRIMES512: [&str; 56] = [
    "10021555678719333461534229671415111186370042343731278260845563503712408730714909065839911647708728633864627592037548672867112257016466864674007767253922097",
    "10060218540908435736634173235406368357048589196592148828376201588591059234309957485052136941552686476146780926855972646273339825261674895471491324476121697",
    "10131932795474437184505182928744955517005086247201546618805324424467046107439626954231777165370159951509101835472273379651227025599794671329418251258101177",
    "10165754444795254057389422393400930472583053728543041642319024171930216155078184719345890697917311487018908539453332431395199632756711975301609704092843793",
    "10346760583571096176856644232540829964140154551711351621271787144406751946103364695457404414101548368379536264694684184927538790127181041198956087282638713",
    "10473306979012881681599188179078055086202328584566380482326833033628842931201028832804536290696826411363117488736195190074394651481452738323121603833156393",
    "10562920556476600174223203553624763158759224241690200395609486946570543757980521851146458516500451409335864053457189473296570712977858859585999979839497081",
    "10616730147130856847276031405179851718247462275951720873249885397328505549794430944575049298068823565529950651569033210893286925068324349703093958450015353",
    "10647285162554269224437695647724644839843119123293152705260470723048638640392450736229016524149520637767470359801248882235773639225623705965188263473055241",
    "10677536468984211181039831761224781117000559491250142313574227596092399083139148800436973138245904996976593730312471043102238449476843927199724352123138913",
    "10949181517511926903567022348751201958461013848233333337252284131793670496593568885605542253013440341224349881301674089289841680074611115257051662616691737",
    "11140292070079840223478293553825852579756307272457526758455407348073991859638132039548754407195116517701496420375917235366272153337274234749677181046479241",
    "11157014936597533577019045418547240616925175420814360521608554171517236939326924856555251208920173226882496853458122801623011764787655866100297968178218817",
    "11383820622080743851306029214182718080855563154181355541498743853491046043538336594620813164814051012924415120005823675884185274830944198875192726828265297",
    "11487665893367899222355107344421070168598636715559742001518755192280067788122295545642125078713810151473262732817187528724738814802926117239350729502549313",
    "11576556656529186012421026869176068822191939852961823815901517714210326929093532615739621005695997271266436050043753102374986996342830833622067589326388969",
    "11605813619242976573270030739417432742386383152135543814151806150509223544935055861898978057855680549288259905678657401053040643579124366975449696646547113",
    "11629054801211706004419443560137925342280675682563984850356336001042892658038876793698258083522548784740766252109524130264962268004130304432618675290754433",
    "11685037692629544436418522744508054167282745075683333963951114538336503311896091970659888174669185217769701714376736146487719134933981559784973709552957801",
    "11870235722842965793915717289164026915525574991697293904376629205435775162253052338892386378423782853838596832972630793988864239781894306253881693229739449",
    "11971564937725142819283405343102452394219517439200754177998125173838273140006904866009097341514436842653399766350815005672865218078609842575520666728570201",
    "12003791098642037621560892862199749337206731482824811053973184067477553933302251555963517648909225129426028229957803674277229810351232349352687771411098657",
    "12102796718467692453393852465930884217844007320684812308884617565201361577388880939207166958041434281709858488170378000563611988660191912455690313966830713",
    "12509642519697332596114311053544618620747009389814652225369521188710171926174976419995384745134703589248167610052719613586668754176591418831031596093374569",
    "12708432680338950663024943793859785104581558550873132176922502140944191572407504723280648344247213496510204818459572682343834733112791489996438713040722713",
    "12740026520322163229338101893927031288254298898961140709601703660346758023771809107598270422219922815511074525617226446729563727652140299854867827057762097",
    "12826772525868542995993863552630880658950068926652633231964092210337092764237251131994848166209877304480048932720132480186262823567355089380901269920285577",
    "12942978066077029419384467090650680778545791198987839112733218154226202456650854446314697588718267646821306053679758777877942489272278682133825653213117273",
    "13069794699791756704189283477531321752185768325109229180654706539216914049959643607566051851562718277740945064072928161942644694593905061043501953558640041",
    "6772644826114336975395521564093976272857924418773374298215345596476892260493496637686700145278269579146144605357425079537260056407908058166728104826706641",
    "6808067327080679111966513889587167521833452796360394631731514300074163927499269804607689186677289253368624547532395593132495277053846962051715214181067049",
    "6920390285079512273302696404582911972264578475868268336762086064690280720220547446570404290836148341928470331899722422605152853844455708186803401682318609",
    "6926191998299775557228051679990184107308003134668712746978570129316018332430570191924825301565850815568703875111335260944754577838427804555602564950786897",
    "7181106593102322766813520532476531209871483588988471009176871145241389568314039093657656718839885029493125387894856821599452867350054864568294961595970889",
    "7296578671400180846340488819765224221032599696154274327503058673792604932489024645402035468500749839406774778822529582585837048996841112334675208148008273",
    "7383829322181609420717643550498284301822762121957563996751494118335844678856686816650259340126344543602329395690543893002632342847390262528563101453631249",
    "7414450614060932787248839197458070896684910960804177158392134961003575366268790629245141903395927609515264078025359653122837316120017343739991702588044217",
    "7925879388779818270822108768038895267533535400819446253716123243519501003959374444666474060360457012670942180897278261140356687371434584564816524729756569",
    "8245498483844445086274997696534494324318871629323439587180432555305925857658196874670618312457436840885370130522487176480691396150486059031119600012524801",
    "8380779820034448265154966159054835477696357572828327273565364892590557383123266250688404613890842142510687380806967918444847122708322525769781340041557697",
    "8420779903875279756603065163346889837055414440294897668354571673595315405287353764209959201404596284932170027888535337670888642377481800445761115380269649",
    "8510236036207253068508614967428092266661773054007334596390902004993409037244437599270481895235147192065946981872962110815581510080900322230030613433609929",
    "8587416972080439597425167287409941311633017835994180185338278272235877764956176312565471862127626538620260312442279353344585250964695020388211173631645601",
    "8593089364081001067462414866654031030011369860377686076521185730682021902004001446804904031667686514463236003668466017626568697473954285995216040950902881",
    "8732795211981967719223853752484420568831774283007885254650070724992722784292199925344685033347762258503637529768918721006025869309189556401554954935365617",
    "8746268412104364122590401256189368799957614918213941010980730641301654439417858210084651300822541590941125736513089898460381962115196275652326003031278753",
    "8786359934102436514978633891417766562160259052658042986450624118174984340932692337605038359551515406656318478331505297030190099751606005463323705066383041",
    "8803652642367490686800500812152951141533039658262067265584900306384497036408043913960439010879485280456295963028944969684231373465236681815575854801801537",
    "9069158124012783386919261859891326104095932201604665726925475589116835230298742553224266302713449742557574534803913789744550176999999570003705214704390217",
    "9200460722050362824128880874816963846428402133419587821922476691953499459138143260210705158151240733355428926202827167169183937677184899240672757880666481",
    "9343318003498310132807380534256947890601710761353122442766185787711033046735551269634576058634285039774281723160183108444844064019859933049793739915179009",
    "9367329192536614353969825571614784746581688133872824941332015624935819730507282545479782208538086552891932718692035451653750509854673642536729217033200809",
    "9569004333820764429459736949042280192002465065550168669273101643623459218410127778464060806179272357200390786174505285650425094011167595140853477499705177",
    "9639141353904923039979046809026012240224510644742503259454894126544223802678735442941322199545077147700061934760834787308248101230365644459023150446592073",
    "9788455676437959684897980727280589939325587387415117741017124676835427061115080584919771672642444455807393540858421196568448000473956486045538255860564609",
    "9794454636358384240729895767279977229411020075953528253025660757706495888891542340141549687900056461171671162700846411279434700622389478268943659614689001",
];

// ---------------------------- the tests -----------------------------------

/// Builds an odd modulus of exactly `bits` width from the stream.
fn odd_modulus<const LIMBS: usize>(bits: u32, rng: &mut SplitMix64) -> [u64; LIMBS] {
    let mut m = [0_u64; LIMBS];
    assert!(bits as usize <= 64 * LIMBS && bits >= 2);
    let full = bits as usize / 64;
    let rem = bits % 64;
    for slot in m.iter_mut().take(full) {
        *slot = rng.next();
    }
    if rem > 0 {
        m[full] = (rng.next() >> (64 - rem)) | (1_u64 << (rem - 1));
    }
    m[0] |= 1;
    m
}

#[test]
fn params_rejects_bad_moduli() {
    assert!(matches!(
        MontParams::<3>::new([0, 0, 0]),
        Err(FeError::ZeroModulus)
    ));
    assert!(matches!(
        MontParams::<3>::new([4, 1, 0]),
        Err(FeError::EvenModulus)
    ));
    assert!(MontParams::<3>::new([3, 0, 0]).is_ok());
    assert!(MontParams::<1>::new([2]).is_err());
    assert!(MontParams::<1>::new([3]).is_ok());
}

#[test]
fn u128_cross_check_small_moduli() {
    // Library mul/sqr/redc AND the two-pass oracle against plain u128
    // arithmetic: p < 2^63 keeps a*b < 2^126 and a<<64 < 2^128 in one u128.
    let mut rng = SplitMix64(0xDEAD_BEEF_1234_5678);
    for _ in 0..4_000 {
        let pv: u64 = (((rng.next() | 1) % (1_u64 << 63)).max(3)) | 1;
        let p = [pv];
        let Ok(par) = MontParams::<1>::new(p) else {
            continue;
        };
        let a = u128::from(rng.residue_below::<1>(&p)[0]);
        let b = u128::from(rng.residue_below::<1>(&p)[0]);
        let m = u128::from(pv);
        let am = u64::try_from((a << 64) % m).unwrap_or(0);
        let bm = u64::try_from((b << 64) % m).unwrap_or(0);
        let expect_mul = u64::try_from((((a * b) % m) << 64) % m).unwrap_or(0);
        let expect_sqr = u64::try_from((((a * a) % m) << 64) % m).unwrap_or(0);
        let got_mul = par.mul(&Fe::from_limbs([am]), &Fe::from_limbs([bm]));
        let got_sqr = par.sqr(Fe::from_limbs([am]));
        let oracle = ref_mont_mul::<1>(&[am], &[bm], &p, par.n0());
        let red = par.redc_wide(ref_mul::<1>(&[am], &[bm]));
        assert_eq!(got_mul.low(), expect_mul, "L=1 mul vs u128");
        assert_eq!(got_sqr.low(), expect_sqr, "L=1 sqr vs u128");
        assert_eq!(oracle[0], expect_mul, "L=1 oracle vs u128");
        // redc(am*bm) == a*b*R^(2-1)= a*b*R: u128-exact expectation.
        let abm: u128 = (a * b) % m;
        let expect_red = u64::try_from((abm << 64) % m).unwrap_or(0);
        assert_eq!(red.low(), expect_red, "L=1 redc vs u128");
    }
}

/// Fermat probable-prime test on bases 2..=5, evaluated with the library's
/// own Montgomery mul (independently cross-checked against `u128` arithmetic
/// for small moduli, so this is sound as a test-support primality screen).
fn fermat_witness_free<const LIMBS: usize>(par: &MontParams<LIMBS>) -> bool {
    let one = Fe::<LIMBS>::from_limbs(one_limbs::<LIMBS>());
    let pm1 = par.neg(&one);
    for base in [2_u64, 3, 5] {
        let b = par.to_mont(&Fe::<LIMBS>::from_limbs({
            let mut l = [0_u64; LIMBS];
            l[0] = base;
            l
        }));
        let mut acc = par.r1();
        let mut pw = b;
        let mut e = *pm1.limbs();
        for _ in 0..64 * LIMBS {
            if e[0] & 1 == 1 {
                acc = par.mul(&acc, &pw);
            }
            pw = par.sqr(pw);
            // e >>= 1 (plain limb shift, big limbs first)
            let mut carry = 0_u64;
            for w in e.iter_mut().rev() {
                let next = *w & 1;
                *w = (*w >> 1) | (carry << 63);
                carry = next;
            }
            if e.iter().all(|w| *w == 0) {
                break;
            }
        }
        if acc != par.r1() {
            return false;
        }
    }
    true
}

#[test]
fn synthetic_moduli_full_battery() {
    // L = 1, 2, 3 at widths tiny through exactly full: genericity beyond the
    // production sizes.
    let mut rng = SplitMix64(0x0123_4567_89AB_CDEF);
    for bits in [17_u32, 63, 64, 100, 191, 192] {
        eprintln!("bits={bits}");
        if bits <= 64 {
            battery::<1>(
                prime_modulus::<1>(bits, 0x51ED_0000_0000_0001),
                200,
                &mut rng,
            );
        } else if bits <= 128 {
            battery::<2>(
                prime_modulus::<2>(bits, 0x51ED_0000_0000_0002),
                200,
                &mut rng,
            );
        } else {
            battery::<3>(
                prime_modulus::<3>(bits, 0x51ED_0000_0000_0003),
                200,
                &mut rng,
            );
        }
    }
}

/// Draws odd candidates until one passes the Fermat screen (bases 2, 3, 5,
/// evaluated with the library mul, itself u128-cross-checked); bounds the
/// inverse checks to coprime residues for composite-friendly widths.
fn params_from_dec<const LIMBS: usize>(s: &str) -> MontParams<LIMBS> {
    let v = MontParams::<LIMBS>::from_dec(s).unwrap_or_else(|e| panic!("{s}: {e}"));
    MontParams::<LIMBS>::new(v.limbs_owned()).unwrap_or_else(|e| panic!("{s}: {e}"))
}

fn prime_modulus<const LIMBS: usize>(bits: u32, seed: u64) -> [u64; LIMBS] {
    let mut rng = SplitMix64(seed);
    let mut attempts = 0_usize;
    for _ in 0..100_000 {
        let m = odd_modulus::<LIMBS>(bits, &mut rng);
        let Ok(par) = MontParams::<LIMBS>::new(m) else {
            continue;
        };
        let ok = fermat_witness_free::<LIMBS>(&par);
        if attempts < 5 {
            eprintln!("cand={m:?} fermat={ok}");
        }
        attempts += 1;
        if ok {
            return m;
        }
    }
    panic!("no Fermat-probable prime found for bits={bits}");
}

#[test]
fn all_corpus_primes_384() {
    let mut rng = SplitMix64(0x002E_005A_1984_0001);
    for s in PRIMES384 {
        let par = params_from_dec::<6>(s);
        battery::<6>(*par.modulus(), 24, &mut rng);
    }
}

#[test]
fn all_corpus_primes_512() {
    let mut rng = SplitMix64(0x005A_002E_3317_0002);
    for s in PRIMES512 {
        let par = params_from_dec::<8>(s);
        battery::<8>(*par.modulus(), 24, &mut rng);
    }
}

#[test]
fn anchor_curve_known_constants() {
    // Anchor-curve fixtures: the decimal parse/emit boundary on real
    // corpus values, and a Montgomery product chain cross-checked against
    // the two-pass oracle.
    let p = "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241";
    let n = "61760995553426173";
    let k = "37454031876727861";
    let par = params_from_dec::<6>(p);
    let nv = MontParams::<6>::from_dec(n).unwrap_or_else(|e| panic!("n: {e}"));
    let kv = MontParams::<6>::from_dec(k).unwrap_or_else(|e| panic!("k: {e}"));
    assert_eq!(MontParams::<6>::to_dec(&nv), n);
    assert_eq!(MontParams::<6>::to_dec(&kv), k);
    let km = par.to_mont(&kv);
    let nm = par.to_mont(&nv);
    let prod = par.mul(&km, &nm);
    let oracle = ref_mont_mul::<6>(km.limbs(), nm.limbs(), par.modulus(), par.n0());
    assert_eq!(prod, Fe::<6>::from_limbs(oracle), "2E k*n vs oracle");
    let plain = par.from_mont(&prod);
    let wide = ref_mul::<6>(kv.limbs(), nv.limbs());
    let reduced = par.redc_wide(wide);
    // redc(k*n) == k*n*R^-1; one more mul by r2 lands on the plain integer,
    // and the Montgomery image of the plain product must equal the CIOS one.
    assert_eq!(
        par.mul(&reduced, &par.r2()),
        plain,
        "2E redc/mul paths agree"
    );
    assert_eq!(par.to_mont(&plain), prod, "2E mont image agrees");
}

#[test]
fn batch_inverse_large_window() {
    // N = 64, the production squad width: batched == per-element.
    let par = params_from_dec::<6>(PRIMES384[8]);
    let p = *par.modulus();
    let mut rng = SplitMix64(0x00BA_CC0D_E000_0064);
    let mut xs = [Fe::<6>::from_limbs([0; 6]); 64];
    for x in &mut xs {
        *x = par.to_mont(&Fe::<6>::from_limbs(rng.residue_below::<6>(&p)));
    }
    let batched = par.batch_inverse::<64>(&xs);
    for (b, x) in batched.iter().zip(xs.iter()) {
        assert_eq!(*b, par.inv(x), "batch64 element");
        assert_eq!(par.mul(x, b), par.r1(), "x * x^-1 == 1 (batch64)");
    }
}

#[test]
fn batch_inverse_zero_semantics() {
    // Documented behaviour: a zero anywhere zeroes the whole batch output.
    let pm = MontParams::<2>::from_dec("18446744073709551557").unwrap_or_else(|e| panic!("p: {e}"));
    let par = MontParams::<2>::new(pm.limbs_owned()).unwrap_or_else(|e| panic!("p: {e}"));
    let p = *par.modulus();
    let mut rng = SplitMix64(0x0000_0000_0000_0EED);
    let a = par.to_mont(&Fe::<2>::from_limbs(rng.residue_below::<2>(&p)));
    let b = par.to_mont(&Fe::<2>::from_limbs(rng.residue_below::<2>(&p)));
    let xs = [a, Fe::<2>::from_limbs([0, 0]), b];
    let out = par.batch_inverse::<3>(&xs);
    assert!(out.iter().all(Fe::<2>::is_zero), "zero batch -> zeros");
}

#[test]
fn mixed_width_aliases_exist() {
    // Fe384 / Fe512 aliases typecheck and behave as their generics.
    let x: Fe384 = Fe384::from_limbs([
        0x7152_3A6D_E82B_9C21,
        0x8CE3_9B5C_BD93_D5C5,
        0x1C4E_161B_9B14_9C68,
        0x66D4_A1B6_5BD3_A1D9,
        0x2A5E_A6A1_9C33_1E5F,
        0x8F53_D3E4_8B3F_2C21,
    ]);
    let par = MontParams::<6>::new(x.limbs_owned());
    assert!(par.is_ok());
    let _x: Fe512 = Fe512::from_limbs([1; 8]);
}

/// 1e6-multiplication timing sanity (gate: <= 55 ns L=6, <= 90 ns L=8,
/// release build). Prints the measurement; asserts only under release
/// because debug builds carry overflow checks by repo policy.
#[test]
fn mul_timing_gate() {
    let par6 = params_from_dec::<6>(PRIMES384[8]);
    let par8 = params_from_dec::<8>(PRIMES512[0]);
    let elapsed6 = timing_run::<6>(&par6);
    let elapsed8 = timing_run::<8>(&par8);
    println!("L=6: {elapsed6} ns/mul over 1e6 muls (gate 55)");
    println!("L=8: {elapsed8} ns/mul over 1e6 muls (gate 90)");
    if cfg!(not(debug_assertions)) {
        assert!(elapsed6 <= 55, "L=6: {elapsed6} ns > 55 ns gate");
        assert!(elapsed8 <= 90, "L=8: {elapsed8} ns > 90 ns gate");
    }
}

/// One timed 1e6-mul sweep at fixed width; returns ns/mul.
fn timing_run<const LIMBS: usize>(par: &MontParams<LIMBS>) -> u128 {
    const ROUNDS: u32 = 1_000_000;
    let p = *par.modulus();
    let mut rng = SplitMix64(0xFEED_FACE_CAFE_B0BA);
    let a = par.to_mont(&Fe::<LIMBS>::from_limbs(rng.residue_below::<LIMBS>(&p)));
    let b = par.to_mont(&Fe::<LIMBS>::from_limbs(rng.residue_below::<LIMBS>(&p)));
    let mut acc = a;
    let start = std::time::Instant::now();
    for _ in 0..ROUNDS {
        acc = par.mul(&acc, &b);
    }
    let _ = std::hint::black_box(acc);
    std::hint::black_box(start.elapsed().as_nanos()) / u128::from(ROUNDS)
}

// ---------------------------------------------------------------------------
// Edge regressions: near-2^(64L) moduli, the modulus 1
// ---------------------------------------------------------------------------

/// The carry out of the last row's first sweep is scratch, not value: on a
/// modulus with an all-ones top limb, squaring -1 sets it, and the product
/// must still be the unit (and must not trip the finalize assertion).
#[test]
fn squaring_minus_one_on_all_ones_top_limb_moduli() {
    fn check<const L: usize>(low: u64) {
        let mut modulus = [u64::MAX; L];
        modulus[0] = low;
        let par = MontParams::<L>::new(modulus).expect("odd modulus");
        let minus_one = par.r1().neg(par.modulus());
        assert_eq!(par.sqr(minus_one), par.r1(), "L = {L}: (-1)^2 == 1");
        assert_eq!(
            par.mul(&minus_one, &minus_one),
            par.r1(),
            "L = {L}: (-1)(-1) == 1"
        );
        // The value just below p as well: (p - 1) + 1 wraps to zero.
        let mut one = [0_u64; L];
        one[0] = 1;
        let mut top = modulus;
        top[0] -= 1;
        assert!(
            par.add(&Fe::from_limbs(top), &Fe::from_limbs(one))
                .is_zero(),
            "L = {L}: (p - 1) + 1 == 0"
        );
    }
    // 2^(64L) - c for small odd c (2^128 - 159 is prime; the identity needs none).
    check::<2>(u64::MAX - 158);
    check::<4>(u64::MAX - 188);
    check::<6>(u64::MAX - 316);
    check::<8>(u64::MAX - 568);
}

#[test]
fn modulus_one_has_zero_constants() {
    let par = MontParams::<2>::new([1, 0]).expect("1 is odd and nonzero");
    assert!(par.r1().is_zero(), "R mod 1 == 0");
    assert!(par.r2().is_zero(), "R^2 mod 1 == 0");
}

// ---------------------------------------------------------------------------
// The divstep inverse against the xgcd oracle
// ---------------------------------------------------------------------------

/// Random and edge elements at one limb width: the divstep inverse equals
/// the binary-xgcd inverse, and the product with the input is the unit.
fn inverse_battery<const L: usize>(par: &MontParams<L>, seed: u64) {
    let mut stream = SplitMix64(seed);
    let check = |value: Fe<L>| {
        let inverse = par.inv(&value);
        assert_eq!(
            inverse,
            par.inv_xgcd(&value),
            "L = {L}: divstep vs xgcd on {value:?}"
        );
        if !value.is_zero() {
            assert_eq!(
                par.mul(&value, &inverse),
                par.r1(),
                "L = {L}: x * x^-1 == 1"
            );
        }
    };
    let one = par.r1();
    check(Fe::from_limbs([0_u64; L]));
    check(one);
    check(one.neg(par.modulus()));
    check(par.add(&one, &one));
    check(par.r2());
    for _ in 0..400 {
        let raw: [u64; L] = core::array::from_fn(|_| stream.next());
        check(par.to_mont(&Fe::from_limbs(raw)));
    }
    // Small values, whose high limbs are zero on the way in.
    for small in 1_u64..40 {
        let mut limbs = [0_u64; L];
        limbs[0] = small;
        check(Fe::from_limbs(limbs));
    }
}

#[test]
fn divstep_inverse_matches_the_xgcd_oracle() {
    inverse_battery::<1>(&MontParams::new([1033]).expect("prime"), 1);
    inverse_battery::<1>(
        &MontParams::new([0xFFFF_FFFF_FFFF_FFC5]).expect("prime 2^64 - 59"),
        2,
    );
    inverse_battery::<2>(
        &MontParams::new([u64::MAX - 158, u64::MAX]).expect("prime 2^128 - 159"),
        3,
    );
    inverse_battery::<2>(
        &MontParams::new([4349, 0]).expect("small prime in a wide context"),
        4,
    );
    for (idx, prime) in PRIMES384.iter().enumerate().take(6) {
        inverse_battery::<6>(
            &params_from_dec::<6>(prime),
            100 + u64::try_from(idx).unwrap_or(0),
        );
    }
    for (idx, prime) in PRIMES512.iter().enumerate().take(6) {
        inverse_battery::<8>(
            &params_from_dec::<8>(prime),
            200 + u64::try_from(idx).unwrap_or(0),
        );
    }
    // The 384-bit primes again in the wide context the order derivation uses.
    inverse_battery::<8>(&params_from_dec::<8>(PRIMES384[0]), 300);
}

#[test]
fn elements_without_an_inverse_map_to_zero() {
    // 1000003 * 1000033: multiples of either factor are not invertible.
    let par = MontParams::<1>::new([1_000_003 * 1_000_033]).expect("odd modulus");
    for value in [1_000_003_u64, 1_000_033, 3 * 1_000_003] {
        assert!(
            par.inv(&Fe::from_limbs([value])).is_zero(),
            "{value} shares a factor with the modulus"
        );
    }
    let unit = par.to_mont(&Fe::from_limbs([12_345]));
    assert_eq!(
        par.mul(&unit, &par.inv(&unit)),
        par.r1(),
        "units still invert"
    );
}

/// Not a test: nanoseconds per inlined multiply at both production widths.
#[test]
#[ignore = "bench: prints ns per inlined multiply; run with --release -- --ignored bench_mul_inline --nocapture"]
fn bench_mul_inline() {
    fn run<const L: usize>(par: &MontParams<L>) -> f64 {
        let mut stream = SplitMix64(0x00B3_7C11);
        let factor = par.to_mont(&Fe::from_limbs(stream.residue_below(par.modulus())));
        let mut best = f64::INFINITY;
        for _ in 0..9 {
            let mut acc = par.r2();
            let started = std::time::Instant::now();
            for _ in 0..2_000_000_u32 {
                acc = par.mul_inline(&acc, &factor);
            }
            best = best.min(started.elapsed().as_secs_f64() * 1e9 / 2_000_000.0);
            assert!(!acc.is_zero());
        }
        best
    }
    println!(
        "bench_mul_inline: L=6 {:.1} ns, L=8 {:.1} ns",
        run::<6>(&params_from_dec::<6>(PRIMES384[8])),
        run::<8>(&params_from_dec::<8>(PRIMES512[0]))
    );
}

#[test]
fn the_inlined_multiply_is_the_multiply() {
    fn check<const L: usize>(par: &MontParams<L>, seed: u64) {
        let mut stream = SplitMix64(seed);
        for _ in 0..300 {
            let lhs = Fe::from_limbs(stream.residue_below(par.modulus()));
            let rhs = Fe::from_limbs(stream.residue_below(par.modulus()));
            assert_eq!(par.mul_inline(&lhs, &rhs), par.mul(&lhs, &rhs), "L = {L}");
            assert_eq!(par.mul_inline(&lhs, &lhs), par.sqr(lhs), "L = {L}: square");
        }
    }
    check::<1>(&MontParams::new([0xFFFF_FFFF_FFFF_FFC5]).expect("prime"), 1);
    check::<2>(
        &MontParams::new([u64::MAX - 158, u64::MAX]).expect("prime"),
        2,
    );
    check::<6>(&params_from_dec::<6>(PRIMES384[3]), 3);
    check::<8>(&params_from_dec::<8>(PRIMES512[3]), 4);
}
