//! The library test battery: schema, validation checks, the PH/CRT driver
//! on tiny embedded curves, the anchor-curve acceptance end-to-end, and the
//! envelope contract. Test curves:
//!
//! - `SMOOTH` p=1033, n=260 = 2^2*5*13 (pure brute-force PH, 2-digit lift)
//! - `MIXED`  p=4157, n=2138 = 2*1069 (engine inner solve, q > 1000)
//! - `PRIME`  p=4349, n=1109 (prime-order engine path)
//! - `ANCHOR` the acceptance anchor (auto mode, full pipeline)

use crate::Prepared;
use crate::envelope::{Envelope, ResultEntry};
use crate::error::{Check, Error};
use crate::problem::{Problem, XY};
use crate::solver::SolveOpts;

/// The anchor-curve acceptance constants.
const K_ANCHOR: u64 = 37_454_031_876_727_861;
const N_ANCHOR: u64 = 61_760_995_553_426_173;

/// A tiny curve instance: `(p, n, gx, gy, kx, ky, k)`.
type Vec6 = (u64, u64, u64, u64, u64, u64, u64);

/// p=1033, n=260=2^2*5*13, k=87 — smooth composite, brute-force PH.
const SMOOTH: Vec6 = (1033, 260, 4, 182, 833, 940, 87);

/// p=4157, n=2138=2*1069, k=281 — composite with an engine-solved q.
const MIXED: Vec6 = (4157, 2138, 2, 1608, 70, 1367, 281);

/// p=4349, n=1109, k=1101 — prime order, direct engine path.
const PRIME: Vec6 = (4349, 1109, 9, 1565, 136, 3143, 1101);

fn problem_of(v: Vec6) -> Problem {
    let (p, n, gx, gy, kx, ky, _k) = v;
    Problem {
        id: None,
        p: p.to_string(),
        a: String::from("1"),
        b: String::from("0"),
        g: XY {
            x: gx.to_string(),
            y: gy.to_string(),
        },
        k: XY {
            x: kx.to_string(),
            y: ky.to_string(),
        },
        n: Some(n.to_string()),
        factors: None,
        mode: None,
        seed: None,
    }
}

fn opts(jobs: usize) -> SolveOpts {
    SolveOpts {
        jobs: core::num::NonZeroUsize::new(jobs).unwrap_or(core::num::NonZeroUsize::MIN),
        seed: 1337,
        want_auto: true,
        dp_bits: None,
    }
}

fn solve_quiet(prep: &Prepared, jobs: usize) -> crate::solver::SolveOut {
    prep.solve(&opts(jobs))
        .unwrap_or_else(|err| panic!("solve failed: {err}"))
}

// -- the extraction document ---------------------------------------------------

/// An extraction document for the given integers, `dec` form only.
fn document(id: &str, v: Vec6) -> String {
    let (p, _n, gx, gy, kx, ky, _k) = v;
    let field = |value: u64| format!(r#"{{"dec": "{value}"}}"#);
    format!(
        r#"{{"extraction": {{"id": "{id}", "fields": {{"p": {}, "a": {}, "b": {}, "gx": {}, "gy": {}, "kx": {}, "ky": {}}}}}}}"#,
        field(p),
        field(1),
        field(0),
        field(gx),
        field(gy),
        field(kx),
        field(ky)
    )
}

/// The document of key `2E` as the extractor writes it, cut down to a few
/// sources: the label, every field with its offset, category and both
/// number forms, and the sections the solver does not read.
const DOCUMENT_2E: &str = r#"{
  "extraction": {
    "id": "2E",
    "sources": ["BINK/1998/BINKID-2E.bin", "PIDGEN.DLL [BINK 1]"],
    "bin": "bins/2E.bin",
    "image_bytes": 368,
    "fields": {
      "identifier": {"offset": "0x000", "category": "identity", "dec": "46", "hex": "0x0000002E"},
      "sig_bits": {"offset": "0x01C", "category": "key_format", "dec": "55", "hex": "0x00000037"},
      "p": {"offset": "0x020", "category": "field",
            "dec": "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241",
            "hex": "0x92DDCF14CB9E71F4489A2E9BA350AE29454D98CB93BDBCC07D62B502EA12238EE904A8B20D017197AAE0C103B32713A9"},
      "a": {"offset": "0x050", "category": "curve", "dec": "1", "hex": "0x1"},
      "b": {"offset": "0x080", "category": "curve", "dec": "0", "hex": "0x0"},
      "gx": {"offset": "0x0B0", "category": "generator",
             "dec": "10910744922206512781156913169071750153028386884676208947062808346072531411270489432930252839559606812441712224597826",
             "hex": "0x46E3775ECE21B0898D39BEA57050D422A0AF989E497962BAEE2CB17E0A28D5360D5476B8DC966443E37A14F1AEF37742"},
      "gy": {"offset": "0x0E0", "category": "generator",
             "dec": "19170993669917204517491618000619818679152109690172641868349612889930480365274675096509477191800826190959228181870174",
             "hex": "0x7C8E741D2C34F4478E325469CD491603D807222C9C4AC09DDB2B31B3CE3F7CC191B3580079932BC6BEF70BE27604F65E"},
      "kx": {"offset": "0x110", "category": "public_key",
             "dec": "14399230353963643339712940015954061581064239835926823517419716769613937039346822269422480779920783799484349086780408"},
      "ky": {"offset": "0x140", "category": "public_key",
             "dec": "5484731395987446993229594927733430043632089703338918322171291299699820472711849119800714736923107362018017833200634"}
    }
  },
  "interpretation": {"layout": "BINK1998", "parameter_bits": 384, "curve": {"equation": "y^2 = x^3 + x (mod p)"}},
  "validation": {"verdict": "accepted", "gates": [{"check": "checksum", "pass": true}]}
}"#;

#[test]
fn the_extraction_document_yields_the_label_and_the_seven_integers() {
    let problem = Problem::from_document_json(DOCUMENT_2E).unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(problem.id.as_deref(), Some("2E"));
    assert_eq!(
        problem.p,
        "22604814143135632990679956684344311209819952803216271952472204855524756275151440456421260165232069708317717961315241"
    );
    assert_eq!((problem.a.as_str(), problem.b.as_str()), ("1", "0"));
    assert_eq!(
        problem.g.x,
        "10910744922206512781156913169071750153028386884676208947062808346072531411270489432930252839559606812441712224597826"
    );
    assert_eq!(
        problem.k.y,
        "5484731395987446993229594927733430043632089703338918322171291299699820472711849119800714736923107362018017833200634"
    );
    // A document never carries the order or any solver override.
    assert_eq!(
        (problem.n, problem.factors, problem.mode, problem.seed),
        (None, None, None, None)
    );
}

#[test]
fn fields_load_from_either_number_form() {
    let doc = |p: &str| {
        format!(
            r#"{{"extraction": {{"fields": {{"p": {p}, "a": {{"hex": "1"}}, "b": {{"dec": "0"}}, "gx": {{"hex": "0X4"}}, "gy": {{"dec": " 182 "}}, "kx": {{"hex": "0x341"}}, "ky": {{"dec": "940", "hex": "0x3AC"}}}}}}}}"#
        )
    };
    // hex alone (with and without the prefix), dec alone, and both.
    for p in [
        r#"{"hex": "0x409"}"#,
        r#"{"hex": "409"}"#,
        r#"{"dec": "1033"}"#,
        r#"{"dec": "1033", "hex": "0x409"}"#,
    ] {
        let problem =
            Problem::from_document_json(&doc(p)).unwrap_or_else(|err| panic!("{p}: {err}"));
        assert_eq!(problem.id, None, "the label is optional");
        assert_eq!(
            (problem.p.as_str(), problem.a.as_str(), problem.b.as_str()),
            ("1033", "1", "0"),
            "{p}"
        );
        assert_eq!(
            (
                problem.g.x.as_str(),
                problem.g.y.as_str(),
                problem.k.x.as_str(),
                problem.k.y.as_str()
            ),
            ("4", "182", "833", "940"),
            "values are canonical decimal"
        );
        let prep = Prepared::prepare(&problem, 3, core::num::NonZeroUsize::MIN)
            .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(
            (prep.n(), prep.id()),
            (260, "problem-3"),
            "the order is derived; the default id is index-based"
        );
    }
    // Forms that disagree, are missing, or are not integers are refused by name.
    for (p, needle) in [
        (r#"{"dec": "1033", "hex": "0x40A"}"#, "different integers"),
        (r#"{"offset": "0x020"}"#, "neither `dec` nor `hex`"),
        (r#"{"dec": ""}"#, "extraction.fields.p.dec"),
        (r#"{"hex": "0x"}"#, "extraction.fields.p.hex"),
        (r#"{"dec": "0x409"}"#, "not a decimal integer"),
        (r#"{"hex": "40G"}"#, "not a hexadecimal integer"),
    ] {
        let err = Problem::from_document_json(&doc(p)).expect_err(p);
        assert!(matches!(err, Error::Parse { .. }), "{p}: got {err}");
        assert!(err.detail().contains(needle), "{p}: {err}");
    }
}

#[test]
fn anything_but_an_extraction_document_is_a_parse_error() {
    let err = Problem::from_document_json("{oops").expect_err("bad json");
    assert!(matches!(err, Error::Parse { .. }));
    assert_eq!(err.kind_str(), "Parse");
    // The retired problem-list format is not read.
    let old = r#"{"problems": [{"p":"1033","a":"1","b":"0","g":{"x":"4","y":"182"},"k":{"x":"833","y":"940"},"n":"260"}]}"#;
    let err = Problem::from_document_json(old).expect_err("the old format");
    assert!(err.detail().contains("extraction"), "{err}");
    // A missing field is named.
    let err = Problem::from_document_json(
        r#"{"extraction": {"id": "x", "fields": {"p": {"dec": "7"}}}}"#,
    )
    .expect_err("six fields missing");
    assert!(
        matches!(err, Error::Parse { .. }) && err.detail().contains("missing field"),
        "{err}"
    );
    // A curve outside the derivable class loads but cannot be prepared.
    let doc = r#"{"extraction": {"fields": {"p": {"dec": "7"}, "a": {"dec": "1"}, "b": {"dec": "0"}, "gx": {"dec": "0"}, "gy": {"dec": "0"}, "kx": {"dec": "0"}, "ky": {"dec": "0"}}}}"#;
    let err = Problem::from_document_json(doc)
        .and_then(|problem| Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN))
        .expect_err("p = 7 has no CM structure");
    assert!(
        matches!(err, Error::Unsupported { .. }),
        "derivation refusal, got {err}"
    );
    assert!(
        err.detail().contains("derivation"),
        "the refusal names the derivation: {err}"
    );
}

#[test]
fn hex_problem_fields_canonicalize() {
    let mut smooth = problem_of(SMOOTH);
    smooth.p = format!("0x{:X}", SMOOTH.0);
    smooth.n = Some(format!("0x{:X}", SMOOTH.1));
    let prep = Prepared::prepare(&smooth, 3, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(
        prep.echo().p,
        SMOOTH.0.to_string(),
        "0x input canonicalizes"
    );
    // A document round-trips to the same prepared problem as the vector.
    let loaded = Problem::from_document_json(&document("smooth", SMOOTH))
        .unwrap_or_else(|err| panic!("{err}"));
    let from_doc = Prepared::prepare(&loaded, 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(
        (from_doc.id(), from_doc.n(), from_doc.echo()),
        ("smooth", SMOOTH.1, prep.echo())
    );
}

// -- validation battery ------------------------------------------------------

#[test]
fn even_modulus_fails_p_not_prime() {
    let mut problem = problem_of(SMOOTH);
    problem.p = String::from("1034");
    let err =
        Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).expect_err("1034 is even");
    assert_eq!(err.check(), Some(Check::PNotPrime));
}

#[test]
fn off_curve_points_are_named_by_check() {
    let mut problem = problem_of(SMOOTH);
    problem.k.y = String::from("1"); // on-range, off-curve for x=833 (v=385)
    let err =
        Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).expect_err("K off curve");
    assert_eq!(err.check(), Some(Check::PublicNotOnCurve), "err = {err}");
    let mut problem = problem_of(SMOOTH);
    problem.g.x = String::from("7");
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).expect_err("G moved");
    assert!(matches!(
        err,
        Error::Validate {
            check: Check::PointNotOnCurve,
            ..
        }
    ));
}

#[test]
fn wrong_order_fails_generator_order_mismatch() {
    // On the CM class the foreign order is refused by the derived-group-
    // order cross-check before the n*G proof is even attempted.
    let mut problem = problem_of(PRIME);
    problem.n = Some(String::from("1108")); // 1108 does not divide #E
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("1108 does not divide the group order");
    assert_eq!(err.check(), Some(Check::OrderInconsistent));
    // Off the CM class the cross-check does not apply and the full n*G
    // proof is the order check: n + 1 must fail it by name.
    let mut problem = Problem {
        id: Some(String::from("ts70-wrong-n")),
        p: String::from("18138334699060030487"),
        a: String::from("54888"),
        b: String::from("35266"),
        g: XY {
            x: String::from("8672030004854535985"),
            y: String::from("9923234967086291101"),
        },
        k: XY {
            x: String::from("8744236968376162058"),
            y: String::from("13898433530373403818"),
        },
        n: Some(String::from("533480432317581165")),
        factors: None,
        mode: None,
        seed: None,
    };
    problem.n = Some(String::from("533480432317581165")); // ord(G) + 1
    let err =
        Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).expect_err("n + 1 != ord(G)");
    assert_eq!(err.check(), Some(Check::GeneratorOrderMismatch));
}

#[test]
fn inconsistent_factors_fail_factorization_incomplete() {
    let mut problem = problem_of(PRIME);
    problem.factors = Some(vec![String::from("2"), String::from("2")]);
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).expect_err("4 != 1109");
    assert_eq!(err.check(), Some(Check::FactorizationIncomplete));
}

#[test]
fn composite_cofactor_without_factors_is_refused() {
    let mut problem = problem_of(PRIME);
    // 1109 * 1000003 * 1000033: a multiple of ord(G) with a cofactor
    // product of two primes above the 10^6 trial-division bound. On the
    // CM class it never reaches factorization: the derived-group-order
    // cross-check refuses it first.
    problem.n = Some(String::from("1109039924109791"));
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("composite cofactor");
    assert_eq!(err.check(), Some(Check::OrderInconsistent), "got {err}");
}

// -- solver paths ------------------------------------------------------------

#[test]
fn prime_order_engine_path_solves_the_tiny_vector() {
    let prep = Prepared::prepare(&problem_of(PRIME), 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    let out = solve_quiet(&prep, 2);
    assert!(out.verified);
    assert_eq!(out.k, PRIME.6);
    assert_eq!(
        out.mode_used, "auto",
        "auto derives on p=4349 = 1 mod 4? plain fallback is fine too"
    );
}

#[test]
fn smooth_composite_ph_solves_with_digit_lifts() {
    let prep = Prepared::prepare(&problem_of(SMOOTH), 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    let out = solve_quiet(&prep, 1);
    assert!(out.verified);
    assert_eq!(out.k, SMOOTH.6);
    assert_eq!(out.mode_used, "plain");
    assert!(out.notes.iter().any(|note| note.contains("Pohlig-Hellman")));
}

#[test]
fn mixed_composite_ph_uses_the_engine_inner_path() {
    let prep = Prepared::prepare(&problem_of(MIXED), 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    let out = solve_quiet(&prep, 1);
    assert!(out.verified);
    assert_eq!(out.k, MIXED.6);
}

#[test]
fn per_problem_seed_and_mode_overrides_win() {
    let mut problem = problem_of(PRIME);
    problem.mode = Some(crate::problem::Mode::Plain);
    problem.seed = Some(7);
    let prep = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(prep.mode_req(), Some(false));
    assert_eq!(prep.seed_req(), Some(7));
}

// -- the anchor acceptance end-to-end -----------------------------------------

#[test]
#[ignore = "long: a full anchor-curve solve; run with `cargo test --release -- --ignored`"]
fn anchor_curve_end_to_end_acceptance() {
    // Key 2E is the anchor curve: document in, derived order, solved scalar.
    let problem = Problem::from_document_json(DOCUMENT_2E).unwrap_or_else(|err| panic!("{err}"));
    let prep = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(prep.id(), "2E");
    assert_eq!(prep.n(), N_ANCHOR);
    let out = solve_quiet(&prep, 4);
    assert_eq!(out.k, K_ANCHOR, "the acceptance anchor");
    assert!(out.verified);
    assert_eq!(out.mode_used, "auto");
    let entry = ResultEntry::success(
        prep.id(),
        prep.echo().clone(),
        out.k,
        prep.n(),
        out.verified,
        {
            crate::envelope::TelemetryOut {
                mode: String::from(out.mode_used),
                seed: 1337,
                threads: 4,
                steps: out.telemetry.steps,
                dps: out.telemetry.dps,
                escapes_pct: 0.0,
                elapsed_ms: 0,
            }
        },
    );
    let envelope = Envelope::new(vec![entry]);
    let text = serde_json::to_string_pretty(&envelope).unwrap_or_default();
    // Envelope discipline: decimal strings, verbatim values.
    assert!(text.contains("\"k\": \"37454031876727861\""));
    assert!(text.contains("\"verified\": true"));
    assert!(text.contains("\"n\": \"61760995553426173\""));
    let back: Envelope = serde_json::from_str(&text).unwrap_or_else(|err| panic!("{err}"));
    assert_eq!(back.results.len(), 1);
    assert!(back.results.first().is_some_and(|entry| entry.ok));
}

#[test]
fn envelope_integers_are_decimal_strings_not_numbers() {
    let prep = Prepared::prepare(&problem_of(PRIME), 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    let out = solve_quiet(&prep, 1);
    let entry = ResultEntry::success("p", prep.echo().clone(), out.k, prep.n(), true, {
        crate::envelope::TelemetryOut {
            mode: String::from("plain"),
            seed: 1,
            threads: 1,
            steps: 0,
            dps: 0,
            escapes_pct: 0.0,
            elapsed_ms: 0,
        }
    });
    let value: serde_json::Value = serde_json::to_value(&entry).unwrap_or(serde_json::Value::Null);
    let obj = value.as_object().unwrap_or_else(|| panic!("object"));
    assert_eq!(obj.get("ok"), Some(&serde_json::Value::Bool(true)));
    for key in ["k", "n"] {
        assert!(
            obj.get(key).is_some_and(serde_json::Value::is_string),
            "{key} must be a JSON string"
        );
    }
    let echo = obj.get("echo").cloned().unwrap_or(serde_json::Value::Null);
    let echo_obj = echo.as_object().unwrap_or_else(|| panic!("echo object"));
    for key in ["p", "g", "k"] {
        assert!(echo_obj.contains_key(key), "echo carries {key}");
    }
    // No k on failures; no error on successes.
    assert!(obj.get("error").is_none());
    let failure = ResultEntry::failure("bad", &Error::NoSolution);
    let value: serde_json::Value =
        serde_json::to_value(&failure).unwrap_or(serde_json::Value::Null);
    let obj = value.as_object().unwrap_or_else(|| panic!("object"));
    assert!(obj.get("k").is_none() && obj.get("error").is_some());
}

// -- error taxonomy surface --------------------------------------------------

#[test]
fn error_display_and_kind_mapping() {
    let cases: [(&str, Error); 5] = [
        (
            "Parse",
            Error::Parse {
                detail: String::from("x"),
            },
        ),
        (
            "Validate",
            Error::Validate {
                check: Check::PNotPrime,
                detail: String::from("y"),
            },
        ),
        (
            "Unsupported",
            Error::Unsupported {
                reason: String::from("z"),
            },
        ),
        ("Io", Error::Io(Box::new(std::io::Error::other("disk")))),
        ("NoSolution", Error::NoSolution),
    ];
    for (kind, err) in cases {
        assert_eq!(err.kind_str(), kind);
        assert!(
            !err.to_string().is_empty(),
            "Display is the user diagnostic"
        );
        assert_ne!(err.detail(), "");
    }
    let validate = Error::Validate {
        check: Check::GeneratorOrderMismatch,
        detail: String::from("d"),
    };
    assert_eq!(
        validate.check().map(Check::as_str),
        Some("GeneratorOrderMismatch")
    );
    assert_eq!(Error::NoSolution.check(), None);
}

#[test]
fn check_display_strings() {
    assert_eq!(Check::PNotPrime.to_string(), "PNotPrime");
    assert_eq!(Check::PointNotOnCurve.to_string(), "PointNotOnCurve");
    assert_eq!(
        Check::GeneratorOrderMismatch.to_string(),
        "GeneratorOrderMismatch"
    );
    assert_eq!(Check::PublicNotOnCurve.to_string(), "PublicNotOnCurve");
    assert_eq!(
        Check::FactorizationIncomplete.to_string(),
        "FactorizationIncomplete"
    );
}

// -- the a != 1 normalization (the engine's a=1 structural class) ------------

#[test]
fn fourth_root_tonelli_shanks_and_closed_form_branches() {
    use crate::solver::fourth_root;
    // p = 13 = 1 mod 4: the Tonelli-Shanks branch; fourth powers {1,3,9}.
    let p13 = fe::MontParams::<1>::new([13]).unwrap_or_else(|e| panic!("{e:?}"));
    let lit = |v: u64, par: &fe::MontParams<1>| par.to_mont(&fe::Fe::<1>::from_limbs([v]));
    for v in [1_u64, 3, 9] {
        let root = fourth_root(&lit(v, &p13), &p13).unwrap_or_else(|| panic!("no 4th root of {v}"));
        let sq = p13.sqr(root);
        let fourth = p13.sqr(sq);
        assert_eq!(
            p13.from_mont(&fourth),
            fe::Fe::<1>::from_limbs([v]),
            "u^4 == {v}"
        );
    }
    assert!(
        fourth_root(&lit(4, &p13), &p13).is_none(),
        "QR but not 4th power mod 13"
    );
    // p = 7 = 3 mod 4: the closed-form branch; fourth powers = QRs {1,2,4}.
    let p7 = fe::MontParams::<1>::new([7]).unwrap_or_else(|e| panic!("{e:?}"));
    for v in [1_u64, 2, 4] {
        let root = fourth_root(&lit(v, &p7), &p7).unwrap_or_else(|| panic!("no 4th root of {v}"));
        let sq = p7.sqr(root);
        let fourth = p7.sqr(sq);
        assert_eq!(p7.from_mont(&fourth), fe::Fe::<1>::from_limbs([v]));
    }
    assert!(fourth_root(&lit(3, &p7), &p7).is_none(), "3 is a QNR mod 7");
}

/// p=30853 (1 mod 4), a=16=2^4, b=2, n=1543 prime, k=62 -- a non-unit `a`
/// that must normalize onto the engine class and still solve exactly.
const QUARTIC: Vec6 = (30_853, 1_543, 10_763, 7_557, 10_400, 18_576, 62);

#[test]
fn quartic_a_normalizes_onto_the_engine_class_and_solves() {
    let mut problem = problem_of(QUARTIC);
    problem.a = String::from("16");
    problem.b = String::from("2");
    let prep = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    let out = solve_quiet(&prep, 1);
    assert!(out.verified);
    assert_eq!(out.k, 62);
}

/// The ts70 hidden-vector curve: p = 3 mod 4 and a = 0xD668 has no fourth
/// root, so no normalization applies — the general-a engine ladder solves
/// it in place (hidden vectors must solve, not bounce).
#[test]
fn qnr_a_curve_solves_on_the_general_a_ladder() {
    let problem = Problem {
        id: Some(String::from("ts70")),
        p: String::from("18138334699060030487"),
        a: String::from("54888"),
        b: String::from("35266"),
        g: XY {
            x: String::from("8672030004854535985"),
            y: String::from("9923234967086291101"),
        },
        k: XY {
            x: String::from("8744236968376162058"),
            y: String::from("13898433530373403818"),
        },
        n: Some(String::from("533480432317581164")),
        factors: None,
        mode: None,
        seed: None,
    };
    let prep = match Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN) {
        Ok(prep) => prep,
        other => panic!("expected a prepared general-a problem, got {other:?}"),
    };
    let out = solve_quiet(&prep, 1);
    assert!(out.verified, "general-a ts70 solve verifies in-process");
}

// -- hostile and degenerate inputs -------------------------------------------

#[test]
fn a_public_key_outside_the_subgroup_is_rejected() {
    // (0, 0) is a 2-torsion point of y^2 = x^3 + x; the subgroup of G has
    // odd order 1109, so it cannot hold it.
    let mut problem = problem_of(PRIME);
    problem.k = XY {
        x: String::from("0"),
        y: String::from("0"),
    };
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("K is not a multiple of G");
    assert_eq!(err.check(), Some(Check::PublicNotInSubgroup), "got {err}");
}

#[test]
fn the_identity_image_is_never_a_verified_answer() {
    // On the even-order vector the zero pair may or may not be 130 * G, but
    // k = 0 (whose affine image is the zero pair) is never its logarithm.
    let mut problem = problem_of(SMOOTH);
    problem.k = XY {
        x: String::from("0"),
        y: String::from("0"),
    };
    let prep = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .unwrap_or_else(|err| panic!("{err}"));
    assert!(!prep.verify_k(0), "0 * G is the identity, not (0, 0)");
    match prep.solve(&opts(1)) {
        Ok(out) => assert!(
            out.k == 130 && prep.verify_k(130),
            "the only possible logarithm of a 2-torsion point is n / 2, got {}",
            out.k
        ),
        Err(err) => assert!(
            matches!(err, Error::NoSolution),
            "a 2-torsion point outside the subgroup has no logarithm, got {err}"
        ),
    }
}

#[test]
fn an_order_above_64_bits_is_refused_not_truncated() {
    let mut problem = problem_of(PRIME);
    problem.n = Some(String::from("18446744073709552725")); // 2^64 + 1109
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("n does not fit the engine");
    assert!(matches!(err, Error::Unsupported { .. }), "got {err}");
    assert!(err.detail().contains("64 bits"), "{err}");
}

#[test]
fn a_proper_multiple_of_the_order_is_refused() {
    // ord(G) = 260 and 520 divides the group order 1040: it annihilates G
    // and passes the group-order cross-check, but it is not the order.
    let mut problem = problem_of(SMOOTH);
    problem.n = Some(String::from("520"));
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("520 is twice the order");
    assert_eq!(
        err.check(),
        Some(Check::GeneratorOrderMismatch),
        "got {err}"
    );
    assert!(err.detail().contains("multiple"), "{err}");
}

#[test]
fn empty_integer_fields_are_parse_errors() {
    let mut problem = problem_of(PRIME);
    problem.a = String::new();
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("an empty field is not zero");
    assert!(matches!(err, Error::Parse { .. }), "got {err}");
}

#[test]
fn composite_moduli_fail_the_screen_and_cannot_stall_the_square_root() {
    use crate::num;
    // 2^67 - 1 = 193707721 * 761838257287: no factor below the sieve bound
    // and a pseudoprime to base 2 (every Mersenne number is).
    let mersenne = num::parse_any("147573952589676412927").unwrap_or_else(|_| panic!("constant"));
    assert!(
        !num::looks_prime(&mersenne),
        "Miller-Rabin to further bases rejects 2^67 - 1"
    );
    assert!(!num::looks_prime(&num::small_wide(1)), "1 is not prime");
    assert!(!num::looks_prime(&num::small_wide(0)));
    assert!(num::looks_prime(&num::small_wide(2)) && num::looks_prime(&num::small_wide(1_000_003)));
    let mut problem = problem_of(PRIME);
    problem.p = String::from("147573952589676412927");
    let err = Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN)
        .expect_err("composite modulus");
    assert_eq!(err.check(), Some(Check::PNotPrime), "got {err}");
    problem.p = String::from("1");
    assert!(
        Prepared::prepare(&problem, 0, core::num::NonZeroUsize::MIN).is_err(),
        "p = 1 is refused"
    );
    // The square root over a composite modulus returns instead of spinning:
    // 1000003 * 1000033 has no residue with Euler value -1 to find.
    let ring =
        fe::MontParams::<1>::new([1_000_003 * 1_000_033]).unwrap_or_else(|err| panic!("{err}"));
    for value in [2_u64, 3, 5, 1_000_003] {
        let _root = crate::solver::sqrt_fe(&ring.to_mont(&fe::Fe::from_limbs([value])), &ring);
    }
}
