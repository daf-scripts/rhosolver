//! The binary's acceptance battery: end-to-end solves through real files,
//! envelope discipline, input rejection, and the exit-code mapping. The
//! curve facts live in the library's own tests.

use std::sync::atomic::{AtomicUsize, Ordering};

use rhosolver::Envelope;

use crate::cli::SolveArgs;
use crate::solve;

/// Unique scratch directories, one per test.
fn scratch(tag: &str) -> std::path::PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "rhosolver-test-{}-{}-{tag}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let _created = std::fs::create_dir_all(&dir);
    dir
}

fn write(dir: &std::path::Path, name: &str, body: &str) -> String {
    let path = dir.join(name);
    std::fs::write(&path, body).expect("test scratch write");
    path.to_string_lossy().into_owned()
}

/// A solve invocation against files under `dir`, envelope captured to disk.
fn solve_to(dir: &std::path::Path, problems: &str, tune: impl FnOnce(&mut SolveArgs)) -> Envelope {
    let in_path = write(dir, "problems.json", problems);
    let out_path = dir.join("envelope.json");
    let mut args = SolveArgs {
        input_json: in_path,
        out: Some(out_path.to_string_lossy().into_owned()),
        quiet: true,
        ..Default::default()
    };
    tune(&mut args);
    let exit = solve::run(&args);
    assert_eq!(exit, solve::Exit::Ok, "solve failed; see stderr above");
    let text = std::fs::read_to_string(&out_path).expect("envelope written");
    serde_json::from_str(&text).expect("envelope parses")
}

/// The smooth-order acceptance vector `(p, n, gx, gy, kx, ky, k)`.
#[expect(dead_code, reason = "documents the vector behind smooth_json")]
const SMOOTH: (u64, u64, u64, u64, u64, u64, u64) = (1033, 260, 4, 182, 833, 940, 87);

/// An extraction document: the label and the seven integers, with the
/// number forms and extra sections a real one carries.
fn document(id: &str, fields: [u64; 7]) -> String {
    let [p, a, b, gx, gy, kx, ky] = fields.map(|value| {
        format!(
            r#"{{"offset": "0x000", "category": "test", "dec": "{value}", "hex": "0x{value:X}"}}"#
        )
    });
    format!(
        r#"{{"extraction": {{"id": "{id}", "sources": ["test"], "fields": {{"p": {p}, "a": {a}, "b": {b}, "gx": {gx}, "gy": {gy}, "kx": {kx}, "ky": {ky}}}}}, "validation": {{"verdict": "accepted"}}}}"#
    )
}

fn smooth_json() -> String {
    document("smooth", [1033, 1, 0, 4, 182, 833, 940])
}

#[test]
fn smooth_end_to_end_and_envelope_discipline() {
    let dir = scratch("smooth");
    let envelope = solve_to(&dir, &smooth_json(), |_| {});
    assert_eq!(envelope.results.len(), 1);
    let entry = &envelope.results[0];
    assert!(entry.ok, "{entry:?}");
    assert_eq!(entry.k.as_deref(), Some("87"));
    assert_eq!(entry.verified, Some(true));
    // Every problem integer is a decimal STRING in the JSON.
    let raw: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("envelope.json")).unwrap()).unwrap();
    let results = raw["results"].as_array().unwrap();
    for key in ["k", "n"] {
        assert!(
            results[0][key].is_string(),
            "{key} must be a JSON string, got {}",
            results[0][key]
        );
    }
    let echo = results[0]["echo"].as_object().unwrap();
    assert!(echo["p"].is_string());
    assert!(echo["g"]["x"].is_string() && echo["g"]["y"].is_string());
    assert!(echo["k"]["x"].is_string() && echo["k"]["y"].is_string());
}

#[test]
fn the_retired_problem_list_format_is_rejected() {
    let dir = scratch("old-format");
    let doc = r#"{"problems":[{"id":"a","p":"1033","a":"1","b":"0","g":{"x":"4","y":"182"},"k":{"x":"833","y":"940"},"n":"260"}]}"#;
    let in_path = write(&dir, "problems.json", doc);
    let out_path = dir.join("env.json");
    let args = SolveArgs {
        out: Some(out_path.to_string_lossy().into_owned()),
        input_json: in_path,
        ..Default::default()
    };
    assert_eq!(solve::run(&args), solve::Exit::Failed);
    let envelope: Envelope =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(envelope.results.len(), 1);
    assert_eq!(envelope.results[0].error.as_ref().unwrap().kind, "Parse");
}

#[test]
fn input_rejection_still_emits_an_envelope() {
    let dir = scratch("bad-input");
    let in_path = write(&dir, "problems.json", "{not json");
    let out_path = dir.join("env.json");
    let args = SolveArgs {
        input_json: in_path,
        out: Some(out_path.to_string_lossy().into_owned()),
        ..Default::default()
    };
    assert_eq!(solve::run(&args), solve::Exit::Failed);
    let envelope: Envelope =
        serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(envelope.results.len(), 1);
    assert_eq!(envelope.results[0].error.as_ref().unwrap().kind, "Parse");
}

// -- output -------------------------------------------------------------------

/// The prime-order vector `(p = 4349, n = 1109, k = 1101)`: large enough to
/// walk, so its log holds distinguished points.
fn prime_json() -> String {
    document("prime", [4349, 1, 0, 9, 1565, 136, 3143])
}

#[test]
fn percentages_are_exact_for_large_counters() {
    use crate::solve::percent;
    assert!((percent(1, 3) - 33.33).abs() < 1e-9);
    assert!(
        (percent(5_000_000_000, 10_000_000_000) - 50.0).abs() < 1e-9,
        "counters above 2^32 do not saturate"
    );
    assert!(percent(7, 0).abs() < 1e-9);
}

#[test]
fn an_unreadable_input_reports_even_when_quiet() {
    let args = SolveArgs {
        quiet: true,
        input_json: String::from("/nonexistent/rhosolver/problems.json"),
        ..Default::default()
    };
    assert_eq!(solve::run(&args), solve::Exit::Environment);
}

#[test]
fn a_run_writes_nothing_beside_the_input() {
    let dir = scratch("no-log");
    let envelope = solve_to(&dir, &prime_json(), |args| args.threads = Some(1));
    assert_eq!(envelope.results[0].k.as_deref(), Some("1101"));
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(
        names,
        ["envelope.json", "problems.json"],
        "only the input and the requested output"
    );
}
