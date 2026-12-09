//! The solve orchestration: per-problem wiring and envelope assembly. One extraction document per invocation: the document is
//! parsed into its problem, then driven.
//! Exit codes: 0 ok, 1 the problem failed (envelope still emitted), 3 when
//! the environment prevents the run.

use std::io::Write;
use std::time::Instant;

use rhosolver::{Envelope, Error, ResultEntry, SolveOpts, TelemetryOut};

use crate::cli::SolveArgs;

/// The run's outcome, decided once; the exit code is [`Exit::code`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exit {
    /// The problem solved.
    Ok,
    /// The problem failed; the envelope was still emitted.
    Failed,
    /// Environment/io damage prevented the run's primary output.
    Environment,
}

impl Exit {
    /// The process exit code.
    #[must_use]
    pub(crate) const fn code(self) -> u8 {
        match self {
            Self::Ok => 0,
            Self::Failed => 1,
            Self::Environment => 3,
        }
    }
}

/// One line on stderr. A closed or full stderr loses the line, never the
/// run.
fn report(event: &str, id: &str, detail: &str) {
    let _lost = writeln!(
        std::io::stderr().lock(),
        "rhosolver: {id}: {event} {detail}"
    );
}

/// A warning or diagnostic on stderr (never stdout, which carries only the
/// envelope).
fn warn(message: &str) {
    let _lost = writeln!(std::io::stderr().lock(), "rhosolver: {message}");
}

/// One stderr progress event; silenced by `--quiet`.
fn progress(args: &SolveArgs, event: &str, id: &str, detail: &str) {
    if !args.quiet {
        report(event, id, detail);
    }
}

/// A diagnostic for a run that cannot proceed. Printed whatever `--quiet`
/// says: the flag silences progress, not errors.
fn fatal(id: &str, detail: &str) {
    report("fatal", id, detail);
}

/// Effective worker count: the CLI value capped at the available
/// parallelism; absent `--threads`, four squads (`T = min(jobs, hw)` with the
/// default tuned on the reference anchor).
fn effective_jobs(requested: Option<usize>) -> std::num::NonZeroUsize {
    let hw = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    // The default caps at four squads: total walk steps grow linearly
    // with the squad population (each extra squad re-walks the same funnel)
    // while the wall gain of a wider fan-out is marginal — measured on the
    // reference anchor, an 8-core box: at the adopted squad width, 4
    // squads beat 6/7/8 by ~22-29% wall. An explicit `--threads` still wins,
    // hardware-capped as before.
    let default = hw.min(4);
    let capped = requested.unwrap_or(default).clamp(1, hw);
    std::num::NonZeroUsize::new(capped).unwrap_or(std::num::NonZeroUsize::MIN)
}

/// `part / whole` as a percentage with two decimals, exact for any `u64`
/// counters (hundredths in integer arithmetic, then one lossless
/// conversion).
pub(crate) fn percent(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        return 0.0;
    }
    let hundredths = u128::from(part) * 10_000 / u128::from(whole);
    f64::from(u32::try_from(hundredths).unwrap_or(u32::MAX)) / 100.0
}

/// Runs the solve verb end to end: one problem, one envelope.
pub(crate) fn run(args: &SolveArgs) -> Exit {
    let jobs = effective_jobs(args.threads);
    let text = match std::fs::read_to_string(&args.input_json) {
        Ok(text) => text,
        Err(err) => {
            fatal(&args.input_json, &format!("cannot read input: {err}"));
            return Exit::Environment;
        }
    };
    // The envelope discipline survives even a dead input document: one
    // synthetic error entry, then exit 1 (a malformed input is a content
    // failure, not an environment one) — unless the envelope itself cannot
    // be written.
    let reject = |err: &Error| {
        fatal("input", &err.to_string());
        if emit(
            args,
            &Envelope::new(vec![ResultEntry::failure("input", err)]),
        ) {
            Exit::Failed
        } else {
            Exit::Environment
        }
    };
    // One extraction document is one problem.
    let problem = match rhosolver::Problem::from_document_json(&text) {
        Ok(problem) => problem,
        Err(err) => return reject(&err),
    };
    if problem.n.is_none() {
        progress(
            args,
            "problem_start",
            &problem
                .id
                .clone()
                .unwrap_or_else(|| String::from("problem-0")),
            "deriving subgroup order",
        );
    }
    let entry = solve_one(args, &problem, 0, jobs);
    progress(
        args,
        "problem_done",
        entry.id.as_str(),
        if entry.ok { "ok" } else { "failed" },
    );
    let failed = !entry.ok;
    if !emit(args, &Envelope::new(vec![entry])) {
        return Exit::Environment;
    }
    if failed { Exit::Failed } else { Exit::Ok }
}

/// Solves the problem, isolating every failure into its result entry.
fn solve_one(
    args: &SolveArgs,
    problem: &rhosolver::Problem,
    index: usize,
    jobs: std::num::NonZeroUsize,
) -> ResultEntry {
    let prep = match rhosolver::Prepared::prepare(problem, index, jobs) {
        Ok(prep) => prep,
        Err(err) => {
            return failure(
                &problem
                    .id
                    .clone()
                    .unwrap_or_else(|| format!("problem-{index}")),
                &err,
            );
        }
    };
    let id = String::from(prep.id());

    // Mode/seed resolved exactly as the solver resolves them: the
    // per-problem overrides win over the CLI.
    let want_auto = prep.mode_req().unwrap_or(!args.plain);
    let seed = prep.seed_req().unwrap_or(args.seed);
    progress(args, "problem_start", &id, "solving");
    let started = Instant::now();
    let opts = SolveOpts {
        jobs,
        seed,
        want_auto,
        dp_bits: args.dp_bits,
    };
    let outcome = prep.solve(&opts);
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    match outcome {
        Ok(solved) => {
            for note in &solved.notes {
                progress(args, "note", &id, note);
            }
            progress(
                args,
                "solved",
                &id,
                &format!(
                    "k={} steps={} dps={} {elapsed_ms}ms",
                    solved.k, solved.telemetry.steps, solved.telemetry.dps
                ),
            );
            ResultEntry::success(
                &id,
                prep.echo().clone(),
                solved.k,
                prep.n(),
                solved.verified,
                TelemetryOut {
                    mode: String::from(solved.mode_used),
                    seed,
                    threads: jobs.get(),
                    steps: solved.telemetry.steps,
                    dps: solved.telemetry.dps,
                    escapes_pct: percent(solved.telemetry.escapes, solved.telemetry.steps),
                    elapsed_ms,
                },
            )
        }
        Err(err) => failure(&id, &err),
    }
}

/// The failure half, with the stderr diagnostic.
fn failure(id: &str, err: &Error) -> ResultEntry {
    warn(&format!("{id}: {err}"));
    ResultEntry::failure(id, err)
}

/// Emits the envelope: `--out` file or stdout, never both; stdout carries
/// only the envelope. `false` when it could not be written — an unwritable
/// stdout is an environment failure, not a panic.
fn emit(args: &SolveArgs, envelope: &Envelope) -> bool {
    let serialized = serde_json::to_string_pretty(envelope).unwrap_or_default();
    let written = if let Some(path) = args.out.as_deref() {
        std::fs::write(path, format!("{serialized}\n"))
    } else {
        let mut out = std::io::stdout().lock();
        writeln!(out, "{serialized}").and_then(|()| out.flush())
    };
    match written {
        Ok(()) => true,
        Err(err) => {
            warn(&format!("output failure: {err}"));
            false
        }
    }
}
