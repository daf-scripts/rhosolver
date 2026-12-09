//! rhosolver — the solve binary: one extraction document in, the recovered
//! scalar out in the result envelope. All solver logic lives in the
//! library crates.
//!
//! One document describes one key, so the binary works on exactly one
//! problem per invocation. Batches are a loop over documents, or the
//! library API.
//!
//! Exit codes: 0 all ok; 1 the problem failed (envelope still emitted);
//! 2 usage (clap's own); 3 environment/io failure preventing the primary
//! output.

mod cli;
mod solve;

#[cfg(test)]
mod bintests;

use cli::SolveArgs;

fn main() -> std::process::ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    match <SolveArgs as clap::Parser>::try_parse_from(args) {
        Ok(args) => {
            let exit = solve::run(&args);
            std::process::ExitCode::from(exit.code())
        }
        Err(err) => {
            let printed = err.print();
            drop(printed);
            let code = u8::try_from(err.exit_code()).unwrap_or(2);
            std::process::ExitCode::from(code)
        }
    }
}
