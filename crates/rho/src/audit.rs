//! Hot-path operation audit (the per-step field-op budget).
//!
//! A crate-local counter for the field multiplications and squarings the
//! walk kernels issue directly. The batch step's budget is structural —
//! `λ` (mul), `λ²` (sqr), `y'` (mul), plus the automorphism `i·y` inside
//! [`crate::walk::canonicalize`] — and this counter is how the test suite
//! holds the kernel to it over long runs. `ec`'s own [`ec::op_counts`]
//! covers the group operations; the two together bound the whole step.
//!
//! Thread-local by design: each squad tallies its own thread, and the audit
//! test reads the tally of the thread it drove.

#[cfg(test)]
use core::cell::Cell;

#[cfg(test)]
thread_local! {
    static TALLY: Cell<u64> = const { Cell::new(0) };
}

/// Counts one field multiply-or-square issued by a hot path. A no-op
/// outside test builds: the tally exists for the test suite's budget audit
/// and must cost the shipped walk kernel nothing.
#[inline]
pub fn bump() {
    #[cfg(test)]
    TALLY.with(|t| t.set(t.get().wrapping_add(1)));
}

/// Zeroes the calling thread's tally.
#[cfg(test)]
pub fn reset() {
    TALLY.with(|t| t.set(0));
}

/// The calling thread's tally.
#[cfg(test)]
#[must_use]
pub fn total() -> u64 {
    TALLY.with(Cell::get)
}

#[cfg(test)]
mod tests {
    #[test]
    fn tally_counts_and_resets_on_the_calling_thread() {
        super::reset();
        super::bump();
        super::bump();
        assert_eq!(super::total(), 2);
        super::reset();
        assert_eq!(super::total(), 0);
    }
}
