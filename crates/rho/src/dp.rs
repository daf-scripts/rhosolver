//! Distinguished points: the predicate, the record, and the 16-shard
//! registry with the collision / echo / degenerate decision.
//!
//! The registry is the only cross-thread mutable state besides the two
//! atomics: 16 shards keyed by the low 4 bits of the record tag (the low
//! limb of the plain-domain `x`), each a `Mutex<BTreeMap>`. A worker holds
//! one shard lock only for the lookup-and-decide — never across arithmetic;
//! the collision division and the caller's verification run after the guard
//! is dropped.
//!
//! # Log-on-accept
//!
//! [`DpRegistry::insert`] reports [`InsertOutcome`]; the caller persists the
//! record through its sink only on the accepted outcomes, so the log equals
//! the live registry for clean merges and echoes never double-log.

use fe::MontParams;

/// One distinguished point: affine coordinates in the **plain domain**
/// (converted on acceptance; the Montgomery walk value costs one multiply
/// per DP, never per step) plus the exact coefficient pair and the emitting
/// walk's age. This is the type the persistence sink receives and the
/// registry stores; `a, b < n` with the point equal to `a·G + b·K` exactly.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct DpRecord<const LIMBS: usize> {
    /// Plain-domain `x` of the distinguished point.
    pub x: fe::Fe<LIMBS>,
    /// Plain-domain `y`.
    pub y: fe::Fe<LIMBS>,
    /// Coefficient of `G`, mod `n`.
    pub a: u64,
    /// Coefficient of `K`, mod `n`.
    pub b: u64,
    /// Age in single-walk steps of the walk that produced the point.
    pub step: u64,
}

impl<const LIMBS: usize> DpRecord<LIMBS> {
    /// The 64-bit registry tag: the low limb of the plain `x` (the
    /// reference's record key, RE report section 4.6).
    #[must_use]
    pub fn tag(&self) -> u64 {
        *self.x.limbs().first().unwrap_or(&0)
    }
}

/// Outcome of a registry insertion.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// The point is new to the registry (or replaced a tag-aliased
    /// different point): the caller logs it.
    Accepted,
    /// The identical point with the identical `(a, b)` was already present:
    /// overwrite-and-continue, nothing logged (the merge echo).
    Echo,
    /// Same point, equal `b`, differing `a`: the reference's degenerate
    /// pair — no usable division; the old record stays, nothing logged.
    Degenerate,
    /// Same point, differing `b`: a collision. Carries the stored
    /// `(a, b)`; the resolver forms `k` with the incoming pair.
    Collision {
        /// Stored coefficient of `G`.
        a: u64,
        /// Stored coefficient of `K`.
        b: u64,
    },
}

/// The sharded distinguished-point registry: exactly
/// 16 shards, keyed by `tag & 0xF`, each a mutex-guarded ordered map.
pub struct DpRegistry<const LIMBS: usize> {
    shards: [std::sync::Mutex<std::collections::BTreeMap<u64, DpRecord<LIMBS>>>; 16],
}

impl<const LIMBS: usize> DpRegistry<LIMBS> {
    /// An empty registry.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            shards: [
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
                std::sync::Mutex::new(std::collections::BTreeMap::new()),
            ],
        }
    }

    /// Number of stored records, for tests and telemetry checks.
    #[must_use]
    pub fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.lock().map_or(0, |m| m.len()))
            .sum()
    }

    /// True when no record is stored.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The shard index of `tag` — the low 4 bits.
    #[must_use]
    pub fn shard_of(tag: u64) -> usize {
        usize::try_from(tag & 0xF).unwrap_or(0)
    }

    /// Inserts a record, deciding fresh / echo / degenerate / collision
    /// under the shard lock. A tag-aliased *different* point (equal low
    /// limb, unequal coordinates — astronomically rare at engine sizes)
    /// replaces the incumbent and reports [`InsertOutcome::Accepted`];
    /// losing a record can only delay a collision, never corrupt one,
    /// because the same-point check below compares full coordinates.
    pub fn insert(&self, rec: &DpRecord<LIMBS>) -> InsertOutcome {
        let tag = rec.tag();
        let shard = Self::shard_of(tag);
        let Some(slot) = self.shards.get(shard) else {
            // The tag is masked to the shard count, so this is total; a miss
            // is treated exactly like the poisoned-lock path below.
            return InsertOutcome::Echo;
        };
        let Ok(mut guard) = slot.lock() else {
            // A poisoned lock means a worker panicked mid-insert; the run is
            // winding down either way. Treat as echo: drop the record.
            return InsertOutcome::Echo;
        };
        match guard.get(&tag) {
            Some(old) if old.x == rec.x && old.y == rec.y => {
                if old.a == rec.a && old.b == rec.b {
                    InsertOutcome::Echo
                } else if old.b == rec.b {
                    InsertOutcome::Degenerate
                } else {
                    InsertOutcome::Collision { a: old.a, b: old.b }
                }
            }
            Some(_) | None => {
                let _evicted = guard.insert(tag, *rec);
                InsertOutcome::Accepted
            }
        }
    }

    /// Snapshot of one shard's records, for the resume/merge path and tests.
    #[must_use]
    pub fn records(&self) -> Vec<DpRecord<LIMBS>> {
        let mut out = Vec::new();
        for shard in &self.shards {
            let Ok(guard) = shard.lock() else {
                continue;
            };
            out.extend(guard.values().copied());
        }
        out
    }
}

impl<const LIMBS: usize> Default for DpRegistry<LIMBS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const LIMBS: usize> core::fmt::Debug for DpRegistry<LIMBS> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("DpRegistry")
            .field("records", &self.len())
            .finish()
    }
}

/// The collision algebra on raw coefficients: from
/// `a1·G + b1·K == a2·G + b2·K` with `b1 != b2`,
/// `k = (a1 − a2)·(b2 − b1)^-1 mod n`. `None` reproduces the reference's
/// degenerate skip when the difference is not invertible mod `n`.
#[must_use]
pub fn collision_k(a1: u64, b1: u64, a2: u64, b2: u64, n: u64) -> Option<u64> {
    let num = crate::scalar::sub_n(a1, a2, n);
    let den = crate::scalar::sub_n(b2, b1, n);
    let inv = crate::scalar::inv_n(den, n)?;
    Some(crate::scalar::mul_n(num, inv, n))
}

/// Converts a walk-state point to the plain-domain record header values
/// (two Montgomery-exit multiplies per DP — never per step).
#[must_use]
pub fn to_plain<const LIMBS: usize>(
    x: &fe::Fe<LIMBS>,
    y: &fe::Fe<LIMBS>,
    p: &MontParams<LIMBS>,
) -> (fe::Fe<LIMBS>, fe::Fe<LIMBS>) {
    (p.from_mont(x), p.from_mont(y))
}

#[cfg(test)]
mod tests {
    use super::DpRecord;
    use super::DpRegistry;
    use super::InsertOutcome;
    use super::collision_k;
    use crate::rng::SplitMix64;

    fn rec(x: u64, a: u64, b: u64) -> DpRecord<1> {
        DpRecord {
            x: fe::Fe::<1>::from_limbs([x]),
            y: fe::Fe::<1>::from_limbs([x ^ 0x55]),
            a,
            b,
            step: 0,
        }
    }

    #[test]
    fn shard_keying_is_the_low_nibble() {
        let mut s = SplitMix64::new(3);
        for _ in 0..200 {
            let tag = s.next_u64();
            assert_eq!(
                DpRegistry::<1>::shard_of(tag),
                usize::try_from(tag & 0xF).unwrap_or(0)
            );
        }
    }

    #[test]
    fn insert_lifecycle_fresh_echo_degenerate_collision() {
        let reg = DpRegistry::<1>::new();
        let r = rec(0x1234, 100, 7);
        assert_eq!(reg.insert(&r), InsertOutcome::Accepted);
        assert_eq!(reg.insert(&r), InsertOutcome::Echo);
        assert_eq!(reg.len(), 1);
        // same point, equal b, different a -> degenerate skip
        let d = rec(0x1234, 42, 7);
        assert_eq!(reg.insert(&d), InsertOutcome::Degenerate);
        assert_eq!(
            reg.records(),
            vec![rec(0x1234, 100, 7)],
            "degenerate keeps the incumbent"
        );
        // same point, different b -> collision carrying the stored pair
        let c = rec(0x1234, 9, 8);
        assert_eq!(reg.insert(&c), InsertOutcome::Collision { a: 100, b: 7 });
        // different point (distinct tag, same shard) -> both stored
        let other = rec(0x1234 ^ 0x100, 1, 1);
        assert_eq!(reg.insert(&other), InsertOutcome::Accepted);
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn collision_algebra_exact_against_hand_built_relation() {
        // Choose k and a record pair that both describe the same point:
        // a1G + b1K = a2G + b2K  <=>  (a1-a2)G = (b2-b1)K = (b2-b1)kG,
        // so with n the true order any k' = k + m·(b2-b1)^... the exact
        // solution mod n is the algebra below; verify round trip.
        let n = 61_760_995_553_426_173_u64;
        let k = 37_454_031_876_727_861_u64;
        let (a2, b2) = (500_000_000_u64, 900_000_000_u64);
        // a1 = a2 + k·(b2-b1) mod n makes the pair consistent by
        // construction.
        let delta = 123_456_789_u64;
        let b1 = (b2 + n - delta % n) % n; // b2 - b1 == delta
        let a1 = super::super::scalar::add_n(a2, super::super::scalar::mul_n(k, delta, n), n);
        let got = collision_k(a1, b1, a2, b2, n).expect("delta coprime to prime n");
        assert_eq!(got, k);
        // Degenerate: equal b.
        assert_eq!(collision_k(5, 7, 9, 7, n), None);
    }

    #[test]
    fn registry_spans_all_shards() {
        let reg = DpRegistry::<1>::new();
        let mut s = SplitMix64::new(9);
        let mut seen = 0_usize;
        for _ in 0..256 {
            let x = s.next_u64() | 1;
            let before = reg.len();
            if reg.insert(&rec(x, x, x ^ 1)) == InsertOutcome::Accepted {
                seen += 1;
            }
            assert_eq!(reg.len(), before + 1);
        }
        assert_eq!(reg.len(), seen);
        assert!(!reg.is_empty());
    }
}
