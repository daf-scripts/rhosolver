# rhosolver

Recover the private scalar `k` behind an elliptic-curve public key `K = k*G`.

`rhosolver` reads one input JSON file describing a key — the field prime, the curve, the generator `G` and the public point `K` — works out the order of `G`, finds `k` by Pollard's rho method, checks `k*G == K`, and writes the answer as JSON. It is built for curves whose subgroup is small enough to search: orders up to 64 bits, over prime fields up to 512 bits.

Nothing about any particular curve is compiled in. The solver is four small crates with no bignum dependency: field arithmetic, curve arithmetic, the walk engine, and the problem layer with the binary.

## Quick start

```sh
cargo build --release
target/release/rhosolver key.json
```

The toolchain is pinned in `rust-toolchain.toml`.

## The input JSON file

The input is one JSON file per key. This is the smallest one `rhosolver` accepts:

```json
{
  "extraction": {
    "fields": {
      "p":  {"dec": "4349"},
      "a":  {"dec": "1"},
      "b":  {"dec": "0"},
      "gx": {"dec": "9"},
      "gy": {"dec": "1565"},
      "kx": {"dec": "136"},
      "ky": {"dec": "3143"}
    }
  }
}
```

Seven integers, all under `extraction.fields`:

| Field | Meaning |
|---|---|
| `p` | The prime modulus of the field. |
| `a`, `b` | The curve `y^2 = x^3 + a*x + b` over that field. |
| `gx`, `gy` | The generator `G`. |
| `kx`, `ky` | The public point `K`, whose scalar `k` is wanted. |

Each field is an object that holds the integer as `dec` (a decimal string), as `hex` (a hexadecimal string, `0x` optional), or as both. One form is enough. When both are present they must be the same integer, or the document is refused.

One more value is read when present: `extraction.id`, a label for the key, repeated in the result. Without it the label is `problem-0`.

Everything else in the file is ignored, so a full extractor record works as it is. This is the shape of a `bink-extract` record, which carries the same seven integers among its other fields:

```json
{
  "extraction": {
    "id": "2E",
    "sources": ["PIDGEN.DLL [BINK 1]"],
    "fields": {
      "identifier": {"offset": "0x000", "category": "identity", "dec": "46", "hex": "0x0000002E"},
      "p":  {"offset": "0x020", "category": "field", "dec": "2260...5241", "hex": "0x92DD...13A9"},
      "a":  {"offset": "0x050", "category": "curve", "dec": "1", "hex": "0x1"},
      "b":  {"offset": "0x080", "category": "curve", "dec": "0", "hex": "0x0"},
      "gx": {"offset": "0x0B0", "category": "generator", "dec": "1091...7826", "hex": "0x46E3...7742"},
      "gy": {"offset": "0x0E0", "category": "generator", "dec": "1917...0174", "hex": "0x7C8E...F65E"},
      "kx": {"offset": "0x110", "category": "public_key", "dec": "1439...0408", "hex": "0x5D8D...4BF8"},
      "ky": {"offset": "0x140", "category": "public_key", "dec": "5484...0634", "hex": "0x23A2...2BFA"}
    }
  },
  "interpretation": {"layout": "BINK1998"},
  "validation": {"verdict": "accepted"}
}
```

The long values are shortened here with `...`; a real file carries them in full.

### What the input does not contain

The order `n` of `G` is not an input. `rhosolver` derives it from `p` and `G` before it starts solving. That works for:

- curves `y^2 = x^3 + x` over a prime `p = 1 (mod 4)` — `a = 1` and `b = 0`, or any fourth-power `a` with `b = 0`, which is the same curve up to isomorphism;
- generators whose order, prime or composite, fits in 64 bits.

An input outside that class is refused with an `Unsupported` error.

### What is checked before solving

- `p` is odd and passes a primality screen (trial division, then Miller-Rabin to twelve bases).
- `a`, `b` and every coordinate are below `p`.
- `G` and `K` are on the curve.
- The derived `n` is the exact order of `G`.
- `n*K` is the identity, so `K` is a multiple of `G`. A `K` outside the subgroup has no `k` and is refused.

## Output

The result goes to stdout, or to a file with `--out`. Progress goes to stderr. Nothing else is written: no log, no files beside the input. For the minimal input above:

```text
$ target/release/rhosolver key.json
rhosolver: problem-0: problem_start deriving subgroup order
rhosolver: problem-0: problem_start solving
rhosolver: problem-0: solved k=1101 steps=0 dps=13 0ms
rhosolver: problem-0: problem_done ok
```

```json
{
  "rhosolver": {
    "version": "0.1.0",
    "toolchain": "1.100.1",
    "mode": "release"
  },
  "results": [
    {
      "id": "problem-0",
      "ok": true,
      "k": "1101",
      "verified": true,
      "n": "1109",
      "echo": {
        "p": "4349",
        "g": {"x": "9", "y": "1565"},
        "k": {"x": "136", "y": "3143"}
      },
      "telemetry": {
        "mode": "auto",
        "seed": 1337,
        "threads": 1,
        "steps": 0,
        "dps": 13,
        "escapes_pct": 0.0,
        "elapsed_ms": 0
      }
    }
  ]
}
```

- `k` is the scalar, with `0 < k < n`. `verified` is the in-process `k*G == K` check; a result is never reported without it.
- `n` is the order that was derived.
- `echo` repeats the inputs in canonical decimal. All integers in the result are decimal strings.
- `telemetry` records how the run went: the walk mode, the seed, threads, walk steps and distinguished points found. A curve this small is solved from the walk starts alone, which is why `steps` is 0.

An input that cannot be solved still produces a result, with the reason:

```json
{
  "id": "problem-0",
  "ok": false,
  "error": {
    "kind": "Validate",
    "check": "PublicNotOnCurve",
    "detail": "public key K is not on y^2 = x^3 + a*x + b"
  }
}
```

`kind` is one of `Parse` (the input is malformed), `Validate` (a named check failed), `Unsupported` (outside what the solver handles), `NoSolution`, or `Io`.

| Exit code | Meaning |
|---|---|
| 0 | Solved and verified. |
| 1 | The problem failed; the result says why. |
| 2 | Bad command line. |
| 3 | The input could not be read or the result could not be written. |

## Usage

```text
rhosolver [OPTIONS] <INPUT_JSON_FILE>
```

| Option | Effect |
|---|---|
| `-t`, `--threads <N>` | Worker threads. Default: the machine's parallelism, capped at 4. |
| `--out <FILE>` | Write the result to a file instead of stdout. |
| `--quiet` | Print no progress. Errors still print. |
| `-h`, `--help` | Print help. |
| `-V`, `--version` | Print the version. |

Advanced options, for experiments with the walk itself:

| Option | Effect |
|---|---|
| `--seed <N>` | The walk seed. Default 1337. |
| `--plain` | Use the plain walk instead of the automorphism walk. |
| `--dp-bits <N>` | Override the distinguished-point density. |

## How it works

**The order.** For `y^2 = x^3 + x` over `p = 1 (mod 4)` the number of points is `p + 1 - 2u`, where `p = u^2 + v^2` and `u` is the odd leg, signed so that `u = 1 (mod 4)`. The solver computes that decomposition, confirms the group order annihilates `G`, and then divides prime factors out of it for as long as the quotient still annihilates `G`. What remains is the exact order of `G`, with its factorization. Small primes come from trial division. The large cofactor is dropped whole when the order does not reach into it, and split with the elliptic-curve method when it does.

**The walk.** For a prime order, many walks step through the subgroup, each point a known combination `a*G + b*K`. A walk records the *distinguished points* it passes — points singled out by a fixed test on their coordinates. Two walks that meet follow the same path from then on and reach the same distinguished point with different `(a, b)`, and that pair gives `k`. The default `auto` mode treats the four points `P`, `-P`, `phi(P)`, `-phi(P)` as one, using the curve's automorphism `phi(x, y) = (-x, i*y)`; `--plain` folds only `P` and `-P` together. Walks run 256 to a batch per thread so that one field inversion serves the whole batch.

**Composite orders** are split by Pohlig-Hellman into one small problem per prime power and recombined. Orders up to 1024 are solved by a direct scan.

**Arithmetic** is fixed-limb Montgomery arithmetic sized to the modulus, with a batched-divstep inversion. There is no `unsafe` code.

## Layout

| Crate | What it holds |
|---|---|
| `crates/fe` | Prime-field arithmetic in the Montgomery domain. |
| `crates/ec` | Curve points: Jacobian and affine group law, scalar multiplication. |
| `crates/rho` | The walk engine: batched walks, distinguished points, the registry, collision algebra. |
| `crates/rhosolver` | The input file format, validation, order derivation, Pohlig-Hellman, the result, and the `rhosolver` binary. |

## Building and testing

```sh
cargo build --release
cargo test
cargo clippy --workspace --all-targets
cargo fmt --all -- --check
```

`cargo test` runs the fast suite in a few seconds. The long tests — full solves on a 384-bit curve and order derivation across 99 recorded moduli — are marked `#[ignore]` and take several minutes:

```sh
cargo test --release -- --ignored
```

Two of the ignored tests are throughput probes rather than tests. This one prints the time per walk step:

```sh
cargo test --release -p rho -- --ignored bench_walk_step --nocapture
```

## Scope

- One key per invocation. A batch is a loop over input files.
- Orders above 64 bits are refused.
- The order is derived only on `y^2 = x^3 + x` curves over `p = 1 (mod 4)`, so those are the curves the binary can solve. The library accepts a supplied order for other curves.
- The cost of a solve grows with the square root of the order. For scale, on an 8-core machine: a 384-bit key with a 56-bit order had its order derived in about a tenth of a second and was solved in about six seconds on 4 threads.

## License

Public domain, under the [Unlicense](LICENSE).
