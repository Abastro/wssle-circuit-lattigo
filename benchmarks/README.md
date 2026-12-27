# Benchmark and noise-measurement logs

All runs on Intel(R) Xeon(R) Gold 6542Y. The `BenchmarkWSSLE` runs pin
`GOMAXPROCS(1)`; the noise measurements do not (they are not timed).

| file | what it is |
|---|---|
| `01-bench-n13-Q103-P105.txt` | current `params.go`: N=2^13, LogQ=[52,51], LogP=[53,52], dnum=1, 32-bit commitments |
| `02-bench-n12-Q50-P54.txt` | previous params: N=2^12, LogQ=[50], LogP=[54], dnum=1 |
| `03-bench-hienaa-reference.txt` | HIENAA reference implementation, same circuit |
| `04-noise-vs-dnum-n12.txt` | sigma_circuit as P shrinks and decomposition digits grow, N=2^12 |
| `05-param-candidates-n13.txt` | four N=2^13 candidates: sigma, required logQ, slack, aggregate cost |
| `06-noise-coeff0-scaling.txt` | noise at the constant coefficient vs n and W |
| `07-flood-headroom-derived-ctH.txt` | noise and log q requirement after ct_H became a derived external product |
| `08-bench-n13-derived-ctH.txt` | timings after ct_H became a derived external product (3n external products, not 2n) |
| `09-three-parameter-sets.txt` | the three optimal parameter sets, with the estimator ceilings and the exact scale-ceiling rule. **Superseded** by 12: its lambda figures assume one Gaussian flooder, the relative trace and one coefficient per commitment |
| `10-bench-three-sets-partial.txt` | partial timings for sets A/B/C, n <= 1024 for A and B; stopped early, not final |
| `11-correctness-committee-elections.txt` | 10 full elections per set at n = 2048, 128-bit commitments, decrypted by the 32-member committee; exact checks, error and margin per trial |
| `12-flood-budget-committee.txt` | **Superseded** by 20. Flooding budget per set for committee decryption: sigma_0, stored error bound, 2mF + B against S/2, the no-wrap ceiling |
| `13-bench-threshold-decrypt.txt` | PartDec and FinDec timings per set, independent of n |
| `14-correctness-sweep.txt` | correctness over the benchmark grid: every set x n = 1, 2, .., 2048 x 3 elections, committee-decrypted, with the winner's sign recorded |
| `15-bench-sweep-pinned.txt` | **Superseded** by 21. The latency sweep, every set x n = 2 .. 2048, 10 runs each, pinned to one core; plus threshold decryption. Summary and caveats appended: set A at n <= 8 is inflated (see 16), and Aggregate still seeds with Enc(0) |
| `16-thp-warmup-investigation.txt` | why set A at small n is slow in 15: the first ~10 s of a process, before khugepaged collapses its heap into huge pages |
| `17-correctness-sweep-s64.txt` | the correctness sweep of 14, on the sets resized for 64-bit flooding (s = 64, d = 2 / 4 / 2) |
| `18-correctness-sweep-relative-trace.txt` | the sweep of 17 on the relative-trace layout (fragments at X^(kN/C), one relative trace, stored h_k + 1, aggregate from ct_H^(1)); checks the Z^c rotation, every c in [0, 2C) seen |
| `19-correctness-sweep-low.txt` | the sweep of 18 on the 40-bit sets ALow, BLow, CLow (s = 40, the Q/P layouts of a2861dd3, d = 1 / 2 / 1), single-uniform flooding |
| `20-flood-budget-six-sets.txt` | flooding budget of all six sets, single-uniform flooding (m*F + B against S/2). Supersedes 12 |
| `21-bench-sweep-pinned-six-sets.txt` | **Superseded** for A/B/C by 22, current for the Low sets. The latency sweep of 15 on all six sets, relative-trace layout, 15 s warm-up; plus threshold decryption. Summary (mean ± stddev) appended. Supersedes 15 |
| `22-bench-sweep-pinned-ABC.txt` | the latency sweep on sets A, B, C only, n = 16 .. 2048: W = min(32n, N/C) with weights drawn uniformly from [1, 50], the encoder derived inside `Aggregate`, and Register measured on its own (hot `b.N` loop) rather than inside the election; plus threshold decryption. Summary and a comparison against 21 appended. Supersedes 21 for A/B/C |
| `23-bench-ringo-snark-pastel-pinned.txt` | ringo-snark (`references/ringo-snark/submission/pastel`) zero-knowledge proofs for sets A, B, C: register proof (RLWE ct_H + RGSW ct_R) and threshold-decryption share proof, prove and verify, 10 fresh-process runs each, `taskset -c 10`, GOMAXPROCS=1, one warm-up run. Proof size is the Jindo analytic estimate |
| `24-bench-relect-pinned.txt` | Relect's own artifact (`references/new-ssle`, unweighted SSLE) on our grid: its `ssle_compute_time` / `ssle_ge_256_compute_time_improve` examples at n = 16 .. 2048, 10 fresh-process runs each, nightly + `simd`, `taskset -c 8`, single-threaded, one warm-up run. Summary, a per-n correctness check, and a comparison against 22 appended |
| `25-bench-ringo-snark-pastel-signed-monomial-pinned.txt` | same harness as 23 (core 10, GOMAXPROCS=1, 10 fresh-process runs per set, one warm-up), after ct_R's exponent was widened from [0, W) to [0, 2CW) (signed monomial over all C*W slots). Also includes the RegisterCircuit restructuring and the logFlood change (80/78/78) made after 23. Core 10's clock sampled per run: all runs at 4.08-4.10 GHz |
| `26-bench-ringo-snark-pastel-pinned.txt` | same harness as 25 (core 10, GOMAXPROCS=1, 10 fresh-process runs per set, one warm-up, clock sampled per run), on the coworker-updated register circuit: MonomialChecker over all C*W slots, so the circuit accepts +-Y^j for j in [0, CW), i.e. every exponent in [0, 2CW); GenRegister draws r in [0, CW), + sign only. Source md5s recorded at build time and checked unchanged at the end. All runs at 4.08-4.10 GHz |

## How each was produced

- **01** `go test ./examples/wssle-rgsw/ -run XXX -bench BenchmarkWSSLE -benchtime=3x -count=2`
- **02** same, `-benchtime=5x -count=3`, against the pre-N=2^13 `params.go`
- **03** run in `references/wssle-circuit-hienaa`, `-bench BenchmarkSweep -benchtime=5x -count=3`.
  Rows are labelled `aswritten` / `inplace`: `aswritten` is their `Aggregate` as shipped,
  `inplace` is the same fold rewritten onto `ExtProdTo`/`AddTo` with two ping-pong
  buffers. The `inplace` variant was a local modification, not their code.
- **11** `go test ./examples/wssle-rgsw/ -run TestWSSLE -count=1 -v`, condensed from the raw
  4.5 MB log as its header describes (per-party registration checks summarized, parallel
  output markers dropped; every trial's summary line kept verbatim).
- **12** `go test ./examples/wssle-rgsw/ -run TestFloodingBudget -count=1 -v`, raw.
- **13** `go test ./examples/wssle-rgsw/ -run XXX -bench BenchmarkThresholdDecrypt -benchtime 2s -count 3`, raw.
- **14** `go test ./examples/wssle-rgsw/ -run '^TestWSSLESweep$' -count=1 -v`, condensed like 11.
- **15** test binary from `go test -c`, then `taskset -c 8 wssle.test -test.run '^$' -test.bench '^BenchmarkWSSLE$'
  -test.benchtime 1x -test.count 10`, and `-test.bench '^BenchmarkThresholdDecrypt$' -test.benchtime 1s
  -test.count 10`; environment header, raw output, summary appended.
- **17** as 14, on the s = 64 parameters; condensed like 11.
- **16** reruns of set A's small cases with the 15 test binary, pinned the same way; see its header.
- **18** as 17, condensed like 11; run with two-uniform flooding, before the switch to one.
- **19** `go test ./examples/wssle-rgsw/ -run '^TestWSSLESweep$/Low$' -count=1 -v`, condensed like 11.
- **20** `go test ./examples/wssle-rgsw/ -run '^TestFloodingBudget$' -count=1 -v`, raw.
- **21** as 15 (test binary, `taskset -c 8`, `-test.benchtime 1x -test.count 10`, then threshold
  decryption at `-test.benchtime 1s -test.count 10`), with `BenchmarkWSSLE`'s 15 s warm-up; raw
  output, summary appended.
- **22** as 21, restricted to `^(A|B|C)$`, in three parts: `BenchmarkWSSLE` at `-test.benchtime 1x
  -test.count 10`, `BenchmarkRegister` at `-test.benchtime 1s -test.count 10`, and
  `BenchmarkThresholdDecrypt` at the same; raw output, summary and comparison appended.
- **24** built in `references/new-ssle` with `cargo +nightly build --release --package ssle_core
  --example <ex> --features="<gt16|gt128> simd"`, the binaries copied aside so no rebuild falls
  between measurements, then `RUST_LOG=off taskset -c 8 <ex> -p n` ten times per n. Party count
  picks the example and the features, per the artifact's README; the examples are single-threaded
  unless built with `parallel`. Environment header, raw output, summary and comparison appended.
- **04**, **05**, **06** came from throwaway tests (`TestDigitTradeoff`, `TestN13Sweep`,
  `TestC0Scaling`) that were deleted after running. The logs survive; the code does not.

## Reading the numbers

- `ns/aggregate`, `ns/elect`, `ns/register`, `ns/decrypt` are per-election phase timings.
  `register` is one party's own work, not all n. From a2861dd3 on, `BenchmarkWSSLE` no longer
  reports `ns/decrypt`: decryption is the key committee's, and `BenchmarkThresholdDecrypt`
  (13) measures it separately.
- **`ns/decrypt` is not comparable between 01/02 and 03.** Lattigo's `DecryptNew` leaves
  the plaintext in NTT form, so decoding happens outside the timer; HIENAA's `Decrypt`
  returns decoded `float64` coefficients and includes it.
- Commitment width does not affect timing. 01 used 32-bit commitments, 02 and 03 used
  small ones; the phase timings are unaffected.
- 01 was run with `logDelta = 24`, sized for the non-flooded case. Delta plays no part
  in performance, so the timings hold for any Delta.

## Not captured

No correctness logs before 11. Every earlier command filtered `go test` output through
`grep` before writing, so the passing `TestWSSLE` runs of that time (five party counts,
13.3-17.8 bit decode precision at 32-bit commitments) exist only in the session
transcript. 11 is the first kept.
