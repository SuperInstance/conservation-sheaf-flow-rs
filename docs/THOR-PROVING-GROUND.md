# Thor proving ground — conservation-sheaf-flow 0.2.0

Measured 2026-12-26 (AKST) with `cargo run --release --example scale_bench`
(`CARGO_BUILD_JOBS=2`). Harness source: `examples/scale_bench.rs`. Each row
builds the sheaf (stalk dim 2, identity restrictions), computes the spectral
gap (smallest non-zero Laplacian eigenvalue), then runs 200 forward-Euler
diffusion steps from a hot start at vertex 0 and asserts the total quantity
is conserved. The last row is the largest supported sheaf
(512 vertices x stalk 2 = `MAX_DIM` 1024), 100 steps, no gap computation.

## Jetson AGX Thor (aarch64, cargo/rustc 1.100.1)

| graph | n | dim | spectral gap | checksum after 200 steps | elapsed |
|---|---:|---:|---:|---:|---:|
| path | 16 | 32 | 0.0384294392 | 174.5156199038 | 0.79 ms |
| path | 64 | 128 | 0.0024090876 | 698.1526601720 | 11.2 ms |
| path | 256 | 512 | 0.0001505963 | 2792.6106406879 | 215.9 ms |
| cycle | 64 | 128 | 0.0096305467 | 727.4048176058 | 4.1 ms |
| cycle | 256 | 512 | 0.0006023626 | 2928.5024632385 | 164.0 ms |
| complete | 16 | 32 | 16.0000000000 | 184.0000000000 | 0.26 ms |
| complete | 64 | 128 | 64.0000000000 | 761.0000000000 | 3.2 ms |
| complete | 128 | 256 | 128.0000000000 | 1528.0000000000 | 16.1 ms |
| path (max) | 512 | 1024 | — | total 1024.0000000000 | 29.3 ms |

Sanity anchors: complete-graph gap equals n exactly; path/cycle gaps match
2-2cos(pi/n) / 2-2cos(2pi/n); totals conserved to <1e-6 relative in every row
(asserted in the harness). Cost is dominated by the dense eigendecomposition
at dim 512 (~0.2 s); diffusion steps themselves are cheap (100 steps at the
maximum dim 1024: 29 ms including Laplacian construction).

## Cross-check: ProArt (x86_64 WSL, cargo 1.93.1)

Same harness, same deterministic values to all 10 printed decimals (gaps and
checksums identical row for row). Timings comparable: path-256 162 ms,
cycle-256 169 ms, complete-128 24 ms, path-max 37 ms. Full test suite
(60 unit + 3 integration + 1 doc-test) passes on both machines.
