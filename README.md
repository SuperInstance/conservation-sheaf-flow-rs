# conservation-sheaf-flow

Vector diffusion on a graph where each vertex holds a vector (a *stalk*)
and each edge carries one restriction map used at both ends. The crate
builds the associated Laplacian, runs forward-Euler diffusion
`dq/dt = -L q`, and computes the spectral gap that governs how fast the
diffusion equilibrates. It is deliberately *not* a general cellular sheaf:
one map per edge, shared by both endpoints, makes this a weighted vector
diffusion — and makes total quantity exactly conserved, which is the point.

## The idea in one paragraph

Put a quantity at every vertex of a graph — heat, mass, tokens, probability.
Let neighbouring vertices exchange quantity in proportion to their
difference. The total never changes (what leaves one vertex enters another),
differences decay, and the state relaxes to equilibrium. How fast it relaxes
is governed by a single number, the smallest non-zero eigenvalue of the
graph Laplacian — the *spectral gap*. This crate generalises the quantity
from a scalar to a vector per vertex, and the exchange rule from "difference"
to "difference after applying a linear map `R_e`", so components can be
mixed, projected, or filtered as they cross an edge.

## Mathematics

Let the graph have `n` vertices and stalk dimension `d`: the state is
`q ∈ R^(n*d)`, laid out vertex-major (`q[v*d + c]`). Each edge `e = (u, v)`
has a weight `w_e ≥ 0` and a restriction map `R_e` (a matrix with `d`
columns; the row count is free). The coboundary operator `B` maps a state to
edge disagreements, `(Bq)_e = R_e (q_u - q_v)`, and the sheaf Laplacian is

```text
L = B^T W B,        W = diag(w_e)
```

which expands block-wise to

```text
L_vv = sum over edges e at v of  w_e * R_e^T R_e
L_vu = -w_e * R_e^T R_e          for edge e = (v, u),  v != u
```

Three facts follow, and the crate is organised around them:

1. **Energy.** `q^T L q = sum_e w_e ||R_e (q_u - q_v)||^2 ≥ 0`. So `L` is
   symmetric positive semidefinite, its eigenvalues are real and
   non-negative, and the quadratic form is exactly the total weighted
   disagreement across edges. Equilibrium states are the kernel:
   `L q = 0` iff `R_e q_u = R_e q_v` on every positive-weight edge.
2. **Conservation.** Summing `(Lq)` over all vertices, each edge contributes
   `w_e R_e^T R_e (q_u - q_v) + w_e R_e^T R_e (q_v - q_u) = 0`. So the total
   of each stalk component, `sum_v q[v, c]`, is invariant under the flow —
   for *every* state, not just equilibria. This is why one map per edge
   matters: with different maps at the two ends (a general cellular sheaf)
   the cancellation fails and "conservation" needs redefining.
   `global_conservation_check` verifies this identity numerically;
   `verify_conservation_at_vertex` checks the stronger local statement
   `(Lq)_v = 0` at one vertex.
3. **Rate.** Under `dq/dt = -L q`, the component of `q` along an eigenvector
   with eigenvalue `λ` decays like `exp(-λ t)`. The kernel (λ = 0) persists;
   everything else decays at rate at least the spectral gap
   `λ_min>0`, the smallest non-zero eigenvalue. Large gap, fast mixing;
   gap near zero, a bottleneck (a weakly connected cluster) that holds its
   quantity for a long time.

### Worked example: complete graph K4, scalar stalks

With `d = 1`, identity restrictions, unit weights, `L` is the ordinary graph
Laplacian. For `K4` its eigenvalues are `0, 4, 4, 4`, so the spectral gap is
exactly 4. Diffusion from any start converges to the constant state equal
to the average — total divided by 4 — because the kernel is the constants
on a connected graph. The example below starts with total 12 spread as
`[4, 0, 0, 8]` per component pair and converges to `1` in the first
component at every vertex (total 4 over 4 vertices) — conservation and the
gap, visible in one assertion each. For a path graph the gap is much
smaller (`2 - 2cos(pi/n)` for `P_n`), which is the bottleneck effect: a line
mixes slowly, a clique mixes immediately.

### Numerics

Time-stepping is forward Euler, `q <- q - dt * L q`. Explicit Euler for
`dq/dt = -L q` is stable only when `dt ≤ 2/λ_max`; beyond that the state
grows instead of spreading. Rather than trusting the caller, `step` checks
the result: a step that would increase the state's norm (beyond a relative
`1e-12` allowance) or produce non-finite values is refused with
`SheafError::Unstable` and changes nothing. `converge` steps until every
component of `L q` is below a tolerance, and returns `false` — not a partial
success claim — if that is not reached within `max_steps` or a step is
refused. Eigenvalues are computed by dense symmetric decomposition
(nalgebra), sorted, with values within a relative tolerance of zero treated
as zero; `eigenvalue_min` returns `NaN` for a matrix that is not symmetric,
finite, and positive semidefinite, rather than inventing a gap.

## Install

```toml
[dependencies]
conservation-sheaf-flow = "0.2"
```

## Usage

```rust
use conservation_sheaf_flow::*;

let sheaf = ConservationSheaf::new(2, &Graph::complete(4)).unwrap();
assert!((spectral_gap(&sheaf) - 4.0).abs() < 1e-9);

let start = [4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0];
let mut flow = FlowState::new(2, 4, &start, 0.1);
assert!(flow.converge(&sheaf, 1000, 1e-9));
assert!((flow.quantities[0] - 1.0).abs() < 1e-8);
```

Custom restriction maps (one per edge, each with `stalk_dim` columns) go
through `ConservationSheaf::with_restrictions`; graphs come from
`Graph::new(n, edges)` (validated: no self-loops, endpoints in range),
`Graph::path`, `Graph::cycle`, `Graph::complete`, and `Graph::tree`
(which rejects edge sets that close a cycle).

## API

| Item | Meaning |
|---|---|
| `Graph`, `Edge { u, v, weight }` | Undirected graph; constructors above |
| `ConservationSheaf::new(d, &graph)` | Identity restriction maps |
| `ConservationSheaf::with_restrictions(d, &graph, &maps)` | Custom maps; builds `L` |
| `build_laplacian` | Rebuild `L` after editing restrictions/weights (validates shapes, finiteness, non-negative weights) |
| `FlowState::new(d, n, &initial, dt)` | State + time step |
| `step(&sheaf)`, `converge(&sheaf, max_steps, tol)` | Forward Euler with stability refusal; iterate to equilibrium |
| `entropy()` | Per-component Shannon entropy of `|q|` over vertices, normalised to `[0, 1]`, averaged over components |
| `spectral_gap(&sheaf)` | Smallest non-zero eigenvalue of `L` |
| `eigenvalue_min`, `eigenvalues_k_smallest` | Dense symmetric eigensolvers over `nalgebra::DMatrix` |
| `transport_cost`, `transport_plan`, `barycenter_flow` | Euclidean distance between states; surplus-to-shortage matching in vertex order (no geometry); component-wise mean state |
| `track_spectral_gap`, `track_spectral_gap_evolving`, `verify_non_decreasing_gap`, `compute_critical_time` | Record gap/entropy over a run; see Limits |

## Complexity and size caps

Everything is dense. The Laplacian is `(n*d) × (n*d)`, capped at
`MAX_DIM = 1024` total dimension, so memory is `O((n*d)^2)` and building `L`
is `O(m * d^2)` for `m` edges. Each Euler step is a dense matrix-vector
product, `O((n*d)^2)`; the spectral gap is a dense eigendecomposition,
`O((n*d)^3)`. Spectral tracking records at most `MAX_STEPS = 100_000` steps.
This is a small-graph, exact-arithmetic tool, not a sparse large-graph
solver.

## Limits and honest labels

- **Not a general cellular sheaf.** A cellular sheaf allows a different
  restriction map at each end of an edge and different stalk dimensions per
  vertex. Here: one map per edge, one stalk dimension everywhere. The
  conservation identity in §2 depends on that restriction.
- `track_spectral_gap` on a static sheaf records a constant gap — the
  Laplacian does not change during the flow, so "non-decreasing gap" is
  trivially true and proves nothing. `track_spectral_gap_evolving` scales
  restrictions by `1 + 0.1 * RMS(state)` each step and is labelled
  EXPERIMENTAL in the source: no theorem is claimed for it, and the gap may
  decrease.
- `transport_plan` matches surplus to shortage in vertex order with no
  distances involved; it is bookkeeping, not optimal transport.
  `transport_cost` is plain Euclidean distance between states.
- `entropy()` uses `|q|`, so sign information is discarded; a state and its
  negation have the same entropy.
- Invalid shapes, non-finite values, negative weights, and oversize inputs
  are refused with `SheafError` where the API returns `Result`; the
  infallible helpers signal trouble with `NaN`/`false`/`None` as documented
  per function.

## Examples and measured numbers

```bash
cargo run --example diffusion            # K4 diffusion, totals conserved
cargo run --release --example scale_bench # scale/timing harness
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --all -- --check
```

Measured scale results: [docs/THOR-PROVING-GROUND.md](docs/THOR-PROVING-GROUND.md).

Pairs with [edge-conservation](https://crates.io/crates/edge-conservation):
diffuse quantities here, then audit the conserved totals there
(`verify_conservation`) on an edge device.

## References

- Hansen, J. & Ghrist, R. "Toward a Spectral Theory of Cellular Sheaves."
  *Journal of Applied and Computational Topology* 3 (2019). (The general
  theory this crate restricts.)
- Chung, F. R. K. *Spectral Graph Theory* (AMS, 1997) — Laplacian
  eigenvalues, gaps, and mixing.
- Spielman, D. A. *Spectral and Algebraic Graph Theory* (draft text) —
  energy `q^T L q` as sum over edges.

## Related crates

- [edge-conservation](https://crates.io/crates/edge-conservation) — Conservation-law verification for edge deployment (no_std, small binary)
- [heat-spectral](https://crates.io/crates/heat-spectral) — Heat diffusion on graphs — equilibration time, spectral filtering, Fiedler value

## License

MIT
