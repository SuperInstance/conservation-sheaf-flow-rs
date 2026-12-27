# conservation-sheaf-flow-rs

[![License](https://img.shields.io/badge/license-MIT-blue)] [![SuperInstance](https://img.shields.io/badge/SuperInstance-Fleet-purple)] [![GitHub](https://img.shields.io/badge/GitHub-SuperInstance-lightgrey)]



---

## What it does

Each vertex of a graph holds a vector. Each edge has a weight and one
restriction map, used at both ends (so this is not a general cellular sheaf).
The crate builds that Laplacian, runs forward-Euler diffusion, and finds the
spectral gap (smallest non-zero eigenvalue). Sheaves are limited to 1024
vertices times stalk dimension.

```rust
use conservation_sheaf_flow::*;

let sheaf = ConservationSheaf::new(2, &Graph::complete(4)).unwrap();
assert!((spectral_gap(&sheaf) - 4.0).abs() < 1e-9);

let start = [4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0];
let mut flow = FlowState::new(2, 4, &start, 0.1);
assert!(flow.converge(&sheaf, 1000, 1e-9));
assert!((flow.quantities[0] - 1.0).abs() < 1e-8);
```

## Install

```toml
[dependencies]
conservation-sheaf-flow = "0.2"
```

## Example

```bash
cargo run --example diffusion     # K4 diffusion, totals conserved
cargo run --release --example scale_bench  # scale/timing harness
```

Measured scale results: [docs/THOR-PROVING-GROUND.md](docs/THOR-PROVING-GROUND.md).

Pairs with [edge-conservation](https://crates.io/crates/edge-conservation):
diffuse quantities here, then audit the conserved totals there
(`verify_conservation`) on an edge device.

## Quick Start

```bash
git clone https://github.com/SuperInstance/conservation-sheaf-flow-rs
cd conservation-sheaf-flow-rs
```

## About

Part of the [SuperInstance](https://github.com/SuperInstance) fleet ecosystem — a distributed cognitive agent orchestration platform built across ARM64 and x86_64 clusters.

### Related Fleet Repos

- [⏱️ tminus-dispatcher](https://github.com/SuperInstance/tminus-dispatcher) — Temporal heartbeat for agent coordination
- [🔌 tminus-client](https://github.com/SuperInstance/tminus-client) — Client SDK + CLI
- [🌉 fleet-bridge](https://github.com/SuperInstance/fleet-bridge) — A2A dual-transport communication
- [🎼 symphony-runtime](https://github.com/SuperInstance/symphony-runtime) — Cognitive orchestration grammar
- [🧠 composite-headspace](https://github.com/SuperInstance/composite-headspace) — Dual-shell parallel reasoning
- [📡 i2i-bottle-agent](https://github.com/SuperInstance/i2i-bottle-agent) — Inter-agent bottle protocol
- [🧮 constraint-tminus-bridge](https://github.com/SuperInstance/constraint-tminus-bridge) — Constraint networks for agent alignment
- [🎻 symphony-orchestrator](https://github.com/SuperInstance/symphony-orchestrator) — Full stack orchestrator

## Related crates

- [edge-conservation](https://crates.io/crates/edge-conservation) — Conservation-law verification for edge deployment (no_std, small binary)
- [heat-spectral](https://crates.io/crates/heat-spectral) — Heat diffusion on graphs — equilibration time, spectral filtering, Fiedler value

## License

MIT

---

*🦀 Part of the **SuperInstance Fleet** — The crab inherits the shell. The forge shapes the steel.*
