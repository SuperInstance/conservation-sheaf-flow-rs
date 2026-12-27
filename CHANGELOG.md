# Changelog

## 0.2.2

Textbook documentation release: README rewritten to textbook standard (mathematics, worked examples, API, complexity, limits) verified against the source; no API changes; fixed pre-existing broken rustdoc intra-doc links so  is warning-free.

## 0.2.1

Hardening release: version 0.2.0->0.2.1; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps.

## 0.2.0

- The spectral gap is the smallest non-zero eigenvalue also for stalk dimensions above 1 (K4 with two components gave 0, is 4).
- Vertex conservation checks each component. Unstable time steps are refused. `converge` means `L q` is below the tolerance.
- `theorem_holds` comes from the measured gaps. The evolving track uses the given restrictions.
- API: constructors and `step` return `Result`; `transport_plan` and `barycenter_flow` return `Option`. Sizes are limited.
- Metadata completed (keywords, categories, documentation, readme), `examples/diffusion.rs` and a scale harness added; measured on the Jetson AGX Thor in `docs/THOR-PROVING-GROUND.md`.
