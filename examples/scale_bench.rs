//! Proving-ground scale harness: spectral gaps and diffusion throughput
//! across graph sizes. Deterministic values (gaps, totals, checksums) must
//! match on every machine; only the timings vary.
//! Run: cargo run --release --example scale_bench
use conservation_sheaf_flow::*;
use std::time::Instant;

fn main() {
    println!("kind,n,stalk,dim,spectral_gap,steps,checksum,elapsed_ms");
    for (kind, n) in [
        ("path", 16usize),
        ("path", 64),
        ("path", 256),
        ("cycle", 64),
        ("cycle", 256),
        ("complete", 16),
        ("complete", 64),
        ("complete", 128),
    ] {
        let graph = match kind {
            "path" => Graph::path(n),
            "cycle" => Graph::cycle(n),
            _ => Graph::complete(n),
        };
        let stalk = 2;
        let t = Instant::now();
        let sheaf = ConservationSheaf::new(stalk, &graph).unwrap();
        let gap = spectral_gap(&sheaf);
        // Hot start at vertex 0, diffuse with a stable step.
        let mut start = vec![0.0; n * stalk];
        start[0] = n as f64;
        start[1] = 2.0 * n as f64;
        let dt = if kind == "complete" {
            0.5 / n as f64
        } else {
            0.05
        };
        let mut flow = FlowState::new(stalk, n, &start, dt);
        let steps = 200;
        for _ in 0..steps {
            flow.step(&sheaf).unwrap();
        }
        let checksum: f64 = flow
            .quantities
            .iter()
            .enumerate()
            .map(|(i, v)| v * (1.0 + (i % 7) as f64))
            .sum();
        let total: f64 = flow.quantities.iter().sum();
        assert!(
            (total - 3.0 * n as f64).abs() < 1e-6 * n as f64,
            "total conserved at n={n}: {total}"
        );
        println!(
            "{kind},{n},{stalk},{},{gap:.10},{steps},{checksum:.10},{:.3}",
            n * stalk,
            t.elapsed().as_secs_f64() * 1e3
        );
    }
    // Largest supported sheaf: 512 vertices x stalk 2 = MAX_DIM 1024.
    let n = 512;
    let sheaf = ConservationSheaf::new(2, &Graph::path(n)).unwrap();
    let mut start = vec![0.0; n * 2];
    start[0] = 1024.0;
    let mut flow = FlowState::new(2, n, &start, 0.05);
    let t = Instant::now();
    for _ in 0..100 {
        flow.step(&sheaf).unwrap();
    }
    let total: f64 = flow.quantities.iter().sum();
    assert!((total - 1024.0).abs() < 1e-6);
    println!(
        "path-max,{n},2,1024,na,100,{total:.10},{:.3}",
        t.elapsed().as_secs_f64() * 1e3
    );
}
