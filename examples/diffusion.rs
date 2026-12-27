//! Diffusion of a two-component quantity on the complete graph K4.
//! Run: cargo run --example diffusion
use conservation_sheaf_flow::*;

fn component_totals(q: &[f64], stalk: usize) -> Vec<f64> {
    let mut t = vec![0.0; stalk];
    for (i, v) in q.iter().enumerate() {
        t[i % stalk] += v;
    }
    t
}

fn main() {
    let stalk = 2;
    let sheaf = ConservationSheaf::new(stalk, &Graph::complete(4)).unwrap();
    let gap = spectral_gap(&sheaf);
    println!("spectral gap of K4 with stalk dim 2: {gap:.6} (expected 4)");
    assert!((gap - 4.0).abs() < 1e-9);

    let start = [4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0];
    let before = component_totals(&start, stalk);
    let mut flow = FlowState::new(stalk, 4, &start, 0.1);
    assert!(flow.converge(&sheaf, 1000, 1e-9), "flow should converge");
    let after = component_totals(&flow.quantities, stalk);
    println!("component totals before: {before:?}");
    println!("component totals after:  {after:?}");
    println!("equilibrated quantities: {:?}", flow.quantities);
    for (a, b) in before.iter().zip(&after) {
        assert!((a - b).abs() < 1e-8, "each component total is conserved");
    }
    // Pair with the edge-conservation crate to audit totals like these on
    // an edge device: verify_conservation(&after, before.iter().sum()).
    println!("OK: diffusion equilibrated and every component total conserved");
}
