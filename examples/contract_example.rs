// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use conservation_sheaf_flow::{spectral_gap, ConservationSheaf, Graph};
    let sheaf = ConservationSheaf::new(2, &Graph::complete(4)).unwrap();
    println!("spectral gap {}", spectral_gap(&sheaf));
    assert!(sheaf.global_conservation_check(&[1.0; 8]));
}
