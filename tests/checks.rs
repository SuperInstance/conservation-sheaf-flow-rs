use conservation_sheaf_flow::*;

/// Smallest non-zero eigenvalue by cyclic Jacobi, to compare with.
fn jacobi_gap(s: &ConservationSheaf) -> f64 {
    let n = s.laplacian.nrows();
    let mut a: Vec<Vec<f64>> = (0..n)
        .map(|i| (0..n).map(|j| s.laplacian[(i, j)]).collect())
        .collect();
    for _ in 0..60 {
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q].abs() < 1e-13 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let sn = t * c;
                for row in a.iter_mut() {
                    let (x, y) = (row[p], row[q]);
                    row[p] = c * x - sn * y;
                    row[q] = sn * x + c * y;
                }
                let (rp, rq) = (a[p].clone(), a[q].clone());
                for k in 0..n {
                    a[p][k] = c * rp[k] - sn * rq[k];
                    a[q][k] = sn * rp[k] + c * rq[k];
                }
            }
        }
    }
    let mut v: Vec<f64> = (0..n).map(|i| a[i][i]).filter(|&x| x > 1e-8).collect();
    v.sort_by(f64::total_cmp);
    v.first().copied().unwrap_or(0.0)
}

#[test]
fn gaps_match_formulas_and_jacobi() {
    use std::f64::consts::PI;
    for d in [1, 2, 3] {
        for n in [2usize, 4, 7, 30] {
            let gap = |g: Graph| spectral_gap(&ConservationSheaf::new(d, &g).unwrap());
            let path = 2.0 - 2.0 * (PI / n as f64).cos();
            assert!((gap(Graph::path(n)) - path).abs() < 1e-8, "path {n} {d}");
            assert!(
                (gap(Graph::complete(n)) - n as f64).abs() < 1e-8,
                "K{n} {d}"
            );
        }
    }
    let mut state = 3u64;
    let mut rnd = move |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) % n
    };
    for _ in 0..1000 {
        let n = 2 + rnd(6) as usize;
        let d = 1 + rnd(3) as usize;
        let mut edges = Vec::new();
        for u in 0..n {
            for v in u + 1..n {
                if rnd(2) == 0 {
                    let weight = 1.0 + rnd(5) as f64;
                    edges.push(Edge { u, v, weight });
                }
            }
        }
        let g = Graph::new(n, edges).unwrap();
        let maps: Vec<_> = (0..g.edges.len())
            .map(|_| nalgebra::DMatrix::from_fn(d, d, |_, _| rnd(5) as f64 - 2.0))
            .collect();
        let s = ConservationSheaf::with_restrictions(d, &g, &maps).unwrap();
        let (got, want) = (spectral_gap(&s), jacobi_gap(&s));
        assert!((got - want).abs() < 1e-6 * want.max(1.0), "{got} {want}");
    }
}

#[test]
fn components_are_not_summed() {
    let s = ConservationSheaf::new(2, &Graph::path(2)).unwrap();
    assert!(!s.verify_conservation_at_vertex(&[1.0, -1.0, 0.0, 0.0], 0));
    assert!(!s.global_conservation_check(&[f64::NAN, 0.0, 0.0, 0.0]));
}

#[test]
fn unstable_or_impossible_input_is_refused() {
    let s = ConservationSheaf::new(1, &Graph::path(3)).unwrap();
    let mut f = FlowState::new(1, 3, &[0.0, 3.0, 0.0], 10.0);
    assert_eq!(f.step(&s), Err(SheafError::Unstable));
    assert_eq!(f.quantities, [0.0, 3.0, 0.0]);
    assert!(!f.converge(&s, 100, 1e-9));
    let mut slow = FlowState::new(1, 3, &[0.0, 3.0, 0.0], 1e-12);
    assert!(
        !slow.converge(&s, 10, 1e-9),
        "small steps are not convergence"
    );
    assert!(FlowState::new(1, 3, &[1.0], 0.1).step(&s).is_err());
    assert!(Graph::new(
        1,
        vec![Edge {
            u: 0,
            v: 5,
            weight: 1.0
        }]
    )
    .is_err());
    assert!(ConservationSheaf::new(usize::MAX, &Graph::path(3)).is_err());
    assert!(!track_spectral_gap(&s, &f, usize::MAX).theorem_holds);
}
