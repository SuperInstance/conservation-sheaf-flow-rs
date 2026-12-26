//! Conservation Sheaf Flow — Rust port
//!
//! A conservation sheaf assigns a stalk (vector space of conserved quantities)
//! to each vertex of a graph and a restriction map (flux operator) to each edge.
//! The sheaf Laplacian encodes conservation: flux in equals flux out at every vertex.
//!
//! ## Theorem (Static Conservation Sheaf)
//!
//! For a **static** conservation sheaf flow on a connected graph,
//! the spectral gap of the sheaf Laplacian is non-decreasing.
//! (Trivially: the Laplacian is fixed, so the gap is constant.)
//!
//! ## Open Question (Evolving Sheaf)
//!
//! When restriction maps evolve with flow energy, the spectral gap
//! may decrease. This is EXPERIMENTAL — the non-decreasing gap theorem
//! does NOT hold for evolving sheaves.

use nalgebra::DMatrix;

/// Largest sheaf Laplacian (vertices times stalk dimension) accepted.
pub const MAX_DIM: usize = 1024;
/// Most steps a spectral gap track will record.
pub const MAX_STEPS: usize = 100_000;

/// Why input was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SheafError {
    /// Sizes that do not fit together, or are too large.
    Shape(&'static str),
    /// A value that is not finite or out of range.
    Value(&'static str),
    /// The time step is too large: the flow would grow instead of spreading.
    Unstable,
}

impl std::fmt::Display for SheafError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(why) => write!(f, "shape: {why}"),
            Self::Value(why) => write!(f, "value: {why}"),
            Self::Unstable => write!(f, "time step is too large to be stable"),
        }
    }
}

impl std::error::Error for SheafError {}

// ═══════════════════════════════════════════════════════════════════════
// Graph primitives
// ═══════════════════════════════════════════════════════════════════════

/// An edge in the graph.
#[derive(Clone, Debug)]
pub struct Edge {
    pub u: usize,
    pub v: usize,
    pub weight: f64,
}

/// An undirected graph with adjacency lists.
#[derive(Clone, Debug)]
pub struct Graph {
    pub n: usize,
    pub edges: Vec<Edge>,
    /// adj[v] = list of edge indices incident to vertex v
    pub adj: Vec<Vec<usize>>,
}

impl Graph {
    /// Build a graph from an edge list. Takes ownership of the edges vector.
    /// Edges must join two different vertices below `n`.
    pub fn new(n: usize, edges: Vec<Edge>) -> Result<Self, SheafError> {
        if n > MAX_DIM {
            return Err(SheafError::Shape("too many vertices"));
        }
        if edges.iter().any(|e| e.u >= n || e.v >= n || e.u == e.v) {
            return Err(SheafError::Value("edge does not join two vertices"));
        }
        Ok(Self::build(n, edges))
    }

    /// For edges already known to be in range.
    fn build(n: usize, edges: Vec<Edge>) -> Self {
        let mut adj = vec![Vec::new(); n];
        for (eidx, e) in edges.iter().enumerate() {
            adj[e.u].push(eidx);
            adj[e.v].push(eidx);
        }
        Graph { n, edges, adj }
    }

    // `path`, `cycle` and `complete` stop at `MAX_DIM` vertices; a sheaf
    // cannot be built on anything larger.

    /// Create a path graph on n vertices (n-1 edges, all weight 1.0).
    pub fn path(n: usize) -> Self {
        let n = n.min(MAX_DIM);
        if n <= 1 {
            return Self::build(n, vec![]);
        }
        let mut edges = Vec::with_capacity(n - 1);
        for i in 0..n - 1 {
            edges.push(Edge {
                u: i,
                v: i + 1,
                weight: 1.0,
            });
        }
        Self::build(n, edges)
    }

    /// Create a cycle graph on n vertices (n edges, all weight 1.0).
    pub fn cycle(n: usize) -> Self {
        let n = n.min(MAX_DIM);
        if n < 2 {
            return Self::path(n);
        }
        let mut edges = Vec::with_capacity(n);
        for i in 0..n - 1 {
            edges.push(Edge {
                u: i,
                v: i + 1,
                weight: 1.0,
            });
        }
        edges.push(Edge {
            u: n - 1,
            v: 0,
            weight: 1.0,
        });
        Self::build(n, edges)
    }

    /// Create a complete graph Kn on n vertices.
    pub fn complete(n: usize) -> Self {
        let n = n.min(MAX_DIM);
        let m = n * n.saturating_sub(1) / 2;
        let mut edges = Vec::with_capacity(m);
        for i in 0..n {
            for j in (i + 1)..n {
                edges.push(Edge {
                    u: i,
                    v: j,
                    weight: 1.0,
                });
            }
        }
        Self::build(n, edges)
    }

    /// Create a tree from n-1 edges.
    pub fn tree(n: usize, tree_edges: &[Edge]) -> Result<Self, SheafError> {
        if tree_edges.len() != n.saturating_sub(1) {
            return Err(SheafError::Shape("a tree on n vertices has n-1 edges"));
        }
        let graph = Self::new(n, tree_edges.to_vec())?;
        // n-1 edges make a tree exactly when they never close a cycle.
        let mut root: Vec<usize> = (0..n).collect();
        for e in tree_edges {
            let find = |root: &[usize], mut x: usize| {
                while root[x] != x {
                    x = root[x];
                }
                x
            };
            let (a, b) = (find(&root, e.u), find(&root, e.v));
            if a == b {
                return Err(SheafError::Value("edges close a cycle"));
            }
            root[a] = b;
        }
        Ok(graph)
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Conservation sheaf
// ═══════════════════════════════════════════════════════════════════════

/// A conservation sheaf.
///
/// Assigns a stalk (vector space of conserved quantities) to each vertex
/// and a restriction map (flux operator) to each edge. The sheaf Laplacian
/// encodes conservation: flux in equals flux out at every vertex.
///
/// Each edge uses one restriction map at both of its ends, so this is a
/// weighted vector diffusion, not a general cellular sheaf.
#[derive(Clone)]
pub struct ConservationSheaf {
    pub stalk_dim: usize,
    pub graph: Graph,
    pub restrictions: Vec<DMatrix<f64>>,
    pub restrictions_t: Vec<DMatrix<f64>>,
    pub laplacian: DMatrix<f64>,
    pub is_static: bool,
}

impl ConservationSheaf {
    /// Construct a conservation sheaf with identity restriction maps.
    pub fn new(stalk_dim: usize, graph: &Graph) -> Result<Self, SheafError> {
        Self::check_size(stalk_dim, graph)?;
        let maps = vec![DMatrix::identity(stalk_dim, stalk_dim); graph.edges.len()];
        Self::with_restrictions(stalk_dim, graph, &maps)
    }

    fn check_size(stalk_dim: usize, graph: &Graph) -> Result<(), SheafError> {
        match graph.n.checked_mul(stalk_dim) {
            Some(total) if stalk_dim > 0 && total > 0 && total <= MAX_DIM => Ok(()),
            _ => Err(SheafError::Shape("vertices times stalk dimension")),
        }
    }

    /// Construct with custom restriction maps (deep copies them), one per
    /// edge, each with `stalk_dim` columns.
    pub fn with_restrictions(
        stalk_dim: usize,
        graph: &Graph,
        restrictions: &[DMatrix<f64>],
    ) -> Result<Self, SheafError> {
        Self::check_size(stalk_dim, graph)?;
        let total = graph.n * stalk_dim;
        let mut s = ConservationSheaf {
            stalk_dim,
            graph: graph.clone(),
            restrictions: restrictions.to_vec(),
            restrictions_t: restrictions.iter().map(|r| r.transpose()).collect(),
            laplacian: DMatrix::zeros(total, total),
            is_static: true,
        };
        s.build_laplacian()?;
        Ok(s)
    }

    /// Build/rebuild the sheaf Laplacian.
    ///
    /// Sheaf Laplacian: L = B^T W B
    /// where B is the coboundary (restriction map on oriented edges)
    /// and W is the edge weight diagonal.
    ///
    /// L_{vv} = sum_{e ~ v} w_e * R_e^T R_e   (diagonal block)
    /// L_{vu} = -w_e * R_e^T R_e               (off-diagonal, for edge v-u)
    pub fn build_laplacian(&mut self) -> Result<(), SheafError> {
        Self::check_size(self.stalk_dim, &self.graph)?;
        let d = self.stalk_dim;
        let n = self.graph.n;
        let m = self.graph.edges.len();
        if self.restrictions.len() != m {
            return Err(SheafError::Shape("one restriction per edge"));
        }
        for r in &self.restrictions {
            if r.ncols() != d {
                return Err(SheafError::Shape("restriction columns"));
            }
            if r.iter().any(|x| !x.is_finite()) {
                return Err(SheafError::Value("restriction is not finite"));
            }
        }
        for e in &self.graph.edges {
            if e.u >= n || e.v >= n || e.u == e.v {
                return Err(SheafError::Value("edge does not join two vertices"));
            }
            if !(e.weight >= 0.0 && e.weight.is_finite()) {
                return Err(SheafError::Value("edge weight"));
            }
        }
        self.restrictions_t = self.restrictions.iter().map(|r| r.transpose()).collect();
        self.laplacian = DMatrix::zeros(n * d, n * d);

        for (e_idx, edge) in self.graph.edges.iter().enumerate() {
            let u = edge.u;
            let v = edge.v;
            let w = edge.weight;

            let rtr = &self.restrictions_t[e_idx] * &self.restrictions[e_idx];

            for i in 0..d {
                for j in 0..d {
                    let val = w * rtr[(i, j)];
                    self.laplacian[(u * d + i, u * d + j)] += val;
                    self.laplacian[(v * d + i, v * d + j)] += val;
                    self.laplacian[(u * d + i, v * d + j)] -= val;
                    self.laplacian[(v * d + i, u * d + j)] -= val;
                }
            }
        }
        if self.laplacian.iter().any(|x| !x.is_finite()) {
            return Err(SheafError::Value("Laplacian overflows"));
        }
        Ok(())
    }

    /// Whether every component of `L q` at `vertex` is zero (within 1e-9).
    /// Wrong length, unknown vertex or NaN give `false`.
    pub fn verify_conservation_at_vertex(&self, quantities: &[f64], vertex: usize) -> bool {
        let d = self.stalk_dim;
        if quantities.len() != self.laplacian.ncols() || vertex >= self.graph.n {
            return false;
        }
        (0..d).all(|i| {
            let flux: f64 = quantities
                .iter()
                .enumerate()
                .map(|(j, &q)| self.laplacian[(vertex * d + i, j)] * q)
                .sum();
            flux.abs() < 1e-9
        })
    }

    /// Check that the flow from this state keeps the total of each stalk
    /// component (sum over v of (L q)_{v,c} is zero, up to rounding).
    ///
    /// With one restriction per edge this holds for every finite state, so it
    /// is a check of the arithmetic more than of the data.
    pub fn global_conservation_check(&self, quantities: &[f64]) -> bool {
        let d = self.stalk_dim;
        let n = self.graph.n;
        if quantities.len() != self.laplacian.ncols() || quantities.iter().any(|x| !x.is_finite()) {
            return false;
        }

        let q = nalgebra::DVector::from_column_slice(quantities);
        let lq = &self.laplacian * q;

        (0..d).all(|c| {
            let rate: f64 = (0..n).map(|v| lq[v * d + c]).sum();
            let scale: f64 = (0..n).map(|v| lq[v * d + c].abs()).sum();
            rate.abs() <= 1e-9 * scale.max(1.0)
        })
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Flow dynamics
// ═══════════════════════════════════════════════════════════════════════

/// State of the flow (heat equation) on a conservation sheaf.
#[derive(Clone, Debug)]
pub struct FlowState {
    pub stalk_dim: usize,
    pub n_vertices: usize,
    /// quantities[v * d + c] = value at vertex v, stalk component c
    pub quantities: Vec<f64>,
    pub dt: f64,
    pub time: f64,
}

impl FlowState {
    /// Create a new flow state (copies the initial quantities).
    pub fn new(stalk_dim: usize, n_vertices: usize, initial: &[f64], dt: f64) -> Self {
        FlowState {
            stalk_dim,
            n_vertices,
            quantities: initial.to_vec(),
            dt,
            time: 0.0,
        }
    }

    /// One step of sheaf heat equation: dq/dt = -L q
    /// Forward Euler: q_{t+1} = q_t - dt * L * q_t
    ///
    /// A step that would make the state larger is refused and changes nothing:
    /// a stable step on a Laplacian never does.
    pub fn step(&mut self, sheaf: &ConservationSheaf) -> Result<(), SheafError> {
        let lq = self.rate(sheaf)?;
        if !(self.dt > 0.0 && self.dt.is_finite()) {
            return Err(SheafError::Value("dt must be positive"));
        }
        let next: Vec<f64> = self
            .quantities
            .iter()
            .zip(lq.iter())
            .map(|(q, l)| q - self.dt * l)
            .collect();
        let norm = |v: &[f64]| v.iter().fold(0.0f64, |a, &x| a.hypot(x));
        let after = norm(&next);
        if !(after.is_finite() && after <= norm(&self.quantities) * (1.0 + 1e-12)) {
            return Err(SheafError::Unstable);
        }
        self.quantities = next;
        self.time += self.dt;
        Ok(())
    }

    /// `L q`, after checking that the state fits the sheaf.
    fn rate(&self, sheaf: &ConservationSheaf) -> Result<nalgebra::DVector<f64>, SheafError> {
        if self.n_vertices != sheaf.graph.n
            || self.stalk_dim != sheaf.stalk_dim
            || self.quantities.len() != sheaf.laplacian.ncols()
        {
            return Err(SheafError::Shape("state does not fit the sheaf"));
        }
        if self.quantities.iter().any(|x| !x.is_finite()) {
            return Err(SheafError::Value("state is not finite"));
        }
        Ok(&sheaf.laplacian * nalgebra::DVector::from_column_slice(&self.quantities))
    }

    /// Step until every component of `L q` is below `tol`, for at most
    /// `max_steps` steps. Returns `false` if that is not reached, including
    /// when a step is refused.
    pub fn converge(&mut self, sheaf: &ConservationSheaf, max_steps: usize, tol: f64) -> bool {
        for _step in 0..=max_steps {
            match self.rate(sheaf) {
                Ok(lq) if lq.iter().all(|x| x.abs() < tol) => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
            if self.step(sheaf).is_err() {
                return false;
            }
        }
        false
    }

    /// Shannon entropy of flow state (per-vertex average, normalized to [0,1]).
    pub fn entropy(&self) -> f64 {
        let n = self.n_vertices;
        let d = self.stalk_dim;
        // NaN: the state is not what it says it is.
        if n.checked_mul(d) != Some(self.quantities.len())
            || self.quantities.iter().any(|x| !x.is_finite())
        {
            return f64::NAN;
        }
        let mut total_entropy = 0.0;
        let mut valid_components = 0;

        for c in 0..d {
            let mut sum = 0.0;
            for v in 0..n {
                sum += self.quantities[v * d + c].abs();
            }
            if sum < 1e-15 {
                continue;
            }
            valid_components += 1;

            let mut entropy = 0.0;
            for v in 0..n {
                let p = self.quantities[v * d + c].abs() / sum;
                if p > 1e-15 {
                    entropy -= p * p.ln();
                }
            }
            if n > 1 {
                entropy /= (n as f64).ln();
            }
            total_entropy += entropy;
        }

        if valid_components > 0 {
            total_entropy / valid_components as f64
        } else {
            0.0
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════
// Eigenvalues (dense symmetric decomposition)
// ═══════════════════════════════════════════════════════════════════════

/// All eigenvalues of a finite symmetric matrix, smallest first.
fn sorted_eigenvalues(matrix: &DMatrix<f64>) -> Option<Vec<f64>> {
    let n = matrix.nrows();
    if n == 0 || n > MAX_DIM || matrix.ncols() != n {
        return None;
    }
    let scale = matrix.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    for i in 0..n {
        for j in 0..n {
            let (a, b) = (matrix[(i, j)], matrix[(j, i)]);
            if !(a.is_finite() && (a - b).abs() <= 1e-12 * scale) {
                return None;
            }
        }
    }
    let eig = nalgebra::SymmetricEigen::try_new(matrix.clone(), f64::EPSILON, 100 * n)?;
    let mut values: Vec<f64> = eig.eigenvalues.iter().copied().collect();
    values.sort_by(f64::total_cmp);
    Some(values)
}

/// The smallest non-zero eigenvalue of a positive semidefinite matrix.
///
/// Values within `tol` (at least 1e-10) of zero, relative to the largest, are
/// zero. Returns 0 if all are, and NaN if the matrix is not symmetric, finite
/// and positive semidefinite. `iterations` is not used.
pub fn eigenvalue_min(matrix: &DMatrix<f64>, _iterations: usize, tol: f64) -> f64 {
    let Some(values) = sorted_eigenvalues(matrix) else {
        return f64::NAN;
    };
    let largest = values.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let zero = tol.max(1e-10) * largest.max(1.0);
    if values[0] < -zero {
        return f64::NAN;
    }
    values.into_iter().find(|&x| x > zero).unwrap_or(0.0)
}

/// The `k` smallest eigenvalues, zeros and repeats included (fewer if the
/// matrix is smaller; empty if it is not finite and symmetric).
/// `iterations` and `tol` are not used.
pub fn eigenvalues_k_smallest(
    matrix: &DMatrix<f64>,
    k: usize,
    _iterations: usize,
    _tol: f64,
) -> Vec<f64> {
    let mut values = sorted_eigenvalues(matrix).unwrap_or_default();
    values.truncate(k);
    values
}

/// Compute the spectral gap (smallest non-zero eigenvalue) of the sheaf Laplacian.
pub fn spectral_gap(sheaf: &ConservationSheaf) -> f64 {
    eigenvalue_min(&sheaf.laplacian, 200, 1e-10)
}

// ═══════════════════════════════════════════════════════════════════════
// Transport between states
// ═══════════════════════════════════════════════════════════════════════

fn same_shape(a: &FlowState, b: &FlowState) -> bool {
    a.stalk_dim == b.stalk_dim
        && a.n_vertices == b.n_vertices
        && a.n_vertices.checked_mul(a.stalk_dim) == Some(a.quantities.len())
        && a.quantities.len() == b.quantities.len()
        && a.quantities
            .iter()
            .chain(&b.quantities)
            .all(|x| x.is_finite())
}

/// Euclidean distance between two flow states, or NaN if they do not match.
pub fn transport_cost(a: &FlowState, b: &FlowState) -> f64 {
    if !same_shape(a, b) {
        return f64::NAN;
    }
    a.quantities
        .iter()
        .zip(&b.quantities)
        .fold(0.0f64, |acc, (x, y)| acc.hypot(x - y))
}

/// Which vertex sends how much to which, as an n x n row-major matrix.
///
/// Surplus is matched to shortage in vertex order. No distances are taken
/// into account. Returns `None` for more than one component, states that do
/// not match, or different totals.
pub fn transport_plan(src: &FlowState, dst: &FlowState) -> Option<Vec<f64>> {
    let n = src.n_vertices;
    if !same_shape(src, dst) || src.stalk_dim != 1 || n > MAX_DIM {
        return None;
    }
    let mut surplus: Vec<f64> = src
        .quantities
        .iter()
        .zip(&dst.quantities)
        .map(|(s, d)| s - d)
        .collect();
    let net: f64 = surplus.iter().sum();
    let moved: f64 = surplus.iter().map(|x| x.abs()).sum();
    if !net.is_finite() || net.abs() > 1e-9 * moved.max(1.0) {
        return None;
    }
    let mut plan = vec![0.0; n * n];
    for i in 0..n {
        let mut remaining = surplus[i];
        for j in 0..n {
            if remaining <= 0.0 {
                break;
            }
            if surplus[j] >= 0.0 {
                continue;
            }
            let transfer = remaining.min(-surplus[j]);
            plan[i * n + j] = transfer;
            remaining -= transfer;
            surplus[j] += transfer;
        }
    }
    Some(plan)
}

/// The mean state: it minimizes the sum of squared distances to the targets.
/// `None` if there are no targets or they do not match.
pub fn barycenter_flow(targets: &[&FlowState]) -> Option<FlowState> {
    let first = targets.first()?;
    if !targets.iter().all(|t| same_shape(first, t)) {
        return None;
    }
    let k = targets.len() as f64;
    let mut avg = vec![0.0; first.quantities.len()];
    for t in targets {
        for (avg_i, &q_i) in avg.iter_mut().zip(t.quantities.iter()) {
            *avg_i += q_i / k;
        }
    }
    Some(FlowState::new(
        first.stalk_dim,
        first.n_vertices,
        &avg,
        first.dt,
    ))
}

// ═══════════════════════════════════════════════════════════════════════
// Theorem verification
// ═══════════════════════════════════════════════════════════════════════

/// Spectral evolution tracks the spectral gap and entropy during flow.
#[derive(Clone, Debug)]
pub struct SpectralEvolution {
    pub n_steps: usize,
    pub time_points: Vec<f64>,
    pub spectral_gaps: Vec<f64>,
    pub entropies: Vec<f64>,
    /// Every measured gap was finite and no lower than the one before, over
    /// all the steps asked for.
    pub theorem_holds: bool,
    pub violation_step: Option<usize>,
}

/// Index of the first gap that is not finite or is lower than the one before.
fn first_violation(gaps: &[f64]) -> Option<usize> {
    (0..gaps.len()).find(|&t| {
        let lower = t > 0 && gaps[t] < gaps[t - 1] - 1e-9 * gaps[t - 1].abs().max(1.0);
        !gaps[t].is_finite() || lower
    })
}

fn evolution(
    wanted: usize,
    time_points: Vec<f64>,
    spectral_gaps: Vec<f64>,
    entropies: Vec<f64>,
) -> SpectralEvolution {
    let violation_step = first_violation(&spectral_gaps);
    let complete = !spectral_gaps.is_empty() && spectral_gaps.len() == wanted;
    SpectralEvolution {
        n_steps: spectral_gaps.len(),
        theorem_holds: complete && violation_step.is_none(),
        violation_step,
        time_points,
        spectral_gaps,
        entropies,
    }
}

/// Run the flow and record the spectral gap and entropy at each step.
///
/// The sheaf does not change during this flow, so the gap is constant by
/// construction. The run stops early if a step is refused, or at `MAX_STEPS`.
pub fn track_spectral_gap(
    sheaf: &ConservationSheaf,
    initial: &FlowState,
    n_steps: usize,
) -> SpectralEvolution {
    let mut fs = initial.clone();
    let gap = spectral_gap(sheaf);
    let (mut times, mut gaps, mut entropies) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n_steps.min(MAX_STEPS) {
        times.push(fs.time);
        gaps.push(gap);
        entropies.push(fs.entropy());
        if fs.step(sheaf).is_err() {
            break;
        }
    }
    evolution(n_steps, times, gaps, entropies)
}

/// Track spectral gap for an evolving sheaf (EXPERIMENTAL — not a proven
/// theorem). The template's restrictions are scaled by 1 + 0.1 times the root
/// mean square of the state at each step.
pub fn track_spectral_gap_evolving(
    sheaf_template: &ConservationSheaf,
    initial: &FlowState,
    n_steps: usize,
) -> SpectralEvolution {
    let mut fs = initial.clone();
    let mut s = sheaf_template.clone();
    s.is_static = false;
    let (mut times, mut gaps, mut entropies) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n_steps.min(MAX_STEPS) {
        let total = fs.quantities.len().max(1);
        let energy: f64 =
            fs.quantities.iter().map(|x| x * x).sum::<f64>().sqrt() / (total as f64).sqrt();
        let scale = 1.0 + 0.1 * energy;
        s.restrictions = sheaf_template
            .restrictions
            .iter()
            .map(|r| r * scale)
            .collect();
        if s.build_laplacian().is_err() {
            break;
        }
        times.push(fs.time);
        gaps.push(spectral_gap(&s));
        entropies.push(fs.entropy());
        if fs.step(&s).is_err() {
            break;
        }
    }
    evolution(n_steps, times, gaps, entropies)
}

/// Whether the recorded gaps are all there, finite and non-decreasing.
pub fn verify_non_decreasing_gap(ev: &SpectralEvolution) -> bool {
    !ev.spectral_gaps.is_empty()
        && ev.spectral_gaps.len() == ev.n_steps
        && ev.theorem_holds
        && first_violation(&ev.spectral_gaps).is_none()
}

/// The first recorded time at which the normalized entropy passes 0.99, or
/// NaN if it never does.
pub fn compute_critical_time(ev: &SpectralEvolution) -> f64 {
    ev.entropies
        .iter()
        .zip(&ev.time_points)
        .find(|(&e, _)| e > 0.99)
        .map_or(f64::NAN, |(_, &t)| t)
}

#[cfg(test)]
mod tests {
    use super::*;

    // ── Graph construction tests ──

    #[test]
    fn test_graph_path() {
        let g = Graph::path(5);
        assert_eq!(g.n, 5);
        assert_eq!(g.edges.len(), 4);
    }

    #[test]
    fn test_graph_cycle() {
        let g = Graph::cycle(4);
        assert_eq!(g.n, 4);
        assert_eq!(g.edges.len(), 4);
    }

    #[test]
    fn test_graph_complete() {
        let g = Graph::complete(4);
        assert_eq!(g.n, 4);
        assert_eq!(g.edges.len(), 6);
    }

    #[test]
    fn test_graph_tree() {
        let edges = vec![
            Edge {
                u: 0,
                v: 1,
                weight: 1.0,
            },
            Edge {
                u: 0,
                v: 2,
                weight: 1.0,
            },
            Edge {
                u: 0,
                v: 3,
                weight: 1.0,
            },
            Edge {
                u: 1,
                v: 4,
                weight: 1.0,
            },
        ];
        let g = Graph::tree(5, &edges).unwrap();
        assert_eq!(g.n, 5);
        assert_eq!(g.edges.len(), 4);
    }

    #[test]
    fn test_graph_single_vertex() {
        let g = Graph::path(1);
        assert_eq!(g.n, 1);
        assert_eq!(g.edges.len(), 0);
    }

    // ── Conservation sheaf tests ──

    #[test]
    fn test_sheaf_create() {
        let g = Graph::path(3);
        let s = ConservationSheaf::new(2, &g).unwrap();
        assert_eq!(s.stalk_dim, 2);
        assert_eq!(s.laplacian.nrows(), 6);
        assert_eq!(s.laplacian.ncols(), 6);
    }

    #[test]
    fn test_sheaf_laplacian_structure() {
        let g = Graph::path(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let l = &s.laplacian;
        assert!((l[(0, 0)] - 1.0).abs() < 1e-12);
        assert!((l[(0, 1)] + 1.0).abs() < 1e-12);
        assert!((l[(1, 1)] - 2.0).abs() < 1e-12);
        assert!((l[(2, 2)] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_sheaf_global_conservation() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 2.0, 3.0, 4.0];
        assert!(s.global_conservation_check(&q));
    }

    #[test]
    fn test_global_conservation_check_uses_supplied_state() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(2, &g).unwrap();
        let mut q = vec![0.0; 8];
        q[0] = 1.5;
        q[2] = -0.5;
        q[5] = 3.0;
        q[7] = 2.0;
        assert!(s.global_conservation_check(&q), "valid conservative state");
        // The check must validate the supplied state, not ignore it.
        assert!(
            !s.global_conservation_check(&[1.0, 2.0]),
            "wrong length rejected"
        );
    }

    #[test]
    fn test_global_conservation_with_scaled_restrictions() {
        let g = Graph::path(3);
        let restrictions: Vec<DMatrix<f64>> = (0..g.edges.len())
            .map(|_| DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![2.0, 0.5])))
            .collect();
        let s = ConservationSheaf::with_restrictions(2, &g, &restrictions).unwrap();
        let q = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(
            s.global_conservation_check(&q),
            "total preserved per component"
        );
    }

    #[test]
    fn test_sheaf_vertex_conservation() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 1.0, 1.0, 1.0];
        assert!(s.verify_conservation_at_vertex(&q, 0));
        assert!(s.verify_conservation_at_vertex(&q, 2));
    }

    #[test]
    fn test_sheaf_kernel_constant() {
        let g = Graph::cycle(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let ones = vec![1.0; 5];
        let x = nalgebra::DVector::from_column_slice(&ones);
        let lx = &s.laplacian * x;
        let norm: f64 = lx.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(norm < 1e-10, "constant in kernel");
    }

    // ── Flow dynamics tests ──

    #[test]
    fn test_flow_create() {
        let q = vec![1.0, 2.0, 3.0];
        let fs = FlowState::new(1, 3, &q, 0.01);
        assert_eq!(fs.n_vertices, 3);
        assert_eq!(fs.stalk_dim, 1);
        assert!((fs.quantities[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn test_flow_step_diffusion() {
        let g = Graph::path(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0, 3.0, 0.0];
        let mut fs = FlowState::new(1, 3, &q, 0.01);
        let mid_before = fs.quantities[1];
        fs.step(&s).unwrap();
        assert!(fs.quantities[1] < mid_before, "middle decreased");
        assert!(fs.quantities[0] > 0.0, "left increased");
        assert!(fs.quantities[2] > 0.0, "right increased");
    }

    #[test]
    fn test_flow_converges() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0, 0.0, 4.0, 0.0];
        let mut fs = FlowState::new(1, 4, &q, 0.05);
        let converged = fs.converge(&s, 5000, 1e-8);
        assert!(converged, "flow converged");
        assert!((fs.quantities[0] - 1.0).abs() < 0.01);
        assert!((fs.quantities[3] - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_flow_entropy_increases() {
        let g = Graph::path(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![5.0, 0.0, 0.0, 0.0, 0.0];
        let mut fs = FlowState::new(1, 5, &q, 0.01);
        let e0 = fs.entropy();
        for _ in 0..100 {
            fs.step(&s).unwrap();
        }
        let e1 = fs.entropy();
        assert!(e1 > e0 - 1e-10, "entropy increased");
    }

    #[test]
    fn test_flow_total_preserved() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 2.0, 3.0, 4.0];
        let mut fs = FlowState::new(1, 4, &q, 0.05);
        let total_before: f64 = fs.quantities.iter().sum();
        for _ in 0..50 {
            fs.step(&s).unwrap();
        }
        let total_after: f64 = fs.quantities.iter().sum();
        assert!((total_before - total_after).abs() < 0.01, "total preserved");
    }

    // ── Spectral gap tests ──

    #[test]
    fn test_spectral_gap_path() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let gap = spectral_gap(&s);
        assert!(gap > 0.0, "gap positive");
        assert!((gap - 0.5858).abs() < 0.02, "path(4) gap approx 0.586");
    }

    #[test]
    fn test_spectral_gap_cycle() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let gap = spectral_gap(&s);
        assert!(gap > 0.0, "gap positive");
        assert!((gap - 2.0).abs() < 0.05, "cycle(4) gap approx 2.0");
    }

    #[test]
    fn test_spectral_gap_complete() {
        let g = Graph::complete(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let gap = spectral_gap(&s);
        assert!(gap > 0.0, "gap positive");
        assert!((gap - 4.0).abs() < 0.05, "K4 gap approx 4.0");
    }

    #[test]
    fn test_spectral_gap_positive() {
        let g = Graph::cycle(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let gap = spectral_gap(&s);
        assert!(gap > 1e-6, "positive for connected");
    }

    // ── Transport tests ──

    #[test]
    fn test_transport_cost_identity() {
        let q = vec![1.0, 2.0, 3.0];
        let a = FlowState::new(1, 3, &q, 0.01);
        let b = FlowState::new(1, 3, &q, 0.01);
        let cost = transport_cost(&a, &b);
        assert!(cost.abs() < 1e-12, "zero cost for identical");
    }

    #[test]
    fn test_transport_cost_symmetric() {
        let q1 = vec![1.0, 0.0, 0.0];
        let q2 = vec![0.0, 0.0, 1.0];
        let a = FlowState::new(1, 3, &q1, 0.01);
        let b = FlowState::new(1, 3, &q2, 0.01);
        let c1 = transport_cost(&a, &b);
        let c2 = transport_cost(&b, &a);
        assert!((c1 - c2).abs() < 1e-12, "symmetric");
    }

    #[test]
    fn test_transport_plan() {
        let q1 = vec![2.0, 0.0];
        let q2 = vec![0.0, 2.0];
        let a = FlowState::new(1, 2, &q1, 0.01);
        let b = FlowState::new(1, 2, &q2, 0.01);
        let plan = transport_plan(&a, &b).unwrap();
        assert!(plan[1] > 0.0, "transport from 0 to 1");
    }

    #[test]
    fn test_barycenter() {
        let q1 = vec![1.0, 0.0];
        let q2 = vec![0.0, 1.0];
        let a = FlowState::new(1, 2, &q1, 0.01);
        let b = FlowState::new(1, 2, &q2, 0.01);
        let bc = barycenter_flow(&[&a, &b]).unwrap();
        assert!((bc.quantities[0] - 0.5).abs() < 1e-12);
        assert!((bc.quantities[1] - 0.5).abs() < 1e-12);
    }

    // ── THE THEOREM — Non-decreasing spectral gap ──

    #[test]
    fn test_theorem_path() {
        let g = Graph::path(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![5.0, 0.0, 0.0, 0.0, 0.0];
        let fs = FlowState::new(1, 5, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS on path(5)");
    }

    #[test]
    fn test_theorem_cycle() {
        let g = Graph::cycle(6);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![3.0, 0.0, 0.0, 1.0, 0.0, 2.0];
        let fs = FlowState::new(1, 6, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS on cycle(6)");
    }

    #[test]
    fn test_theorem_tree() {
        let edges = vec![
            Edge {
                u: 0,
                v: 1,
                weight: 1.0,
            },
            Edge {
                u: 0,
                v: 2,
                weight: 1.0,
            },
            Edge {
                u: 0,
                v: 3,
                weight: 1.0,
            },
            Edge {
                u: 1,
                v: 4,
                weight: 1.0,
            },
            Edge {
                u: 1,
                v: 5,
                weight: 1.0,
            },
        ];
        let g = Graph::tree(6, &edges).unwrap();
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0, 2.0, 0.0, 0.0, 1.0, 3.0];
        let fs = FlowState::new(1, 6, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS on tree");
    }

    #[test]
    fn test_theorem_complete() {
        let g = Graph::complete(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![4.0, 0.0, 0.0, 0.0, 1.0];
        let fs = FlowState::new(1, 5, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS on K5");
    }

    #[test]
    fn test_theorem_multidim() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(2, &g).unwrap();
        let q = vec![1.0, 0.5, 0.0, 0.0, 2.0, 0.3, 0.0, 0.0];
        let fs = FlowState::new(2, 4, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS multidim");
    }

    #[test]
    fn test_theorem_chain_multidim() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(3, &g).unwrap();
        let mut q = vec![0.0; 4 * 3];
        q[0] = 1.0;
        q[1] = 0.5;
        q[4] = 2.0;
        let fs = FlowState::new(3, 4, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(
            verify_non_decreasing_gap(&ev),
            "THEOREM HOLDS on path(4) stalk_dim=3"
        );
    }

    // ── Critical time tests ──

    #[test]
    fn test_critical_time() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0, 0.0, 4.0, 0.0];
        let fs = FlowState::new(1, 4, &q, 0.05);
        let ev = track_spectral_gap(&s, &fs, 200);
        let tc = compute_critical_time(&ev);
        assert!(tc >= 0.0, "critical time non-negative");
    }

    // ── Edge cases ──

    #[test]
    fn test_single_vertex() {
        let g = Graph::path(1);
        let s = ConservationSheaf::new(1, &g).unwrap();
        assert!(
            (s.laplacian[(0, 0)]).abs() < 1e-12,
            "L is zero for single vertex"
        );

        let q = vec![5.0];
        let mut fs = FlowState::new(1, 1, &q, 0.01);
        fs.step(&s).unwrap();
        assert!((fs.quantities[0] - 5.0).abs() < 1e-12, "unchanged");

        let ev = track_spectral_gap(&s, &fs, 10);
        assert!(verify_non_decreasing_gap(&ev));
    }

    #[test]
    fn test_two_vertices() {
        let g = Graph::path(2);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 0.0];
        let mut fs = FlowState::new(1, 2, &q, 0.01);
        for _ in 0..200 {
            fs.step(&s).unwrap();
        }
        assert!((fs.quantities[0] - 0.5).abs() < 0.05);
        assert!((fs.quantities[1] - 0.5).abs() < 0.05);

        let ev = track_spectral_gap(&s, &fs, 10);
        assert!(verify_non_decreasing_gap(&ev));
    }

    #[test]
    fn test_uniform_initial() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0; 4];
        let mut fs = FlowState::new(1, 4, &q, 0.01);
        for _ in 0..10 {
            fs.step(&s).unwrap();
        }
        for i in 0..4 {
            assert!(
                (fs.quantities[i] - 1.0).abs() < 0.01,
                "uniform stays uniform"
            );
        }
    }

    #[test]
    fn test_laplacian_psd() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let x = vec![1.0, -2.0, 3.0, -1.0];
        let xv = nalgebra::DVector::from_column_slice(&x);
        let lx = &s.laplacian * xv;
        let xtlx: f64 = x.iter().zip(lx.iter()).map(|(&xi, &lxi)| xi * lxi).sum();
        assert!(xtlx >= -1e-10, "PSD");
    }

    #[test]
    fn test_zero_vector_steady() {
        let g = Graph::path(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0; 3];
        let mut fs = FlowState::new(1, 3, &q, 0.01);
        for _ in 0..10 {
            fs.step(&s).unwrap();
        }
        for i in 0..3 {
            assert!(fs.quantities[i].abs() < 1e-12, "zero stays zero");
        }
    }

    #[test]
    fn test_entropy_bounds() {
        let uniform = vec![1.0; 4];
        let fu = FlowState::new(1, 4, &uniform, 0.01);
        assert!(fu.entropy() > 0.99, "uniform entropy near 1");

        let conc = vec![4.0, 0.0, 0.0, 0.0];
        let fc = FlowState::new(1, 4, &conc, 0.01);
        assert!(fc.entropy() < 0.5, "concentrated entropy < 0.5");

        assert!(fu.entropy() > fc.entropy(), "uniform > concentrated");
    }

    #[test]
    fn test_multidim_entropy() {
        // stalk_dim=2, two vertices
        let q = vec![1.0, 0.0, 0.0, 1.0];
        let fs = FlowState::new(2, 2, &q, 0.01);
        let e = fs.entropy();
        assert!((0.0..=1.0).contains(&e), "entropy in [0,1]");
    }

    #[test]
    fn test_flow_converge_false_for_unstable() {
        // Large dt should cause oscillation, not convergence
        let g = Graph::path(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 0.0, 0.0];
        let mut fs = FlowState::new(1, 3, &q, 1.0); // dt too large
        let converged = fs.converge(&s, 100, 1e-6);
        assert!(!converged, "large dt should not converge");
    }

    #[test]
    fn test_eigenvalues_k_smallest() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let eigs = eigenvalues_k_smallest(&s.laplacian, 3, 200, 1e-10);
        assert_eq!(eigs.len(), 3);
        assert!(eigs[0].abs() < 1e-6, "lambda_0 approx 0");
        assert!(eigs[1] > 0.5, "lambda_1 positive");
        assert!(eigs[2] >= eigs[1], "lambda_2 >= lambda_1");
    }

    // ── Deep copy / double-free safety test ──

    #[test]
    fn test_deep_copy_safety() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        // The sheaf deep-copied the graph, so dropping g should not affect s
        drop(g);
        assert_eq!(s.graph.n, 4);
        assert!((s.laplacian[(0, 0)] - 1.0).abs() < 1e-12);
        // s is dropped at end of scope — should not double-free
    }

    // ── Evolving sheaf — EXPERIMENTAL ──

    #[test]
    fn test_evolving_sheaf_tracks() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![3.0, 0.0, 1.0, 0.0];
        let fs = FlowState::new(1, 4, &q, 0.01);
        let ev = track_spectral_gap_evolving(&s, &fs, 50);
        assert_eq!(ev.n_steps, 50);
        // We do NOT assert theorem_holds — it's an open question
    }

    // ── Additional edge cases ──

    #[test]
    fn test_empty_flow_barycenter_single() {
        let q = vec![2.0, 3.0];
        let a = FlowState::new(1, 2, &q, 0.01);
        let bc = barycenter_flow(&[&a]).unwrap();
        assert!((bc.quantities[0] - 2.0).abs() < 1e-12);
        assert!((bc.quantities[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_flow_identity_restriction_laplacian_topology() {
        // For stalk_dim=1, the sheaf Laplacian = graph Laplacian
        // Check on a simple cycle(3)
        let g = Graph::cycle(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        // Cycle(3) Laplacian has eigenvalues 0, 3, 3
        let gap = spectral_gap(&s);
        assert!((gap - 3.0).abs() < 0.05, "cycle(3) gap approx 3.0");
    }

    #[test]
    fn test_with_restrictions_non_identity() {
        // Create a sheaf with scaled identity restrictions
        let g = Graph::path(3);
        let restrictions: Vec<DMatrix<f64>> = (0..g.edges.len())
            .map(|_| DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![2.0])))
            .collect();
        let s = ConservationSheaf::with_restrictions(1, &g, &restrictions).unwrap();
        // With scaled restrictions, Laplacian blocks get scaled by 4 (R^T R = 4)
        assert!(
            (s.laplacian[(0, 0)] - 4.0).abs() < 1e-12,
            "scaled L[0][0]=4"
        );
    }

    #[test]
    fn test_flow_entropy_stalk_dim_2_cycle() {
        let g = Graph::cycle(3);
        let s = ConservationSheaf::new(2, &g).unwrap();
        let mut q = vec![0.0; 6];
        q[0] = 1.0;
        q[1] = 2.0;
        q[3] = 3.0;
        q[5] = 4.0;
        let mut fs = FlowState::new(2, 3, &q, 0.01);
        let e0 = fs.entropy();
        for _ in 0..50 {
            fs.step(&s).unwrap();
        }
        let e1 = fs.entropy();
        assert!(e1 >= e0 - 1e-10, "entropy non-decreasing");
    }

    #[test]
    fn test_transport_plan_multidim() {
        let q1 = vec![1.0, 2.0, 3.0, 4.0];
        let q2 = vec![2.0, 1.0, 4.0, 3.0];
        let a = FlowState::new(2, 2, &q1, 0.01);
        let b = FlowState::new(2, 2, &q2, 0.01);
        // There is no plan between vector-valued states.
        assert!(transport_plan(&a, &b).is_none());
    }

    #[test]
    fn test_theorem_path_zero_initial() {
        let g = Graph::path(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![0.0; 5];
        let fs = FlowState::new(1, 5, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 50);
        assert!(
            verify_non_decreasing_gap(&ev),
            "THEOREM HOLDS on zero initial"
        );
    }

    #[test]
    fn test_flow_multidim_conservation() {
        let g = Graph::cycle(4);
        let s = ConservationSheaf::new(2, &g).unwrap();
        let mut q = vec![0.0; 8];
        q[0] = 1.0;
        q[3] = 2.0;
        q[4] = 3.0;
        q[7] = 4.0;
        let mut fs = FlowState::new(2, 4, &q, 0.01);
        let total_before: f64 = fs.quantities.iter().sum();
        for _ in 0..100 {
            fs.step(&s).unwrap();
        }
        let total_after: f64 = fs.quantities.iter().sum();
        assert!(
            (total_before - total_after).abs() < 0.01,
            "total preserved for multidimensional flow"
        );
    }

    #[test]
    fn test_deep_copy_on_with_restrictions() {
        let g = Graph::path(3);
        let restrictions = vec![
            DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![2.0])),
            DMatrix::from_diagonal(&nalgebra::DVector::from_vec(vec![3.0])),
        ];
        let s = ConservationSheaf::with_restrictions(1, &g, &restrictions).unwrap();
        // Original g can be dropped safely
        drop(g);
        assert_eq!(s.graph.n, 3);
        // Custom restrictions should have been copied
        assert!((s.restrictions[0][(0, 0)] - 2.0).abs() < 1e-12);
        assert!((s.restrictions[1][(0, 0)] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_flow_time_accumulates() {
        let g = Graph::path(3);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![1.0, 0.0, 0.0];
        let mut fs = FlowState::new(1, 3, &q, 0.1);
        for _ in 0..10 {
            fs.step(&s).unwrap();
        }
        assert!(
            (fs.time - 1.0).abs() < 1e-12,
            "time = 1.0 after 10 steps at dt=0.1"
        );
    }

    #[test]
    fn test_adjacency_structure() {
        let g = Graph::cycle(4);
        // Each vertex in cycle(4) has 2 incident edges
        for v in 0..4 {
            assert_eq!(g.adj[v].len(), 2, "vertex {} has 2 incident edges", v);
        }
    }

    #[test]
    fn test_laplacian_symmetric() {
        let g = Graph::path(5);
        let s = ConservationSheaf::new(2, &g).unwrap();
        for i in 0..10 {
            for j in 0..10 {
                assert!(
                    (s.laplacian[(i, j)] - s.laplacian[(j, i)]).abs() < 1e-12,
                    "L symmetric at ({},{})",
                    i,
                    j
                );
            }
        }
    }

    #[test]
    fn test_laplacian_row_sums_zero() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(1, &g).unwrap();
        for i in 0..4 {
            let row_sum: f64 = (0..4).map(|j| s.laplacian[(i, j)]).sum();
            assert!(row_sum.abs() < 1e-12, "row {} sums to zero", i);
        }
    }

    #[test]
    fn test_laplacian_diagonal_nonnegative() {
        let g = Graph::path(4);
        let s = ConservationSheaf::new(2, &g).unwrap();
        for i in 0..8 {
            assert!(
                s.laplacian[(i, i)] >= -1e-12,
                "diagonal entry {} non-negative",
                i
            );
        }
    }

    #[test]
    fn test_small_path_spectrum() {
        let g = Graph::path(2);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let gap = spectral_gap(&s);
        assert!((gap - 2.0).abs() < 0.05, "path(2) gap = 2");
    }

    #[test]
    fn test_flow_preserves_even_for_nonuniform() {
        let g = Graph::cycle(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![10.0, -2.0, 3.0, 0.0, 1.0];
        let mut fs = FlowState::new(1, 5, &q, 0.01);
        let total_before: f64 = fs.quantities.iter().sum();
        for _ in 0..200 {
            fs.step(&s).unwrap();
        }
        let total_after: f64 = fs.quantities.iter().sum();
        assert!(
            (total_before - total_after).abs() < 0.01,
            "total preserved (includes negative)"
        );
    }

    #[test]
    fn test_theorem_cycle_8() {
        let g = Graph::cycle(8);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let q = vec![4.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0];
        let fs = FlowState::new(1, 8, &q, 0.01);
        let ev = track_spectral_gap(&s, &fs, 100);
        assert!(verify_non_decreasing_gap(&ev), "THEOREM HOLDS on cycle(8)");
    }

    #[test]
    fn test_spectral_gap_via_k_smallest() {
        // Verify that eigenvalues_k_smallest returns consistent results
        let g = Graph::cycle(5);
        let s = ConservationSheaf::new(1, &g).unwrap();
        let eigs = eigenvalues_k_smallest(&s.laplacian, 3, 200, 1e-10);
        let gap_direct = spectral_gap(&s);
        assert!(
            (eigs[1] - gap_direct).abs() < 1e-6,
            "k_smallest matches direct"
        );
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
