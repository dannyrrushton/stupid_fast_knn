//! Comparing two KNN results.
//!
//! The CPU sums squares in a different order than the GPU (which uses FMA), so
//! distances can differ in the last bits and near-ties can swap neighbours.
//! We therefore check (1) the sorted distance lists agree within a relative
//! tolerance and (2) index recall, i.e. how many reference neighbours appear.

use crate::cpu::KnnResult;

#[derive(Debug)]
pub struct Report {
    pub queries: usize,
    /// Fraction of reference neighbour indices also found by the candidate.
    pub recall: f64,
    /// Largest |a - b| / max(|a|, 1e-12) over all distance pairs.
    pub max_rel_dist_err: f64,
    /// Queries where some distance pair is outside tolerance.
    pub bad_queries: usize,
}

impl Report {
    pub fn ok(&self) -> bool {
        self.bad_queries == 0 && self.recall >= 0.999
    }
}

pub fn compare(reference: &KnnResult, candidate: &KnnResult, rel_tol: f32) -> Report {
    assert_eq!(reference.k, candidate.k);
    assert_eq!(reference.idx.len(), candidate.idx.len());
    let k = reference.k;
    let queries = reference.idx.len() / k;
    let (mut hits, mut bad, mut max_rel) = (0usize, 0usize, 0f64);

    for q in 0..queries {
        let r = q * k..(q + 1) * k;
        let (ri, ci) = (&reference.idx[r.clone()], &candidate.idx[r.clone()]);
        let (rd, cd) = (&reference.dist[r.clone()], &candidate.dist[r]);
        hits += ri.iter().filter(|i| ci.contains(i)).count();
        let mut query_bad = false;
        for (a, b) in rd.iter().zip(cd) {
            let err = (a - b).abs() as f64 / (a.abs() as f64).max(1e-12);
            max_rel = max_rel.max(err);
            if (a - b).abs() > rel_tol * a.abs().max(1e-6) {
                query_bad = true;
            }
        }
        bad += query_bad as usize;
    }
    Report {
        queries,
        recall: hits as f64 / (queries * k) as f64,
        max_rel_dist_err: max_rel,
        bad_queries: bad,
    }
}
