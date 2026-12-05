//! CPU baselines.
//!
//! Both baselines are exact brute force with squared L2 distance and use the
//! same tie rule as the GPU kernel: a candidate only enters the top-k if it is
//! *strictly* closer than the current worst, and equal distances keep the
//! earlier (lower) point index first.

use rayon::prelude::*;

/// A fixed-size, sorted (ascending) top-k list. `D` and `K` are compile-time
/// constants so the compiler can fully unroll the distance and insertion loops.
#[derive(Clone, Copy)]
struct TopK<const K: usize> {
    dist: [f32; K],
    idx: [u32; K],
}

impl<const K: usize> TopK<K> {
    #[inline(always)]
    fn new() -> Self {
        Self {
            dist: [f32::INFINITY; K],
            idx: [u32::MAX; K],
        }
    }

    #[inline(always)]
    fn worst(&self) -> f32 {
        self.dist[K - 1]
    }

    /// Insert a candidate that is already known to beat `worst()`.
    #[inline(always)]
    fn insert(&mut self, d: f32, i: u32) {
        let mut j = K - 1;
        while j > 0 && self.dist[j - 1] > d {
            self.dist[j] = self.dist[j - 1];
            self.idx[j] = self.idx[j - 1];
            j -= 1;
        }
        self.dist[j] = d;
        self.idx[j] = i;
    }
}

#[inline(always)]
fn sq_l2<const D: usize>(a: &[f32; D], b: &[f32; D]) -> f32 {
    // Eight independent accumulators so LLVM can keep the work in SIMD lanes
    // instead of one serial add chain.
    let mut lanes = [0.0f32; 8];
    let mut j = 0;
    while j + 8 <= D {
        for l in 0..8 {
            let t = a[j + l] - b[j + l];
            lanes[l] += t * t;
        }
        j += 8;
    }
    let mut tail = 0.0f32;
    while j < D {
        let t = a[j] - b[j];
        tail += t * t;
        j += 1;
    }
    let s = ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5]))
        + ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    s + tail
}

fn as_rows<const D: usize>(flat: &[f32]) -> &[[f32; D]] {
    assert_eq!(flat.len() % D, 0, "length is not a multiple of D");
    // SAFETY: [f32; D] has the same layout and alignment as D consecutive f32s.
    unsafe { std::slice::from_raw_parts(flat.as_ptr() as *const [f32; D], flat.len() / D) }
}

/// Output of a KNN run: row-major `n_queries x k` arrays, nearest first.
#[derive(Clone, Debug, PartialEq)]
pub struct KnnResult {
    pub k: usize,
    pub idx: Vec<u32>,
    pub dist: Vec<f32>,
}

/// Single-threaded, textbook brute force. The "obviously correct" reference.
pub fn knn_naive(points: &[f32], queries: &[f32], d: usize, k: usize) -> KnnResult {
    let n = points.len() / d;
    let q = queries.len() / d;
    let mut idx = vec![u32::MAX; q * k];
    let mut dist = vec![f32::INFINITY; q * k];
    for qi in 0..q {
        let qv = &queries[qi * d..(qi + 1) * d];
        let bd = &mut dist[qi * k..(qi + 1) * k];
        let bi = &mut idx[qi * k..(qi + 1) * k];
        for pi in 0..n {
            let pv = &points[pi * d..(pi + 1) * d];
            let dd: f32 = pv.iter().zip(qv).map(|(a, b)| (a - b) * (a - b)).sum();
            if dd < bd[k - 1] {
                let mut j = k - 1;
                while j > 0 && bd[j - 1] > dd {
                    bd[j] = bd[j - 1];
                    bi[j] = bi[j - 1];
                    j -= 1;
                }
                bd[j] = dd;
                bi[j] = pi as u32;
            }
        }
    }
    KnnResult { k, idx, dist }
}

/// Queries handled together by one rayon task. They share each tile of points
/// while it is hot in L1/L2.
const QUERY_BLOCK: usize = 32;
/// Bytes of points per tile (~ a comfortable fraction of L2).
const TILE_BYTES: usize = 192 * 1024;

/// Multithreaded, cache-blocked brute force, monomorphised on `D` and `K`.
pub fn knn_rayon<const D: usize, const K: usize>(points: &[f32], queries: &[f32]) -> KnnResult {
    let pts = as_rows::<D>(points);
    let qs = as_rows::<D>(queries);
    let tile = (TILE_BYTES / (D * 4)).max(64);

    let mut idx = vec![u32::MAX; qs.len() * K];
    let mut dist = vec![f32::INFINITY; qs.len() * K];

    idx.par_chunks_mut(QUERY_BLOCK * K)
        .zip(dist.par_chunks_mut(QUERY_BLOCK * K))
        .zip(qs.par_chunks(QUERY_BLOCK))
        .for_each(|((out_i, out_d), qblock)| {
            let mut best = [TopK::<K>::new(); QUERY_BLOCK];
            for (t, ptile) in pts.chunks(tile).enumerate() {
                let base = (t * tile) as u32;
                for (qv, b) in qblock.iter().zip(best.iter_mut()) {
                    let mut worst = b.worst();
                    for (j, pv) in ptile.iter().enumerate() {
                        let dd = sq_l2::<D>(pv, qv);
                        if dd < worst {
                            b.insert(dd, base + j as u32);
                            worst = b.worst();
                        }
                    }
                }
            }
            for (qi, b) in best.iter().take(qblock.len()).enumerate() {
                out_i[qi * K..(qi + 1) * K].copy_from_slice(&b.idx);
                out_d[qi * K..(qi + 1) * K].copy_from_slice(&b.dist);
            }
        });

    KnnResult { k: K, idx, dist }
}

/// The `(D, K)` pairs the CPU fast path is compiled for. The GPU path accepts
/// any `D` and `K` because it generates its kernel at run time.
pub const SUPPORTED: &[(usize, usize)] = &[
    (3, 8),
    (3, 16),
    (8, 8),
    (8, 16),
    (8, 32),
    (16, 1),
    (16, 8),
    (16, 16),
    (16, 32),
    (32, 8),
    (32, 16),
    (32, 32),
    (64, 8),
    (64, 16),
    (128, 8),
    (128, 16),
];

/// Run-time dispatch to the monomorphised CPU path. Returns `None` for an
/// unsupported `(d, k)` (add it to `SUPPORTED` and the match below).
pub fn knn_cpu(points: &[f32], queries: &[f32], d: usize, k: usize) -> Option<KnnResult> {
    macro_rules! go {
        ($(($d:literal, $k:literal)),*) => {
            match (d, k) {
                $(($d, $k) => Some(knn_rayon::<$d, $k>(points, queries)),)*
                _ => None,
            }
        };
    }
    go!(
        (3, 8),
        (3, 16),
        (8, 8),
        (8, 16),
        (8, 32),
        (16, 1),
        (16, 8),
        (16, 16),
        (16, 32),
        (32, 8),
        (32, 16),
        (32, 32),
        (64, 8),
        (64, 16),
        (128, 8),
        (128, 16)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::random_points;

    #[test]
    fn rayon_matches_naive() {
        for &(d, k) in SUPPORTED {
            // n not a multiple of the tile or query block, to hit the tails.
            let pts = random_points(5_003, d, 11);
            let qs = random_points(77, d, 12);
            let a = knn_naive(&pts, &qs, d, k);
            let b = knn_cpu(&pts, &qs, d, k).unwrap();
            let rep = crate::check::compare(&a, &b, 1e-4);
            assert!(rep.ok(), "d={d} k={k}: {rep:?}");
        }
    }

    #[test]
    fn exact_ties_keep_lowest_index() {
        // Duplicate every point: each neighbour must appear as (i, i + n).
        let d = 8;
        let base = random_points(100, d, 3);
        let pts = [base.clone(), base].concat();
        let qs = random_points(5, d, 4);
        let r = knn_cpu(&pts, &qs, d, 8).unwrap();
        let naive = knn_naive(&pts, &qs, d, 8);
        assert_eq!(r.idx, naive.idx);
        for q in 0..5 {
            let row = &r.idx[q * 8..q * 8 + 8];
            for pair in row.chunks(2) {
                assert_eq!(pair[1], pair[0] + 100);
            }
        }
    }
}
