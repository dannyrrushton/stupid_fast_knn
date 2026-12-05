//! stupid_fast_knn: exact brute-force k-nearest-neighbours (squared L2).
//!
//! * [`cpu`]: a naive reference and a multithreaded, cache-blocked baseline.
//! * [`ptx`]: Rust code that writes a PTX kernel keeping the query and the
//!   running top-k in registers.
//! * `gpu` (feature `cuda`): loads that PTX via the CUDA driver API and runs it.
//! * [`check`]: compares two results with a float tolerance.

pub mod check;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod ptx;

/// Deterministic uniform [0, 1) data (xorshift64*), so runs are reproducible
/// without pulling in `rand`.
pub fn random_points(count: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..count * dim)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
            (r >> 40) as f32 / (1u64 << 24) as f32
        })
        .collect()
}
