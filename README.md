# stupid_fast_knn

Exact brute-force k-nearest-neighbours (squared L2) two ways:

* **GPU:** a PTX kernel, written out by Rust (`src/ptx.rs`), that keeps each
  thread's query vector and its running top-k list **in registers**, streams
  the reference points through shared memory, and is JIT-compiled by the
  NVIDIA driver. No nvcc, no CUDA C++, no toolkit: just the driver.
* **CPU:** a multithreaded (rayon), cache-blocked brute force, monomorphised on
  `D` and `K` so the distance and insertion loops fully unroll.

Both are checked against a naive single-threaded reference.

## Why the PTX is generated, not a static `.ptx` file

PTX registers can't be indexed at run time. An array like `float best[K]`
indexed by a loop variable ends up in local memory (which is really global
memory behind L1). To keep the top-k in registers every access has to name a
fixed register (`%bd0` ... `%bd{K-1}`), so the kernel is fully unrolled for one
`(D, K)` pair. `src/ptx.rs` is the "macro assembler" that writes that
unrolled PTX. Look at one with:

```sh
cargo run --release -- --emit-ptx knn.ptx --d 16 --k 8
```

PTX registers are *virtual*. `ptxas` (inside the driver JIT) assigns hardware
registers, so this is as close to "programming the registers" as NVIDIA allows.
To see what it did, if you have the CUDA toolkit:

```sh
ptxas -arch=sm_89 -v knn.ptx        # prints registers/thread, spills, smem
cuobjdump -sass knn.cubin           # or: nvdisasm, to read the SASS
```

### The kernel

One thread per query, one block = one tile of points (up to 256, sized so the
tile fits in 48 KiB of shared memory):

1. Load the query into `%q0..%q{D-1}`, set `%bd*` = +inf.
2. For each tile: each thread copies one point into shared memory, `bar.sync`.
3. Every thread walks the tile. All threads read the same point at the same
   time, which is a shared-memory broadcast (no bank conflicts). Distance uses
   4 independent FMA chains.
4. If the distance beats `%bd{K-1}`, replace it and do one unrolled,
   branch-free (`setp` + `selp`) bubble pass to restore order.
5. Write `%bi*`, `%bd*` out.

Ties: a point enters only if *strictly* closer than the current worst, and
equal distances keep the lower index first. The CPU paths use the same rule.

## Running

```sh
cargo test --release                       # CPU tests + PTX generator tests
cargo run --release                        # CPU only
cargo run --release --features cuda        # CPU vs GPU
cargo run --release --features cuda -- --n 1000000 --q 32768 --d 16 --k 8
```

Flags: `--n` points, `--q` queries, `--d` dimension, `--k`, `--reps` (best
of N), `--check` (how many queries to verify against the naive reference),
`--no-cpu`, `--emit-ptx FILE`. The GPU path takes any `D` and `K <= 64`. The CPU
fast path is compiled for the pairs in `cpu::SUPPORTED`.

The benchmark prints time, distance evaluations per second and GFLOP/s
(3 flops per dimension per pair), a PASS/FAIL correctness line per
implementation (recall vs. the reference, plus max relative distance error,
since FMA vs. non-FMA rounding differs in the last bits), and the GPU speedup
both kernel-only and including host-device copies. The process exits non-zero
if any check fails.

Requirements for the GPU path: an NVIDIA GPU (Maxwell or newer) and its
driver. On macOS there is no CUDA; the CPU path still runs.

## Measured so far

CPU only, in a 4-core cloud VM (no GPU), `--n 262144 --q 8192 --d 16 --k 8`:

```
cpu naive                       1882.72 ms   (reference, 512 queries, 1 thread)
cpu rayon (blocked)             1732.18 ms       1.24 G dist/s       59.5 GFLOP/s
  check cpu: PASS | recall 1.00000 | max rel dist err 3.20e-7 | bad queries 0/512
```

The GPU kernel has not been run yet. Please add numbers from a real GPU here.

## Ideas for going further

* Warp-level candidate filtering: keep a per-warp threshold via `shfl` so most
  threads skip the compare.
* Use `||p||^2 + ||q||^2 - 2 p·q` and tensor cores (`mma.sync`) for the distance
  part, then a register top-k on top.
* Split very large point sets across blocks and merge the partial top-k lists.
