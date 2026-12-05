//! Benchmark: GPU (generated PTX, register-resident top-k) vs. CPU (rayon).
//!
//! ```text
//! cargo run --release                      # CPU only
//! cargo run --release --features cuda      # CPU vs. GPU
//! cargo run --release --features cuda -- --n 1000000 --q 16384 --d 16 --k 8
//! cargo run --release -- --emit-ptx knn.ptx --d 16 --k 8   # just print the kernel
//! ```

use std::time::{Duration, Instant};

use stupid_fast_knn::{check, cpu, ptx, random_points};

struct Args {
    n: usize,
    q: usize,
    d: usize,
    k: usize,
    reps: usize,
    check_queries: usize,
    emit_ptx: Option<String>,
    cpu: bool,
}

fn parse() -> Args {
    let mut a = Args {
        n: 262_144,
        q: 8_192,
        d: 16,
        k: 8,
        reps: 3,
        check_queries: 512,
        emit_ptx: None,
        cpu: true,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut val = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--n" => a.n = val().parse().unwrap(),
            "--q" => a.q = val().parse().unwrap(),
            "--d" => a.d = val().parse().unwrap(),
            "--k" => a.k = val().parse().unwrap(),
            "--reps" => a.reps = val().parse().unwrap(),
            "--check" => a.check_queries = val().parse().unwrap(),
            "--emit-ptx" => a.emit_ptx = Some(val()),
            "--no-cpu" => a.cpu = false,
            "-h" | "--help" => {
                println!(
                    "flags: --n POINTS --q QUERIES --d DIM --k K --reps N --check QUERIES \
                     --emit-ptx FILE --no-cpu\nCPU fast path supports (d, k) in {:?}",
                    cpu::SUPPORTED
                );
                std::process::exit(0);
            }
            other => panic!("unknown flag {other} (try --help)"),
        }
    }
    a
}

fn best_of<T>(reps: usize, mut f: impl FnMut() -> T) -> (T, Duration) {
    let mut best = Duration::MAX;
    let mut out = None;
    for _ in 0..reps.max(1) {
        let t = Instant::now();
        let r = f();
        best = best.min(t.elapsed());
        out = Some(r);
    }
    (out.unwrap(), best)
}

fn line(name: &str, t: Duration, a: &Args) {
    let pairs = a.n as f64 * a.q as f64;
    println!(
        "{name:<28} {:>10.2} ms   {:>8.2} G dist/s   {:>8.1} GFLOP/s",
        t.as_secs_f64() * 1e3,
        pairs / t.as_secs_f64() / 1e9,
        pairs * 3.0 * a.d as f64 / t.as_secs_f64() / 1e9,
    );
}

fn main() {
    let a = parse();

    if let Some(path) = &a.emit_ptx {
        let spec = ptx::KernelSpec::new(a.d, a.k);
        std::fs::write(path, ptx::generate(&spec)).expect("write PTX");
        println!("wrote {} ({:?})", path, spec);
        return;
    }

    println!(
        "n = {} points, q = {} queries, d = {}, k = {}  ({:.2e} distance evaluations), {} rayon threads",
        a.n,
        a.q,
        a.d,
        a.k,
        a.n as f64 * a.q as f64,
        rayon::current_num_threads()
    );
    let points = random_points(a.n, a.d, 1);
    let queries = random_points(a.q, a.d, 2);

    // Ground truth on a prefix of the queries (the naive path is slow).
    let nc = a.check_queries.min(a.q);
    let t = Instant::now();
    let truth = cpu::knn_naive(&points, &queries[..nc * a.d], a.d, a.k);
    println!(
        "{:<28} {:>10.2} ms   (reference, {} queries, 1 thread)",
        "cpu naive",
        t.elapsed().as_secs_f64() * 1e3,
        nc
    );

    let prefix = |r: &cpu::KnnResult| cpu::KnnResult {
        k: r.k,
        idx: r.idx[..nc * r.k].to_vec(),
        dist: r.dist[..nc * r.k].to_vec(),
    };
    let report = |name: &str, r: &cpu::KnnResult| {
        let rep = check::compare(&truth, &prefix(r), 1e-4);
        println!(
            "  check {name}: {} | recall {:.5} | max rel dist err {:.2e} | bad queries {}/{}",
            if rep.ok() { "PASS" } else { "FAIL" },
            rep.recall,
            rep.max_rel_dist_err,
            rep.bad_queries,
            rep.queries
        );
        rep.ok()
    };

    let mut all_ok = true;
    #[cfg_attr(not(feature = "cuda"), allow(unused_assignments, unused_variables))]
    let mut cpu_time = None;
    if a.cpu {
        match cpu::knn_cpu(&points, &queries, a.d, a.k) {
            Some(_) => {
                let (r, t) = best_of(a.reps, || {
                    cpu::knn_cpu(&points, &queries, a.d, a.k).unwrap()
                });
                line("cpu rayon (blocked)", t, &a);
                all_ok &= report("cpu", &r);
                cpu_time = Some(t);
            }
            None => println!(
                "cpu rayon: (d, k) = ({}, {}) not compiled in; see cpu::SUPPORTED",
                a.d, a.k
            ),
        }
    }

    #[cfg(feature = "cuda")]
    {
        match stupid_fast_knn::gpu::GpuKnn::new(a.d, a.k) {
            Ok(g) => {
                println!(
                    "gpu: {} (sm_{}{}), tile {} threads, PTX JIT {:.1} ms",
                    g.device_name,
                    g.compute_capability.0,
                    g.compute_capability.1,
                    g.spec().tile,
                    g.jit_time.as_secs_f64() * 1e3
                );
                match g.run(&points, &queries, a.reps) {
                    Ok((r, t)) => {
                        line("gpu PTX kernel", t.kernel, &a);
                        line("gpu incl. copies", t.upload + t.kernel + t.download, &a);
                        all_ok &= report("gpu", &r);
                        if let Some(c) = cpu_time {
                            println!(
                                "speedup vs cpu rayon: {:.1}x kernel-only, {:.1}x incl. copies",
                                c.as_secs_f64() / t.kernel.as_secs_f64(),
                                c.as_secs_f64() / (t.upload + t.kernel + t.download).as_secs_f64()
                            );
                        }
                    }
                    Err(e) => {
                        println!("gpu run failed: {e}");
                        all_ok = false;
                    }
                }
            }
            Err(e) => println!("gpu unavailable: {e} (is an NVIDIA driver installed?)"),
        }
    }
    #[cfg(not(feature = "cuda"))]
    println!("gpu: skipped (build with --features cuda)");

    if !all_ok {
        std::process::exit(1);
    }
}
