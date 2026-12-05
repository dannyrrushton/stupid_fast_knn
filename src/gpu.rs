//! Host side of the GPU path: load the generated PTX through the CUDA driver
//! API (via `cudarc`), launch it, and time it.
//!
//! No nvcc, nvrtc or CUDA toolkit is needed. Only an NVIDIA driver
//! (`libcuda.so` / `nvcuda.dll`), whose JIT compiles the PTX for the GPU it
//! finds.

use std::sync::Arc;
use std::time::{Duration, Instant};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::cpu::KnnResult;
use crate::ptx::{self, KernelSpec};

pub type Error = Box<dyn std::error::Error>;

pub struct GpuKnn {
    stream: Arc<CudaStream>,
    func: CudaFunction,
    spec: KernelSpec,
    pub device_name: String,
    pub compute_capability: (i32, i32),
    /// Time spent by the driver JIT-compiling the PTX.
    pub jit_time: Duration,
}

/// Timings for one GPU run. `kernel` excludes host<->device copies.
pub struct GpuTimings {
    pub upload: Duration,
    pub kernel: Duration,
    pub download: Duration,
}

impl GpuKnn {
    pub fn new(dim: usize, k: usize) -> Result<Self, Error> {
        // cudarc panics if libcuda can't be loaded; turn that into an error.
        // SAFETY: only probes for the shared library.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err("CUDA driver library (libcuda) not found".into());
        }
        let ctx = CudaContext::new(0)?;
        let device_name = ctx.name()?;
        let compute_capability = ctx.compute_capability()?;
        let spec = KernelSpec::new(dim, k);
        let src = ptx::generate(&spec);
        let t = Instant::now();
        let module = ctx.load_module(Ptx::from_src(src))?;
        let func = module.load_function(&spec.entry_name())?;
        let jit_time = t.elapsed();
        Ok(Self {
            stream: ctx.default_stream(),
            func,
            spec,
            device_name,
            compute_capability,
            jit_time,
        })
    }

    pub fn spec(&self) -> KernelSpec {
        self.spec
    }

    /// Runs the kernel `reps` times on device-resident data and reports the
    /// fastest kernel time (plus one upload and one download).
    pub fn run(
        &self,
        points: &[f32],
        queries: &[f32],
        reps: usize,
    ) -> Result<(KnnResult, GpuTimings), Error> {
        let d = self.spec.dim;
        let k = self.spec.k;
        let n = points.len() / d;
        let q = queries.len() / d;
        assert!(q >= 1, "need at least one query");
        assert!(n <= u32::MAX as usize && q <= u32::MAX as usize);

        let s = &self.stream;
        let t = Instant::now();
        let d_points = s.clone_htod(points)?;
        let d_queries = s.clone_htod(queries)?;
        let mut d_idx: CudaSlice<u32> = s.alloc_zeros(q * k)?;
        let mut d_dist: CudaSlice<f32> = s.alloc_zeros(q * k)?;
        s.synchronize()?;
        let upload = t.elapsed();

        let tile = self.spec.tile as u32;
        let cfg = LaunchConfig {
            grid_dim: ((q as u32).div_ceil(tile), 1, 1),
            block_dim: (tile, 1, 1),
            shared_mem_bytes: 0, // the kernel's tile is static .shared
        };
        let (n32, q32) = (n as u32, q as u32);

        let mut kernel = Duration::MAX;
        for _ in 0..reps.max(1) {
            let t = Instant::now();
            let mut launch = s.launch_builder(&self.func);
            launch
                .arg(&d_points)
                .arg(&d_queries)
                .arg(&mut d_idx)
                .arg(&mut d_dist)
                .arg(&n32)
                .arg(&q32);
            // SAFETY: argument order and types match `ptx::generate`'s signature,
            // and the buffers are sized n*d, q*d, q*k, q*k.
            unsafe { launch.launch(cfg) }?;
            s.synchronize()?;
            kernel = kernel.min(t.elapsed());
        }

        let t = Instant::now();
        let idx = s.clone_dtoh(&d_idx)?;
        let dist = s.clone_dtoh(&d_dist)?;
        let download = t.elapsed();

        Ok((
            KnnResult { k, idx, dist },
            GpuTimings {
                upload,
                kernel,
                download,
            },
        ))
    }
}
