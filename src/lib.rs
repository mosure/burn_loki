//! Burn + CubeCL kernels with a friendly host-side API.
//!
//! # Quick start
//! ```no_run
//! use burn_loki::{Neat, GridCfg, LoopParams, EDGES};
//!
//! let neat = Neat::new(GridCfg::new(256, 256));
//! let mut bufs = neat.alloc_buffers();
//!
//! // host-side data
//! let wh = (256*256) as usize;
//! let x_host = vec![0.0f32; wh];
//!
//! // upload input
//! bufs.upload_x(&neat, &x_host);
//!
//! // initialize sparse connections (each edge picks a source pixel anywhere)
//! neat.init_sparse_indices_uniform(&mut bufs, 2024.0);
//!
//! // or: Gaussian-local source sampling with σ=3.0 px
//! neat.init_sparse_indices_local_gauss(&mut bufs, 3.0, 2024.0);
//!
//! // init weights/bias/mix with Gaussian noise and envelope with Kaiser
//! neat.init_weights_gauss(&mut bufs, 0.0, 0.10, 1.0, 0.12, 0.0, 0.02, 1234.0);
//! neat.kaiser_on_w(&mut bufs, 5.0);
//! neat.kaiser_on_a(&mut bufs, 5.0);
//! neat.kaiser_on_b(&mut bufs, 5.0);
//!
//! // add coherent toroidal loops to weights (optional flavor)
//! neat.add_loops_uniform(&mut bufs, LoopParams {
//!     fwhm_min: 0.008, fwhm_max: 0.020,
//!     loop_strength: 0.85, seed: 77.0, time: 0.0
//! });
//!
//! // one sparse weighted step with UAF gate (y = tanh((W ⊙ X[Idx])_L1norm * a + b))
//! neat.sparse_uaf(&mut bufs);
//!
//! // read result
//! let y = bufs.read_y(&neat);
//! assert_eq!(y.len(), wh);
//! ```

use cubecl::channel::MutexComputeChannel;
use cubecl::prelude::*;
use cubecl::{calculate_cube_count_elemwise, CubeCount, CubeDim};
use cubecl::prelude::ComputeClient;
use cubecl::server::Handle;

use cubecl_wgpu::{WgpuDevice, WgpuRuntime, WgpuServer};

mod step;
mod initialization;

// -------------------------------------------------------------
// Public model/launch parameters
// -------------------------------------------------------------

/// Fixed edge fan-in per destination pixel (sparse, globally indexed).
pub const EDGES: usize = 8;

/// Count of per-pixel "mix" scalars `a` (kept for compatibility/expansion).
pub const MIX_FUNS: usize = 4;

/// Portable workgroup size used for elementwise kernels.
pub const WG_SIZE_X: u32 = 256;

// -------------------------------------------------------------
// Byte helpers (host)
// -------------------------------------------------------------

/// Convert `&[f32]` to little‑endian bytes (for GPU upload).
pub fn to_bytes_f32(xs: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; xs.len() * 4];
    for (i, &f) in xs.iter().enumerate() {
        let b = f.to_bits();
        out[4 * i + 0] = (b & 0xFF) as u8;
        out[4 * i + 1] = ((b >> 8) & 0xFF) as u8;
        out[4 * i + 2] = ((b >> 16) & 0xFF) as u8;
        out[4 * i + 3] = ((b >> 24) & 0xFF) as u8;
    }
    out
}

/// Convert bytes read back from GPU to `Vec<f32>`.
pub fn from_bytes_f32(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 4;
    let mut out = vec![0f32; n];
    for i in 0..n {
        let b0 = bytes[4 * i + 0] as u32;
        let b1 = bytes[4 * i + 1] as u32;
        let b2 = bytes[4 * i + 2] as u32;
        let b3 = bytes[4 * i + 3] as u32;
        let bits = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        out[i] = f32::from_bits(bits);
    }
    out
}

/// Portable launch plan for `total_elems` elementwise work.
pub fn plan_elemwise(total_elems: usize) -> (CubeCount, CubeDim) {
    let dim = CubeDim::new(WG_SIZE_X, 1, 1);
    let count = calculate_cube_count_elemwise(total_elems, dim);
    (count, dim)
}

// -------------------------------------------------------------
// User‑facing API
// -------------------------------------------------------------

/// Grid/device configuration.
#[derive(Clone, Copy, Debug)]
pub struct GridCfg {
    pub width: u32,
    pub height: u32,
    pub wg_size_x: u32,
}
impl GridCfg {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height, wg_size_x: WG_SIZE_X }
    }
    pub(crate) fn wh(&self) -> usize { (self.width * self.height) as usize }
}

/// Parameters for `add_edge_loops_uniform` (uniform additive field).
#[derive(Clone, Copy, Debug)]
pub struct LoopParams {
    pub fwhm_min: f32,
    pub fwhm_max: f32,
    pub loop_strength: f32,
    pub seed: f32,
    pub time: f32,
}

/// Opaque GPU buffers used by the kernels.
///
/// Layout:
/// - `x`:      [WH]
/// - `y`:      [WH]
/// - `w`:      [EDGES * WH]
/// - `idx`:    [EDGES * WH] (u32 indices into `x`)
/// - `a`:      [WH]
/// - `b`:      [WH]
pub struct Buffers {
    x: Handle,
    y: Handle,
    w: Handle,
    idx: Handle, // u32
    a: Handle,
    b: Handle,
    sizes: GridCfg,
}
impl Buffers {
    /// Create zero-initialized buffers sized to `sizes`.
    fn zero(client: &Client, sizes: GridCfg) -> Self {
        let wh = sizes.wh();
        Self {
            x:   client.create(&vec![0u8; wh * 4]),
            y:   client.create(&vec![0u8; wh * 4]),
            w:   client.create(&vec![0u8; wh * EDGES * 4]),
            idx: client.create(&vec![0u8; wh * EDGES * 4]), // u32 indices
            a:   client.create(&vec![0u8; wh * 4]),
            b:   client.create(&vec![0u8; wh * 4]),
            sizes,
        }
    }

    /// Upload host `x` (length = `width*height`) and replace the device buffer.
    pub fn upload_x(&mut self, neat: &Neat, x: &[f32]) {
        assert_eq!(x.len(), self.sizes.wh());
        self.x = neat.client.create(&crate::to_bytes_f32(x));
    }
    /// Upload host `w` (length = `width*height*EDGES`) and replace the device buffer.
    pub fn upload_w(&mut self, neat: &Neat, w: &[f32]) {
        assert_eq!(w.len(), self.sizes.wh() * EDGES);
        self.w = neat.client.create(&crate::to_bytes_f32(w));
    }
    /// Upload host `idx` (length = `width*height*EDGES`, u32 indices into x).
    pub fn upload_idx(&mut self, neat: &Neat, idx: &[u32]) {
        assert_eq!(idx.len(), self.sizes.wh() * EDGES);
        // u32 -> bytes (little-endian)
        let mut bytes = vec![0u8; idx.len() * 4];
        for (i, &v) in idx.iter().enumerate() {
            let b = v.to_le_bytes();
            bytes[4 * i + 0] = b[0];
            bytes[4 * i + 1] = b[1];
            bytes[4 * i + 2] = b[2];
            bytes[4 * i + 3] = b[3];
        }
        self.idx = neat.client.create(&bytes);
    }
    /// Upload host `a` (length = `width*height`) and replace the device buffer.
    pub fn upload_a(&mut self, neat: &Neat, a: &[f32]) {
        assert_eq!(a.len(), self.sizes.wh());
        self.a = neat.client.create(&crate::to_bytes_f32(a));
    }
    /// Upload host `b` (length = `width*height`) and replace the device buffer.
    pub fn upload_b(&mut self, neat: &Neat, b: &[f32]) {
        assert_eq!(b.len(), self.sizes.wh());
        self.b = neat.client.create(&crate::to_bytes_f32(b));
    }

    /// Read output `y` from device to host.
    pub fn read_y(&self, neat: &Neat) -> Vec<f32> {
        let binding = self.y.clone().binding(); // Handle::binding consumes, clone first
        crate::from_bytes_f32(&neat.client.read_one(binding))
    }

    fn wh(&self) -> usize { self.sizes.wh() }
}

pub type Client = ComputeClient<WgpuServer, MutexComputeChannel<WgpuServer>>;

/// Runtime context: device + client + fixed grid config.
pub struct Neat {
    pub device: WgpuDevice,
    pub client: Client,
    pub cfg: GridCfg,
}
impl Neat {
    /// Create a new runtime with the default device.
    pub fn new(cfg: GridCfg) -> Self {
        let device = WgpuDevice::default();
        let client = WgpuRuntime::client(&device);
        Self { device, client, cfg }
    }

    /// Allocate zero‑initialized buffers sized to `self.cfg`.
    pub fn alloc_buffers(&self) -> Buffers {
        Buffers::zero(&self.client, self.cfg)
    }

    /// Allocate and optionally seed any subset of the buffers in one call.
    pub fn alloc_buffers_with(
        &self,
        x: Option<&[f32]>,
        w: Option<&[f32]>,
        idx: Option<&[u32]>,
        a: Option<&[f32]>,
        b: Option<&[f32]>,
    ) -> Buffers {
        let mut bufs = self.alloc_buffers();
        if let Some(xs) = x   { bufs.upload_x(self, xs); }
        if let Some(ws) = w   { bufs.upload_w(self, ws); }
        if let Some(is) = idx { bufs.upload_idx(self, is); }
        if let Some(as_) = a  { bufs.upload_a(self, as_); }
        if let Some(bs) = b   { bufs.upload_b(self, bs); }
        bufs
    }

    // ---------------- Initialization (re-exported wrappers) ----------------

    /// Initialize `w`, `a`, `b` with Gaussian noise via coherent RNG on device.
    pub fn init_weights_gauss(
        &self,
        bufs: &mut Buffers,
        w_mean: f32, w_std: f32,
        a_mean: f32, a_std: f32,
        b_mean: f32, b_std: f32,
        seed_base: f32,
    ) {
        unsafe {
            let wh = bufs.wh();
            initialization::fill_gauss_into::<WgpuRuntime>(
                &self.client, &bufs.w, wh * EDGES, w_mean, w_std, seed_base + 11.0
            );
            initialization::fill_gauss_into::<WgpuRuntime>(
                &self.client, &bufs.a, wh, a_mean, a_std, seed_base + 33.0
            );
            initialization::fill_gauss_into::<WgpuRuntime>(
                &self.client, &bufs.b, wh, b_mean, b_std, seed_base + 22.0
            );
        }
    }

    /// Kaiser envelope on weights.
    pub fn kaiser_on_w(&self, bufs: &mut Buffers, beta: f32) {
        unsafe { initialization::apply_kaiser::<WgpuRuntime>(&self.client, &bufs.w, self.cfg, EDGES, beta) }
    }
    /// Kaiser envelope on mix/scalar `a`.
    pub fn kaiser_on_a(&self, bufs: &mut Buffers, beta: f32) {
        unsafe { initialization::apply_kaiser::<WgpuRuntime>(&self.client, &bufs.a, self.cfg, 1, beta) }
    }
    /// Kaiser envelope on bias `b`.
    pub fn kaiser_on_b(&self, bufs: &mut Buffers, beta: f32) {
        unsafe { initialization::apply_kaiser::<WgpuRuntime>(&self.client, &bufs.b, self.cfg, 1, beta) }
    }

    /// Add coherent toroidal loops to the weights buffer (`w`).
    pub fn add_loops_uniform(&self, bufs: &mut Buffers, p: LoopParams) {
        unsafe { initialization::add_edge_loops::<WgpuRuntime>(&self.client, &bufs.w, self.cfg, p) }
    }

    /// Initialize **sparse connection indices** uniformly at random in `[0, WH)`.
    pub fn init_sparse_indices_uniform(&self, bufs: &mut Buffers, seed: f32) {
        unsafe { initialization::fill_indices_uniform::<WgpuRuntime>(&self.client, &bufs.idx, self.cfg, seed) }
    }

    /// Initialize **sparse connection indices** with a **Gaussian-local** distribution (toroidal).
    /// `radius_px` is the Gaussian σ (in pixels).
    pub fn init_sparse_indices_local_gauss(&self, bufs: &mut Buffers, radius_px: f32, seed: f32) {
        unsafe { initialization::fill_indices_local_gauss::<WgpuRuntime>(&self.client, &bufs.idx, self.cfg, radius_px, seed) }
    }

    // ---------------- Base step (sparse weighted conv + UAF) ----------------

    /// One step:
    /// `y = tanh( (Σ_e w[e,i] * x[idx[e,i]]) / (Σ_e |w[e,i]| + 1e-6) * a[i] + b[i] )`.
    pub fn sparse_uaf(&self, bufs: &mut Buffers) {
        unsafe {
            let wh = bufs.wh();
            let (cc, cd) = crate::plan_elemwise(wh);
            step::sparse_uaf::launch_unchecked::<WgpuRuntime>(
                &self.client, cc, cd,
                ArrayArg::from_raw_parts::<f32>(&bufs.x,   wh, 1),
                ArrayArg::from_raw_parts::<u32>(&bufs.idx, wh * EDGES, 1),
                ArrayArg::from_raw_parts::<f32>(&bufs.w,   wh * EDGES, 1),
                ArrayArg::from_raw_parts::<f32>(&bufs.a,   wh, 1),
                ArrayArg::from_raw_parts::<f32>(&bufs.b,   wh, 1),
                ArrayArg::from_raw_parts::<f32>(&bufs.y,   wh, 1),
                ScalarArg::new(self.cfg.width),
                ScalarArg::new(self.cfg.height),
            );
        }
    }
}

// Keep a single, clean public re-export for external users.
pub use initialization::LOOPS_PER_EDGE;
