use core::f32::consts::PI;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::{GridCfg, plan_elemwise, EDGES};

// Public so lib.rs can re-export the const
pub const LOOPS_PER_EDGE: u32 = 2;

// -------------------------------------------------------------
// Math helpers (device-side)
// -------------------------------------------------------------

#[cube] fn mix_line(a: Line<f32>, b: Line<f32>, t: Line<f32>) -> Line<f32> { a + (b - a) * t }
#[cube] fn sign_line(x: Line<f32>) -> Line<f32> { Line::tanh(x * Line::new(1024.0)) }

// Better hash-like uniform in [0,1)
#[cube]
fn h1(x: Line<f32>) -> Line<f32> {
    let y = Line::sin(x * Line::new(12.9898f32) + Line::new(78.233f32))
        * Line::new(43758.5453123f32);
    y - Line::floor(y)
}
#[cube]
fn h2(x: Line<f32>) -> (Line<f32>, Line<f32>) {
    (h1(x), h1(x + Line::new(1.23f32)))
}

// Box–Muller
#[cube]
fn gauss2_from_u(u1: Line<f32>, u2: Line<f32>) -> (Line<f32>, Line<f32>) {
    let eps = Line::new(1e-6f32);
    let one = Line::new(1.0f32);
    let u1c = Line::max(Line::min(u1, one - eps), eps);
    let r = Line::sqrt(Line::new(-2.0f32) * Line::log(u1c));
    let a = Line::new(2.0f32 * PI) * u2;
    (r * Line::cos(a), r * Line::sin(a))
}
#[cube] fn gauss2(seed: Line<f32>) -> (Line<f32>, Line<f32>) { let (u,v)=h2(seed); gauss2_from_u(u,v) }
#[cube] fn gauss1(seed: Line<f32>) -> Line<f32> { gauss2(seed).0 }

// temporally coherent gaussian (≈N(0,1))
#[cube]
fn gtraj(s: Line<f32>, t: Line<f32>) -> Line<f32> {
    let mut sum = Line::new(0.0f32);
    for k in 0u32..4u32 {
        let kf: Line<f32> = Line::<f32>::cast_from(k);
        let sk = s + Line::new(17.0f32) * kf;

        let (a, b) = gauss2(Line::new(41.0f32) + sk);
        let w = Line::new(0.35f32)
            + (Line::new(1.35f32) - Line::new(0.35f32)) * h1(Line::new(73.0f32) + sk);

        sum = sum + a * Line::sin(w * t) + b * Line::cos(w * t);
    }
    sum * Line::new(0.5f32)
}
#[cube] fn gtraj2(s: Line<f32>, t: Line<f32>) -> (Line<f32>, Line<f32>) { (gtraj(s,t), gtraj(s + Line::new(100.0f32), t)) }

// erf approx + normal CDF
#[cube]
fn erf_approx(x: Line<f32>) -> Line<f32> {
    let a = Line::new(0.147f32);
    let x2 = x * x;
    let t  = Line::new(1.0f32) + a * x2;
    let y  = Line::new(1.0f32) -
        Line::exp(-(x2 * (Line::new(4.0f32 / PI) + a * x2)) / t);
    sign_line(x) * Line::sqrt(Line::max(Line::new(0.0f32), y))
}
#[cube] fn norm_cdf(x: Line<f32>) -> Line<f32> { Line::new(0.5f32) + Line::new(0.5f32) * erf_approx(x * Line::new(0.70710678118f32)) }

// torus delta
#[cube]
fn wrap_delta(p: (Line<f32>, Line<f32>), size: (Line<f32>, Line<f32>)) -> (Line<f32>, Line<f32>) {
    let half = Line::new(0.5f32);
    let dx = p.0 - size.0 * Line::floor(p.0 / size.0 + half);
    let dy = p.1 - size.1 * Line::floor(p.1 / size.1 + half);
    (dx, dy)
}

// gaussian ring (FWHM -> sigma)
#[cube]
fn ring_gauss(phi: Line<f32>, fwhm: Line<f32>) -> Line<f32> {
    let denom = Line::new(2.3548200450309493f32); // 2*sqrt(2*ln2)
    let s = Line::max(Line::new(1e-4f32), fwhm / denom);
    let x = phi / s;
    Line::exp(-Line::new(0.5f32) * x * x)
}

// --- RNG for u32 ------------------------------------------------------------

#[cube]
fn lcg_next_u32(s: u32) -> u32 {
    let a: u32 = 1_664_525u32.into();
    let c: u32 = 1_013_904_223u32.into();
    s * a + c
}

#[cube]
fn u01_from_u32(x: u32) -> Line<f32> {
    // Map to (0,1): (x + 0.5) * 2^-32, then clamp away from {0,1}.
    let t = (Line::<f32>::cast_from(x) + Line::new(0.5f32)) * Line::new(2.328_306_436_538_696_3e-10f32);
    let eps = Line::new(1e-7f32);
    Line::max(Line::min(t, Line::new(1.0f32) - eps), eps)
}

// --- Gaussian filler (unbiased, antithetic) --------------------------------

#[cube(launch_unchecked)]
fn fill_gauss(dst: &mut Array<Line<f32>>, mean: f32, stddev: f32, _seed: f32) {
    if ABSOLUTE_POS < dst.len() {
        let i: u32 = ABSOLUTE_POS;

        // Pair index and parity using integer ops (u32 expand elements).
        let two: u32 = 2u32.into();
        let pair: u32 = i / two.clone(); // pair id
        let odd:  u32 = i % two;         // 0 or 1

        // Seed LCG from pair id (simple arithmetic hash).
        let a: u32 = 747_796_405u32.into();
        let c: u32 = 2_891_336_453u32.into();
        let mut s: u32 = pair * a + c;

        // Two uniforms in (0,1)
        s = lcg_next_u32(s);
        let u1 = u01_from_u32(s);
        s = lcg_next_u32(s);
        let u2 = u01_from_u32(s);

        // Box–Muller -> one standard normal z0
        let (z0, _z1) = gauss2_from_u(u1, u2);

        // Antithetic sign: +1 for even indices, -1 for odd
        let sign = Line::new(1.0f32) - Line::<f32>::cast_from(odd) * Line::new(2.0f32);
        let g = z0 * sign;

        dst[ABSOLUTE_POS] = Line::new(mean) + Line::new(stddev) * g;
    }
}

// --- Kaiser window (isotropic exp of radius^2 in normalized coords) --------

#[cube(launch_unchecked)]
fn apply_kaiser_2d(dst: &mut Array<Line<f32>>, width: u32, height: u32, _channels: u32, beta: f32) {
    if ABSOLUTE_POS < dst.len() {
        let wh = width * height;
        let pos = ABSOLUTE_POS;
        let idx2 = pos % wh;
        let xi = idx2 % width;
        let yi = idx2 / width;

        let half = Line::new(0.5f32);
        let fx = (Line::<f32>::cast_from(xi) - half * Line::<f32>::cast_from(width))
            / Line::<f32>::cast_from(height);
        let fy = (Line::<f32>::cast_from(yi) - half * Line::<f32>::cast_from(height))
            / Line::<f32>::cast_from(height);
        let r2 = fx * fx + fy * fy;

        let k = Line::exp(-Line::new(beta) * r2);
        dst[ABSOLUTE_POS] = dst[ABSOLUTE_POS] * k;
    }
}

// --- Additive toroidal loops (flavor on W) ---------------------------------

#[cube(launch_unchecked)]
fn add_edge_loops_uniform(
    dst: &mut Array<Line<f32>>,
    width: u32,
    height: u32,
    fwhm_min: f32,
    fwhm_max: f32,
    loop_strength: f32,
    seed: f32,
    time: f32,
) {
    if ABSOLUTE_POS < dst.len() {
        let wh = width * height;
        let pos = ABSOLUTE_POS;
        let e   = pos / wh; // edge id
        let idx = pos % wh; // pixel
        let xi  = idx % width;
        let yi  = idx / width;

        // uv in pixels/height
        let aspect = Line::<f32>::cast_from(width) / Line::<f32>::cast_from(height);
        let hx = aspect * Line::new(0.5f32);
        let hy = Line::new(0.5f32);
        let uvx = Line::<f32>::cast_from(xi) / Line::<f32>::cast_from(height) - hx;
        let uvy = Line::<f32>::cast_from(yi) / Line::<f32>::cast_from(height) - hy;

        let dims = (hx * Line::new(2.0f32), hy * Line::new(2.0f32));
        let unit = Line::min(hx, hy);

        let sp = Line::new(time);
        let sr = Line::new(time) * Line::new(0.7f32);

        let mut acc = Line::new(0.0f32);

        for i in 0u32..LOOPS_PER_EDGE {
            let id = Line::<f32>::cast_from(e) * Line::new(37.0f32)
                   + Line::<f32>::cast_from(i) * Line::new(7.17f32)
                   + Line::new(seed);

            let fwhm   = mix_line(Line::new(fwhm_min), Line::new(fwhm_max), h1(Line::new(5.0f32) + id));
            let weight = mix_line(Line::new(0.60f32), Line::new(1.20f32), h1(Line::new(7.0f32) + id));

            // uniform toroidal center via gaussian -> CDF
            let gxy = gtraj2(Line::new(101.0f32) + id * Line::new(2.7f32), sp);
            let cx = mix_line(-hx, hx, norm_cdf(gxy.0));
            let cy = mix_line(-hy, hy, norm_cdf(gxy.1));

            // stationary radius
            let rmin = unit * Line::new(0.05f32);
            let rmax = unit * Line::new(0.48f32);
            let rmu  = mix_line(rmin, rmax, h1(Line::new(17.0f32) + id));
            let rsig = mix_line(unit * Line::new(0.06f32), unit * Line::new(0.16f32), h1(Line::new(19.0f32) + id));
            let br = Line::clamp(rmu + rsig * gtraj(Line::new(301.0f32) + id * Line::new(3.1f32), sr), rmin, rmax);

            // toroidal ring
            let (dx, dy) = wrap_delta((uvx - cx, uvy - cy), dims);
            let r   = Line::sqrt(dx*dx + dy*dy);
            let phi = r - br;
            let band = ring_gauss(phi, fwhm);

            // smooth {-1,+1}
            let u = h1(Line::new(999.0f32) + id);
            let orient = Line::tanh((u - Line::new(0.5f32)) * Line::new(1024.0f32));

            acc = acc + orient * weight * band * Line::new(loop_strength);
        }
        dst[ABSOLUTE_POS] = dst[ABSOLUTE_POS] + acc;
    }
}

// --- Sparse index generation -----------------------------------------------

#[cube(launch_unchecked)]
fn fill_indices_uniform_kernel(idx: &mut Array<u32>, width: u32, height: u32, seed_bits: u32) {
    if ABSOLUTE_POS < idx.len() {
        let wh = width * height;

        // Mix absolute position with a u32 seed in the integer domain.
        let i: u32 = ABSOLUTE_POS;
        let mut s: u32 = i ^ seed_bits;
        s = lcg_next_u32(s);
        s = lcg_next_u32(s);

        // Uniform index in [0, wh)
        let j = s % wh;
        idx[ABSOLUTE_POS] = j;
    }
}

/// Gaussian-local indices around each destination pixel (toroidal).
/// - `radius_px` is the **standard deviation** σ in pixels.
/// - For each (edge, pixel), sample (dx,dy) ~ N(0, σ²) and wrap into the image.
#[cube(launch_unchecked)]
fn fill_indices_local_gauss_kernel(
    idx: &mut Array<u32>,
    width: u32,
    height: u32,
    radius_px: f32,
    seed_bits: u32,
) {
    if ABSOLUTE_POS < idx.len() {
        let wh = width * height;
        let pos: u32 = ABSOLUTE_POS;
        let i = pos % wh;
        let xi = i % width;
        let yi = i / width;

        // Seed per (edge,pixel)
        let mut s: u32 = pos ^ seed_bits;
        s = lcg_next_u32(s);
        let u1 = u01_from_u32(s);
        s = lcg_next_u32(s);
        let u2 = u01_from_u32(s);

        // Gaussian offset (dx, dy) with σ = radius_px
        let (gx, gy) = gauss2_from_u(u1, u2);
        let sigma = Line::new(radius_px);
        let dx = gx * sigma;
        let dy = gy * sigma;

        // Continuous source position
        let wf = Line::<f32>::cast_from(width);
        let hf = Line::<f32>::cast_from(height);
        let xf = Line::<f32>::cast_from(xi) + dx;
        let yf = Line::<f32>::cast_from(yi) + dy;

        // Toroidal wrap to [0, size)
        let xw = xf - wf * Line::floor(xf / wf);
        let yw = yf - hf * Line::floor(yf / hf);

        // Integer source (nearest-lower; rounding would also be fine)
        let xs: u32 = u32::cast_from(Line::floor(xw));
        let ys: u32 = u32::cast_from(Line::floor(yw));

        let j = ys * width + xs;
        idx[ABSOLUTE_POS] = j;
    }
}

// -------------------------------------------------------------
// Host-callable wrappers used by lib.rs
// -------------------------------------------------------------

/// Fill a float buffer with unbiased normal N(mean, stddev).
pub unsafe fn fill_gauss_into<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dst: &Handle,
    len: usize,
    mean: f32,
    stddev: f32,
    seed: f32,
) {
    let (cc, cd) = plan_elemwise(len);
    fill_gauss::launch_unchecked::<R>(
        client, cc, cd,
        ArrayArg::from_raw_parts::<f32>(dst, len, 1),
        ScalarArg::new(mean),
        ScalarArg::new(stddev),
        ScalarArg::new(seed),
    );
}

/// Apply isotropic Kaiser-like envelope in-place over `channels` planes.
pub unsafe fn apply_kaiser<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dst: &Handle,
    cfg: GridCfg,
    channels: usize,
    beta: f32,
) {
    let n = cfg.wh() * channels;
    let (cc, cd) = plan_elemwise(n);
    apply_kaiser_2d::launch_unchecked::<R>(
        client, cc, cd,
        ArrayArg::from_raw_parts::<f32>(dst, n, 1),
        ScalarArg::new(cfg.width),
        ScalarArg::new(cfg.height),
        ScalarArg::new(channels as u32),
        ScalarArg::new(beta),
    );
}

/// Add coherent toroidal loops to weights.
pub unsafe fn add_edge_loops<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dst: &Handle,
    cfg: GridCfg,
    p: crate::LoopParams,
) {
    let n = cfg.wh() * EDGES;
    let (cc, cd) = plan_elemwise(n);
    add_edge_loops_uniform::launch_unchecked::<R>(
        client, cc, cd,
        ArrayArg::from_raw_parts::<f32>(dst, n, 1),
        ScalarArg::new(cfg.width),
        ScalarArg::new(cfg.height),
        ScalarArg::new(p.fwhm_min),
        ScalarArg::new(p.fwhm_max),
        ScalarArg::new(p.loop_strength),
        ScalarArg::new(p.seed),
        ScalarArg::new(p.time),
    );
}

/// Initialize EDGES×WH u32 indices uniformly at random in [0, WH).
pub unsafe fn fill_indices_uniform<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dst_idx: &Handle,
    cfg: GridCfg,
    seed: f32,
) {
    let n = cfg.wh() * EDGES;
    let (cc, cd) = plan_elemwise(n);
    let seed_bits: u32 = seed.to_bits();
    fill_indices_uniform_kernel::launch_unchecked::<R>(
        client, cc, cd,
        ArrayArg::from_raw_parts::<u32>(dst_idx, n, 1),
        ScalarArg::new(cfg.width),
        ScalarArg::new(cfg.height),
        ScalarArg::new(seed_bits),
    );
}

/// Initialize EDGES×WH u32 indices as **Gaussian-local** samples (toroidal).
/// `radius_px` is the Gaussian σ in pixels.
pub unsafe fn fill_indices_local_gauss<R: Runtime>(
    client: &ComputeClient<R::Server, R::Channel>,
    dst_idx: &Handle,
    cfg: GridCfg,
    radius_px: f32,
    seed: f32,
) {
    let n = cfg.wh() * EDGES;
    let (cc, cd) = plan_elemwise(n);
    let seed_bits: u32 = seed.to_bits();
    fill_indices_local_gauss_kernel::launch_unchecked::<R>(
        client, cc, cd,
        ArrayArg::from_raw_parts::<u32>(dst_idx, n, 1),
        ScalarArg::new(cfg.width),
        ScalarArg::new(cfg.height),
        ScalarArg::new(radius_px),
        ScalarArg::new(seed_bits),
    );
}
