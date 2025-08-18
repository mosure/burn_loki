#![recursion_limit = "256"]

// bench/kernels.rs
use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};

use burn_loki::{GridCfg, LoopParams, Neat, EDGES};

// -------------------------------
// Simple host helpers
// -------------------------------
fn ones(n: usize) -> Vec<f32> {
    vec![1.0f32; n]
}
fn zeros(n: usize) -> Vec<f32> {
    vec![0.0f32; n]
}

/// Deterministic, dependency-free “random-ish” in [0,1].
#[inline]
fn prand01(i: u32) -> f32 {
    // cheap trig blend -> [-? … ?] -> tanh squash -> [0,1]
    let x = i as f32;
    let s = (x * 0.017_213).sin()
        + (x * 0.113_019).cos()
        + (x * 0.071_311).sin() * 0.5
        + (x * 0.037_101).cos() * 0.25;
    0.5 + 0.5 * (s * 0.5).tanh()
}

/// Make weights with exactly one edge plane set to 1 (others 0).
fn make_local_weights(w: usize, h: usize, edges: usize, edge_k: usize) -> Vec<f32> {
    let wh = w * h;
    let mut out = vec![0.0f32; wh * edges];
    let k = edge_k.min(edges - 1);
    let offset = k * wh;
    for i in 0..wh {
        out[offset + i] = 1.0;
    }
    out
}

/// Make fully-populated weights in [-0.5, 0.5] using `prand01`.
fn make_global_weights(w: usize, h: usize, edges: usize) -> Vec<f32> {
    let wh = (w * h) as u32;
    let mut out = vec![0.0f32; (wh as usize) * edges];
    for e in 0..edges as u32 {
        let base = (e * wh) as usize;
        for i in 0..wh {
            let u = prand01(e.wrapping_mul(1_048_573).wrapping_add(i.wrapping_mul(911)));
            out[base + i as usize] = u - 0.5;
        }
    }
    out
}

/// Indices for “east neighbor” (local) with wrap.
fn make_idx_east(w: usize, h: usize, edges: usize, edge_k: usize) -> Vec<u32> {
    let wh = w * h;
    let mut out = vec![0u32; wh * edges];
    let k = edge_k.min(edges - 1);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let xn = (x + 1) % w;
            out[k * wh + i] = (y * w + xn) as u32;
        }
    }
    out
}

// -------------------------------
// Byte models per kernel
// -------------------------------

/// For `init_weights_gauss`: three writes (w, a, b) — model **writes only**.
fn bytes_init_gauss(wh: usize, edges: usize) -> u64 {
    let n = wh * edges + wh + wh;
    (n * 4) as u64
}

/// For unary in-place ops like `kaiser_on_*` or `add_loops_uniform`:
/// we model **read + write** of the destination.
fn bytes_unary_read_write(n: usize) -> u64 {
    (n * 8) as u64 // read 4B + write 4B
}

/// For a sparse step: read x, w(edges), idx(edges), a, b; write y.
fn bytes_step_sparse(wh: usize, edges: usize) -> u64 {
    let floats = wh * (2 * edges + 4);
    (floats * 4) as u64
}

// -------------------------------
// Benches
// -------------------------------

fn bench_init_weights_gauss(c: &mut Criterion) {
    let sizes = [128usize, 256, 512, 1024, 2048];
    let mut group = c.benchmark_group("init_weights_gauss");

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // Warm-up
        neat.init_weights_gauss(&mut bufs, 0.0, 0.10, 1.0, 0.12, 0.0, 0.02, 1234.0);
        // sync
        black_box(bufs.read_y(&neat));

        group.throughput(Throughput::Bytes(bytes_init_gauss(wh, EDGES)));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.init_weights_gauss(&mut bufs, 0.0, 0.10, 1.0, 0.12, 0.0, 0.02, 1234.0);
                    black_box(bufs.read_y(&neat)); // synchronize
                })
            },
        );
    }

    group.finish();
}

fn bench_kaiser(c: &mut Criterion) {
    let sizes = [128usize, 256, 512, 1024, 2048];
    let mut group = c.benchmark_group("kaiser");

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // Seed buffers so Kaiser does meaningful work.
        neat.init_weights_gauss(&mut bufs, 0.0, 0.10, 1.0, 0.12, 0.0, 0.02, 1234.0);

        // Warm-up all three variants:
        neat.kaiser_on_w(&mut bufs, 5.0);
        neat.kaiser_on_a(&mut bufs, 5.0);
        neat.kaiser_on_b(&mut bufs, 5.0);
        black_box(bufs.read_y(&neat));

        // W
        group.throughput(Throughput::Bytes(bytes_unary_read_write(wh * EDGES)));
        group.bench_with_input(
            BenchmarkId::new("w", format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.kaiser_on_w(&mut bufs, 5.0);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
        // A
        group.throughput(Throughput::Bytes(bytes_unary_read_write(wh)));
        group.bench_with_input(
            BenchmarkId::new("a", format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.kaiser_on_a(&mut bufs, 5.0);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
        // B
        group.throughput(Throughput::Bytes(bytes_unary_read_write(wh)));
        group.bench_with_input(
            BenchmarkId::new("b", format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.kaiser_on_b(&mut bufs, 5.0);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
    }

    group.finish();
}

fn bench_add_loops_uniform(c: &mut Criterion) {
    let sizes = [128usize, 256, 512, 1024, 2048];
    let mut group = c.benchmark_group("add_loops_uniform");

    let loops = LoopParams {
        fwhm_min: 0.008,
        fwhm_max: 0.020,
        loop_strength: 0.85,
        seed: 77.0,
        time: 0.0,
    };

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // Seed weights with gaussian first (so loops add onto something).
        neat.init_weights_gauss(&mut bufs, 0.0, 0.10, 1.0, 0.12, 0.0, 0.02, 1234.0);

        // Warm-up
        neat.add_loops_uniform(&mut bufs, loops);
        black_box(bufs.read_y(&neat));

        group.throughput(Throughput::Bytes(bytes_unary_read_write(wh * EDGES)));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.add_loops_uniform(&mut bufs, loops);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
    }

    group.finish();
}

fn bench_fill_indices_uniform(c: &mut Criterion) {
    let sizes = [128usize, 256, 512, 1024, 2048];
    let mut group = c.benchmark_group("fill_indices_uniform");

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // Warm-up
        neat.init_sparse_indices_uniform(&mut bufs, 2025.0);
        black_box(bufs.read_y(&neat));

        // Pure write of EDGES*WH u32
        let bytes = (wh * EDGES * 4) as u64;
        group.throughput(Throughput::Bytes(bytes));
        group.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.init_sparse_indices_uniform(&mut bufs, 2025.0);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
    }

    group.finish();
}

fn bench_step_sparse(c: &mut Criterion) {
    let sizes = [128usize, 256, 512, 1024, 2048];

    // ---- Local (single-edge + east neighbor) configuration
    let mut group_local = c.benchmark_group("step_sparse_uaf/local");

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // x := ones, a := ones, b := zeros
        bufs.upload_x(&neat, &ones(wh));
        bufs.upload_a(&neat, &ones(wh));
        bufs.upload_b(&neat, &zeros(wh));

        // local weights: pick edge=E (3) => 1.0; others 0.0
        let w_local = make_local_weights(w, h, EDGES, 3);
        bufs.upload_w(&neat, &w_local);

        // indices: for edge 3, east neighbor (wrap)
        let idx_east = make_idx_east(w, h, EDGES, 3);
        bufs.upload_idx(&neat, &idx_east);

        // Warm-up + sync
        neat.sparse_uaf(&mut bufs);
        black_box(bufs.read_y(&neat));

        group_local.throughput(Throughput::Bytes(bytes_step_sparse(wh, EDGES)));
        group_local.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.sparse_uaf(&mut bufs);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
    }
    group_local.finish();

    // ---- Global (dense random weights + uniform indices) configuration
    let mut group_global = c.benchmark_group("step_sparse_uaf/global");

    for &n in &sizes {
        let (w, h) = (n, n);
        let wh = w * h;

        let neat = Neat::new(GridCfg::new(w as u32, h as u32));
        let mut bufs = neat.alloc_buffers();

        // x := ones, a := ones, b := zeros
        bufs.upload_x(&neat, &ones(wh));
        bufs.upload_a(&neat, &ones(wh));
        bufs.upload_b(&neat, &zeros(wh));

        // dense global weights in [-0.5, 0.5]
        let w_global = make_global_weights(w, h, EDGES);
        bufs.upload_w(&neat, &w_global);

        // uniform random indices
        neat.init_sparse_indices_uniform(&mut bufs, 2025.0);

        // Warm-up + sync
        neat.sparse_uaf(&mut bufs);
        black_box(bufs.read_y(&neat));

        group_global.throughput(Throughput::Bytes(bytes_step_sparse(wh, EDGES)));
        group_global.bench_with_input(
            BenchmarkId::from_parameter(format!("{n}x{n}")),
            &n,
            |b, &_n| {
                b.iter(|| {
                    neat.sparse_uaf(&mut bufs);
                    black_box(bufs.read_y(&neat));
                })
            },
        );
    }
    group_global.finish();
}

criterion_group!(
    benches,
    bench_init_weights_gauss,
    bench_kaiser,
    bench_add_loops_uniform,
    bench_fill_indices_uniform,
    bench_step_sparse
);
criterion_main!(benches);
