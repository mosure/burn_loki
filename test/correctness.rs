#![recursion_limit = "256"]

//! Numerical correctness checks for burn_loki kernels, using only the public
//! Neat API (no direct CubeCL calls).

use burn_loki::{GridCfg, LoopParams, Neat, EDGES};

fn idx(x: usize, y: usize, w: usize) -> usize {
    y * w + x
}

fn approx_eq(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

#[test]
fn kaiser_exp_profile_matches_two_points() {
    // We test the Gaussian-type envelope used by apply_kaiser_2d by:
    //   1) initializing B = 1 everywhere,
    //   2) applying kaiser_on_b(beta),
    //   3) running a step with X=0, A=0 so Y = tanh(B_after).
    // Then we compare Y at the image center and at the left-edge mid row
    // against tanh(exp(-beta * r^2)) computed analytically.

    let (w, h) = (192u32, 96u32);
    let beta = 5.0f32;

    let neat = Neat::new(GridCfg::new(w, h));
    let mut bufs = neat.alloc_buffers();

    let wh = (w * h) as usize;

    // X = 0, A = 0 so Y = tanh(B)
    bufs.upload_x(&neat, &vec![0.0; wh]);
    bufs.upload_a(&neat, &vec![0.0; wh]);

    // B = 1, apply kaiser, then step
    bufs.upload_b(&neat, &vec![1.0; wh]);
    neat.kaiser_on_b(&mut bufs, beta);
    neat.sparse_uaf(&mut bufs);

    let y = bufs.read_y(&neat);

    // Center pixel
    let cx = (w / 2) as usize;
    let cy = (h / 2) as usize;
    let y_center = y[idx(cx, cy, w as usize)];
    let expected_center = 1.0f32.tanh(); // r = 0 -> exp(0)=1 -> tanh(1)
    assert!(
        approx_eq(y_center, expected_center, 2e-3),
        "center: got {}, expected {}",
        y_center,
        expected_center
    );

    // Edge pixel (left edge, mid row)
    let ex = 0usize;
    let ey = (h / 2) as usize;

    // r is computed with fx=(x - 0.5*w)/h, fy=(y - 0.5*h)/h
    let fx = ((ex as f32) - 0.5 * (w as f32)) / (h as f32);
    let fy = ((ey as f32) - 0.5 * (h as f32)) / (h as f32);
    let r2 = fx * fx + fy * fy;
    let k = (-beta * r2).exp();
    let expected_edge = k.tanh();

    let y_edge = y[idx(ex, ey, w as usize)];
    assert!(
        approx_eq(y_edge, expected_edge, 5e-3),
        "edge: got {}, expected {} (k={})",
        y_edge,
        expected_edge,
        k
    );
}

#[test]
fn edge_loops_are_deterministic_for_fixed_seed() {
    // Run add_loops_uniform twice on fresh weight buffers with the same params,
    // then propagate into Y using a simple step. The two Y results must match.

    let (w, h) = (128u32, 96u32);
    let neat = Neat::new(GridCfg::new(w, h));

    let params = LoopParams {
        fwhm_min: 0.008,
        fwhm_max: 0.020,
        loop_strength: 0.85,
        seed: 77.0,
        time: 1.234,
    };

    // First run
    let mut bufs1 = neat.alloc_buffers();
    let wh = (w * h) as usize;
    bufs1.upload_w(&neat, &vec![0.0; wh * EDGES]); // start from clean zero weights
    bufs1.upload_x(&neat, &vec![1.0; wh]); // simple source
    bufs1.upload_a(&neat, &vec![1.0; wh]);
    bufs1.upload_b(&neat, &vec![0.0; wh]);
    neat.init_sparse_indices_uniform(&mut bufs1, 2025.0); // deterministic indices

    neat.add_loops_uniform(&mut bufs1, params);
    neat.sparse_uaf(&mut bufs1);
    let y1 = bufs1.read_y(&neat);

    // Second run (fresh buffers)
    let mut bufs2 = neat.alloc_buffers();
    bufs2.upload_w(&neat, &vec![0.0; wh * EDGES]);
    bufs2.upload_x(&neat, &vec![1.0; wh]);
    bufs2.upload_a(&neat, &vec![1.0; wh]);
    bufs2.upload_b(&neat, &vec![0.0; wh]);
    neat.init_sparse_indices_uniform(&mut bufs2, 2025.0); // same indices/seed

    neat.add_loops_uniform(&mut bufs2, params);
    neat.sparse_uaf(&mut bufs2);
    let y2 = bufs2.read_y(&neat);

    assert_eq!(y1.len(), y2.len());
    for (i, (a, b)) in y1.iter().zip(y2.iter()).enumerate() {
        assert!(
            approx_eq(*a, *b, 1e-6),
            "determinism mismatch at {}: {} vs {}",
            i,
            a,
            b
        );
    }
}

#[test]
fn fill_gauss_matches_target_stats() {
    // Validate the Gaussian initializer statistically using a linearization:
    // Y = tanh(z A + 0) ≈ z A, for small z.
    // We choose constant X=z_scale and only one edge active, with indices
    // for that edge pointing to "self", so z=z_scale exactly.

    let (w, h) = (256u32, 256u32);
    let neat = Neat::new(GridCfg::new(w, h));
    let mut bufs = neat.alloc_buffers();

    let wh = (w * h) as usize;
    let mu = 0.0f32;
    let sigma = 0.30f32;
    let z_scale = 1e-3f32;

    // Fill A with Gaussian(mu, sigma); keep B = 0
    neat.init_weights_gauss(
        &mut bufs,
        0.0, 0.0,          // w not used here (will overwrite)
        mu, sigma,         // a parameters
        0.0, 0.0,          // b = 0
        1234.0,
    );

    // Build W so only one edge (we'll use edge 3) is 1; others 0.
    let mut w_host = vec![0.0f32; wh * EDGES];
    let e_edge = 3;
    for i in 0..wh {
        w_host[e_edge * wh + i] = 1.0;
    }
    bufs.upload_w(&neat, &w_host);

    // Indices: for that same edge, point to "self" (identity); others unused.
    let mut idx_host = vec![0u32; wh * EDGES];
    for i in 0..wh {
        idx_host[e_edge * wh + i] = i as u32; // self
    }
    bufs.upload_idx(&neat, &idx_host);

    // X is constant tiny z_scale; then z = x[idx_self] / |1| = z_scale
    bufs.upload_x(&neat, &vec![z_scale; wh]);

    // B = 0 (overwrite to be safe)
    bufs.upload_b(&neat, &vec![0.0; wh]);

    // Run one step: Y ≈ z_scale * A
    neat.sparse_uaf(&mut bufs);
    let y = bufs.read_y(&neat);

    // Estimate mean and std of A from Y
    let mean_y: f32 = y.iter().copied().sum::<f32>() / (y.len() as f32);
    let mean_a = mean_y / z_scale;

    let var_y: f32 = y
        .iter()
        .map(|v| {
            let d = *v - mean_y;
            d * d
        })
        .sum::<f32>()
        / (y.len() as f32);
    let std_y = var_y.sqrt();
    let std_a = std_y / z_scale;

    assert!(
        approx_eq(mean_a, mu, 0.02),
        "mean(A) {} vs target {}",
        mean_a,
        mu
    );
    assert!(
        (std_a - sigma).abs() <= 0.05, // conservative tolerance
        "std(A) {} vs target {}",
        std_a,
        sigma
    );
}

#[test]
fn step_grid_uses_east_neighbor_when_only_east_weight_is_one() {
    // W is zero except edge=East (we'll use edge index 3) = 1. X is a single delta at (0,0).
    // Indices for that edge point to the toroidal "east neighbor". Then only pixel (w-1, 0)
    // should see x_east=1 and produce tanh(1).

    let (w, h) = (64u32, 48u32);
    let neat = Neat::new(GridCfg::new(w, h));
    let mut bufs = neat.alloc_buffers();

    let w_usize = w as usize;
    let h_usize = h as usize;
    let wh = (w * h) as usize;

    // Build W for east-only = 1
    let mut w_host = vec![0.0f32; wh * EDGES];
    let e_east = 3;
    for i in 0..wh {
        w_host[e_east * wh + i] = 1.0;
    }
    bufs.upload_w(&neat, &w_host);

    // Indices: for edge=east, point to east neighbor with wrap.
    let mut idx_host = vec![0u32; wh * EDGES];
    for yi in 0..h_usize {
        for xi in 0..w_usize {
            let i = idx(xi, yi, w_usize);
            let xn = (xi + 1) % w_usize;
            idx_host[e_east * wh + i] = idx(xn, yi, w_usize) as u32;
        }
    }
    bufs.upload_idx(&neat, &idx_host);

    // X delta at (0,0)
    let mut x_host = vec![0.0f32; wh];
    x_host[idx(0, 0, w as usize)] = 1.0;
    bufs.upload_x(&neat, &x_host);

    // A = 1, B = 0
    bufs.upload_a(&neat, &vec![1.0; wh]);
    bufs.upload_b(&neat, &vec![0.0; wh]);

    neat.sparse_uaf(&mut bufs);
    let y = bufs.read_y(&neat);

    // Check: only (w-1, 0) has tanh(1), others ~ 0
    let expect_one_at = idx((w as usize) - 1, 0, w as usize);
    let t1 = 1.0f32.tanh();

    for i in 0..wh {
        if i == expect_one_at {
            assert!(
                approx_eq(y[i], t1, 1e-5),
                "expected tanh(1) at {}, got {}",
                i,
                y[i]
            );
        } else {
            assert!(
                approx_eq(y[i], 0.0, 1e-6),
                "expected 0 elsewhere at {}, got {}",
                i,
                y[i]
            );
        }
    }
}
