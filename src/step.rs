use cubecl::prelude::*;

/// Sparse weighted convolution with UAF gate:
/// y[i] = tanh( (Σ_e w[e,i] * x[idx[e,i]]) / (Σ_e |w[e,i]| + ε) * a[i] + b[i] )
///
/// - `idx`: EDGES × WH u32 indices into `x` (global sampling allowed).
/// - `w`  : EDGES × WH weights per connection.
/// - `a,b`: per-pixel gate/bias.
/// - `y`  : output per-pixel.
///
/// EDGES is const=8; we unroll for numerical stability and to avoid dynamic loops.
#[cube(launch_unchecked)]
pub fn sparse_uaf(
    x: &Array<Line<f32>>,
    idx: &Array<u32>,
    w: &Array<Line<f32>>,
    a: &Array<Line<f32>>,
    b: &Array<Line<f32>>,
    y: &mut Array<Line<f32>>,
    width: u32,
    height: u32,
) {
    if ABSOLUTE_POS < x.len() {
        let i = ABSOLUTE_POS;
        let wh = width * height;

        // Edge plane offsets as u32 expand-elements
        let e0: u32 = 0u32.into();
        let e1: u32 = 1u32.into();
        let e2: u32 = 2u32.into();
        let e3: u32 = 3u32.into();
        let e4: u32 = 4u32.into();
        let e5: u32 = 5u32.into();
        let e6: u32 = 6u32.into();
        let e7: u32 = 7u32.into();

        let mut acc  = Line::new(0.0f32);
        let mut norm = Line::new(0.0f32);

        // Manually unrolled 8-way fan-in
        {
            let j = e0 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e1 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e2 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e3 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e4 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e5 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e6 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }
        {
            let j = e7 * wh + i;
            let wv = w[j];
            let s  = idx[j];
            acc  = acc + wv * x[s];
            norm = norm + Line::abs(wv);
        }

        let z  = acc / (norm + Line::new(1e-6f32));
        let av = a[i];
        let bv = b[i];
        y[i] = Line::tanh(z * av + bv);
    }
}
