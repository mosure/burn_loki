#![recursion_limit = "256"]

use bevy::{
    prelude::*,
    color::palettes::css::GOLD,
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    render::texture::ImagePlugin,
    reflect::Reflect,
};
use bevy_burn::{BevyBurnBridgePlugin, BevyBurnHandle, BindingDirection};
// use bevy_inspector_egui::quick::WorldInspectorPlugin;
use bevy_pancam::{PanCam, PanCamPlugin};
use burn_core::tensor::{backend::Backend, Tensor};
use burn_wgpu::Wgpu;

use burn_loki::{GridCfg, LoopParams, Neat};

type BurnBackend = Wgpu<f32, i32>;

const SIZE: u32 = 512;
const VIZ_TAU_RISE: f32 = 0.15;
const VIZ_TAU_FALL: f32 = 0.70;

// ---------- Colormaps ----------
#[derive(Clone, Copy, PartialEq, Eq, Reflect)]
enum Colormap {
    Grayscale,
    Turbo,
    Inferno,
}

fn apply_colormap(cm: Colormap, v01: f32) -> [f32; 4] {
    match cm {
        Colormap::Grayscale => {
            let g = v01.clamp(0.0, 1.0);
            [g, g, g, 1.0]
        }
        Colormap::Turbo => {
            let [r, g, b] = turbo_rgb(v01);
            [r, g, b, 1.0]
        }
        Colormap::Inferno => {
            let [r, g, b] = inferno_rgb_approx(v01);
            [r, g, b, 1.0]
        }
    }
}

#[allow(clippy::excessive_precision)]
fn turbo_rgb(x: f32) -> [f32; 3] {
    let x = x.clamp(0.0, 1.0);
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x3 * x;
    let x5 = x4 * x;

    let r = 0.13572138
        + 4.61539260 * x
        - 42.66032258 * x2
        + 132.13108234 * x3
        - 152.94239396 * x4
        + 59.28637943 * x5;

    let g = 0.09140261
        + 2.19418839 * x
        + 4.84296658 * x2
        - 14.18503333 * x3
        + 4.27729857 * x4
        + 2.82956604 * x5;

    let b = 0.10667330
        + 10.02322648 * x
        - 79.86151611 * x2
        + 226.70083752 * x3
        - 249.55848305 * x4
        + 92.03323044 * x5;

    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

// Smooth compact approximation of Inferno
fn inferno_rgb_approx(x: f32) -> [f32; 3] {
    const STOPS: [(f32, f32, f32, f32); 7] = [
        (0.0,   0.001, 0.000, 0.013),
        (0.1,   0.072, 0.031, 0.173),
        (0.2,   0.221, 0.066, 0.279),
        (0.4,   0.498, 0.142, 0.327),
        (0.6,   0.779, 0.312, 0.255),
        (0.8,   0.976, 0.506, 0.086),
        (1.0,   0.988, 0.998, 0.645),
    ];
    let x = x.clamp(0.0, 1.0);
    let mut i0 = 0;
    for s in 1..STOPS.len() {
        if x <= STOPS[s].0 {
            i0 = s - 1;
            break;
        }
        i0 = STOPS.len() - 2;
    }
    let (x0, r0, g0, b0) = STOPS[i0];
    let (x1, r1, g1, b1) = STOPS[i0 + 1];
    let t = if x1 > x0 { (x - x0) / (x1 - x0) } else { 0.0 };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    [mix(r0, r1, t), mix(g0, g1, t), mix(b0, b1, t)]
}

// ---------- Inspector‑editable resources ----------
#[derive(Resource, PartialEq, Reflect, Clone)]
#[reflect(Resource)]
struct ViewerParams {
    index_sigma_px: f32,
    colormap: Colormap,
    loop_fwhm_min: f32,
    loop_fwhm_max: f32,
    loop_strength: f32,
    loop_seed: f32,
    loop_time: f32,
    beta_w: f32,
    beta_a: f32,
    beta_b: f32,
    reseed_indices: bool,
    seed_indices: f32,
}
impl Default for ViewerParams {
    fn default() -> Self {
        Self {
            index_sigma_px: 4.0,
            colormap: Colormap::Inferno,
            loop_fwhm_min: 0.004,
            loop_fwhm_max: 0.020,
            loop_strength: 0.95,
            loop_seed: 42.0,
            loop_time: 0.0,
            beta_w: 5.0,
            beta_a: 5.0,
            beta_b: 5.0,
            reseed_indices: true,
            seed_indices: 2024.0,
        }
    }
}


const W_MEAN: f32 = 4.0;
const W_STD: f32 = 2.0;
const A_MEAN: f32 = 6.0;
const A_STD: f32 = 2.0;
const B_MEAN: f32 = 0.0;
const B_STD: f32 = 0.01;


impl ViewerParams {
    fn to_loop_params(&self) -> LoopParams {
        LoopParams {
            fwhm_min: self.loop_fwhm_min,
            fwhm_max: self.loop_fwhm_max,
            loop_strength: self.loop_strength,
            seed: self.loop_seed,
            time: self.loop_time,
        }
    }
}

#[derive(Clone, Copy, Reflect, PartialEq, Eq)]
enum RenderMode {
    Magnitude, // y ∈ [-1,1] → [0,1]
    Delta,     // |y - y_prev| / 2 → [0,1]
}

#[derive(Resource, Reflect, Clone, Copy)]
#[reflect(Resource)]
struct RenderModeRes {
    mode: RenderMode,
}
impl Default for RenderModeRes {
    fn default() -> Self {
        Self { mode: RenderMode::Delta }
    }
}

#[derive(Resource, Reflect, Clone, Copy)]
#[reflect(Resource)]
struct StepConfig {
    target_hz: f32,          // max simulation steps per second
    max_steps_per_frame: u32 // cap to avoid blocking UI
}
impl Default for StepConfig {
    fn default() -> Self {
        Self { target_hz: 144.0, max_steps_per_frame: 1 }
    }
}

// ---------- Helpers ----------
#[inline]
fn prand01(i: u32) -> f32 {
    let x = i as f32;
    let s = (x * 0.017_213).sin()
        + (x * 0.113_019).cos()
        + (x * 0.071_311).sin() * 0.5
        + (x * 0.037_101).cos() * 0.25;
    0.5 + 0.5 * (s * 0.5).tanh()
}

fn values_to_rgba_f32(vals_01: &[f32], cm: Colormap) -> Vec<f32> {
    let mut out = vec![0.0f32; vals_01.len() * 4];
    for (i, &v) in vals_01.iter().enumerate() {
        let [r, g, b, a] = apply_colormap(cm, v);
        out[4 * i + 0] = r;
        out[4 * i + 1] = g;
        out[4 * i + 2] = b;
        out[4 * i + 3] = a;
    }
    out
}

fn rgba_to_tensor<B: Backend>(rgba: &[f32], w: usize, h: usize) -> Tensor<B, 3> {
    let t1 = Tensor::<B, 1>::from_data(rgba, &Default::default());
    t1.reshape([h, w, 4])
}

fn map_field_for_render(mode: RenderMode, y: &[f32], y_prev: Option<&[f32]>) -> Vec<f32> {
    match mode {
        RenderMode::Magnitude => y.iter().map(|&v| ((v + 1.0) * 0.5).clamp(0.0, 1.0)).collect(),
        RenderMode::Delta => {
            if let Some(prev) = y_prev {
                y.iter().zip(prev.iter())
                    .map(|(&a, &b)| ((a - b).abs() / 2.0).clamp(0.0, 1.0))
                    .collect()
            } else {
                vec![0.0; y.len()]
            }
        }
    }
}

// ---------- Conv state ----------
#[derive(Resource)]
struct SparseUafState {
    neat: Neat,
    bufs: burn_loki::Buffers,
    prev_y: Vec<f32>,
    step_accum: f32,
    viz_scale: f32,
}

impl SparseUafState {
    #[inline]
    fn step_once(&mut self) {
        // Borrow-splitting via raw ptrs to satisfy the borrow checker.
        let neat_ptr = &self.neat as *const Neat;
        let bufs_ptr = &mut self.bufs as *mut burn_loki::Buffers;
        unsafe { (*neat_ptr).sparse_uaf(&mut *bufs_ptr) };
    }

    #[inline]
    fn regen_indices(&mut self, radius_px: f32, seed: f32) {
        let neat_ptr = &self.neat as *const Neat;
        unsafe { (*neat_ptr).init_sparse_indices_local_gauss(&mut self.bufs, radius_px, seed) };
    }

    #[inline]
    fn reinit_wab(&mut self, p: &ViewerParams) {
        let neat_ptr = &self.neat as *const Neat;
        unsafe {
            (*neat_ptr).init_weights_gauss(
                &mut self.bufs,
                W_MEAN,
                W_STD,
                A_MEAN,
                A_STD,
                B_MEAN,
                B_STD,
                1234.0,
            );
            (*neat_ptr).kaiser_on_w(&mut self.bufs, p.beta_w);
            (*neat_ptr).kaiser_on_a(&mut self.bufs, p.beta_a);
            (*neat_ptr).kaiser_on_b(&mut self.bufs, p.beta_b);
            (*neat_ptr).add_loops_uniform(&mut self.bufs, p.to_loop_params());
        }
    }

    #[inline]
    fn read_y(&self) -> Vec<f32> {
        self.bufs.read_y(&self.neat)
    }

    #[inline]
    fn upload_x(&mut self, x: &[f32]) {
        self.bufs.upload_x(&self.neat, x);
    }
}

impl FromWorld for SparseUafState {
    fn from_world(world: &mut World) -> Self {
        let (w, h) = (SIZE, SIZE);
        let neat = Neat::new(GridCfg::new(w, h));
        let mut bufs = neat.alloc_buffers();
        let wh = (w * h) as usize;

        // seed input
        let mut x0 = vec![0.0f32; wh];
        for i in 0..wh as u32 {
            x0[i as usize] = (prand01(i.wrapping_mul(1_048_573)) - 0.5) * 0.05;
        }
        bufs.upload_x(&neat, &x0);

        // NEW: Gaussian-local sparse indices (σ in pixels)
        let params = world.resource::<ViewerParams>();
        neat.init_sparse_indices_local_gauss(&mut bufs, params.index_sigma_px, params.seed_indices);

        init_wab_with_params(&neat, &mut bufs, params);
        neat.sparse_uaf(&mut bufs);

        let prev_y = bufs.read_y(&neat);

        SparseUafState {
            neat,
            bufs,
            prev_y,
            step_accum: 0.0,
            viz_scale: 1.0,
        }
    }
}

fn init_wab_with_params(neat: &Neat, bufs: &mut burn_loki::Buffers, params: &ViewerParams) {
    neat.init_weights_gauss(
        bufs,
        W_MEAN,
        W_STD,
        A_MEAN,
        A_STD,
        B_MEAN,
        B_STD,
        1234.0,
    );
    neat.kaiser_on_w(bufs, params.beta_w);
    neat.kaiser_on_a(bufs, params.beta_a);
    neat.kaiser_on_b(bufs, params.beta_b);
    neat.add_loops_uniform(bufs, params.to_loop_params());
}

// ---------- Setup ----------
fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    state: Res<SparseUafState>,
    viewer: Res<ViewerParams>,
    render_mode: Res<RenderModeRes>,
) {
    // First frame
    let y = state.bufs.read_y(&state.neat);
    let (w, h) = (SIZE as usize, SIZE as usize);
    let vals_01 = map_field_for_render(render_mode.mode, &y, Some(&state.prev_y));
    let rgba = values_to_rgba_f32(&vals_01, viewer.colormap);
    let tensor = rgba_to_tensor::<BurnBackend>(&rgba, w, h);

    // Texture for sprite (world-space rendering)
    let bevy_image = images.add(Image::default());
    commands.spawn(BevyBurnHandle::<BurnBackend> {
        bevy_image: bevy_image.clone(),
        tensor,
        upload: true,
        direction: BindingDirection::BurnToBevy,
    });

    // Draw image as a sprite that we can pan/zoom over
    commands.spawn((
        Sprite {
            image: bevy_image.clone(),
            custom_size: Some(Vec2::new(SIZE as f32, SIZE as f32)),
            ..Default::default()
        },
        Transform::from_translation(Vec3::ZERO),
    ));

    // 2D camera with PanCam controls
    commands.spawn((
        Camera2d,
        PanCam::default(), // MMB pan, wheel zoom by default
    ));
}

// For change detection across frames (inspector edits)
#[derive(Resource, Clone)]
struct ViewerParamsLast(ViewerParams);

fn cache_viewer_params(mut commands: Commands, viewer: Res<ViewerParams>) {
    commands.insert_resource(ViewerParamsLast(viewer.clone()));
}

fn apply_viewer_param_changes(
    viewer: Res<ViewerParams>,
    mut viewer_last: ResMut<ViewerParamsLast>,
    mut state: ResMut<SparseUafState>,
) {
    // Rebuild indices if seed or sigma changed, or if user explicitly requested reseed.
    let indices_changed =
        viewer.reseed_indices ||
        (viewer.seed_indices != viewer_last.0.seed_indices) ||
        (viewer.index_sigma_px != viewer_last.0.index_sigma_px);

    if viewer.is_changed() || *viewer != viewer_last.0 {
        if indices_changed {
            state.regen_indices(viewer.index_sigma_px, viewer.seed_indices);
        }
        state.reinit_wab(&viewer);

        let cur = state.read_y();
        state.prev_y = cur;

        viewer_last.0 = viewer.clone();
    }
}

fn update_field(
    time: Res<Time>,
    step_cfg: Res<StepConfig>,
    render_mode: Res<RenderModeRes>,
    viewer: Res<ViewerParams>,
    mut handles: Query<&mut BevyBurnHandle<BurnBackend>>,
    mut state: ResMut<SparseUafState>,
) {
    let dt = time.delta_secs().max(0.0);
    state.step_accum += dt;

    let period = (1.0 / step_cfg.target_hz.max(1e-3)).max(1e-6);
    let mut did_step = false;

    let mut steps = 0u32;
    while state.step_accum >= period && steps < step_cfg.max_steps_per_frame {
        state.step_once();
        state.step_accum -= period;
        steps += 1;
        did_step = true;
    }

    if !did_step { return; }

    let y = state.read_y();
    state.upload_x(&y); // iterate

    // Smooth viz scale placeholder (kept for future palettes)
    let alpha_up = 1.0 - (-dt / VIZ_TAU_RISE).exp();
    let alpha_down = 1.0 - (-dt / VIZ_TAU_FALL).exp();
    let target = 1.0f32;
    let current = state.viz_scale.max(1e-3);
    state.viz_scale = if target > current {
        current * (1.0 - alpha_up) + target * alpha_up
    } else {
        current * (1.0 - alpha_down) + target * alpha_down
    };

    let vals_01 = map_field_for_render(render_mode.mode, &y, Some(&state.prev_y));
    let rgba = values_to_rgba_f32(&vals_01, viewer.colormap);
    state.prev_y = y;

    let tensor = rgba_to_tensor::<BurnBackend>(&rgba, SIZE as usize, SIZE as usize);
    for mut h in &mut handles {
        h.tensor = tensor.clone();
        h.upload = true;
    }
}

// ---------- FPS overlay ----------
#[derive(Component)]
struct FpsText;

fn fps_display_setup(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
) {
    let font: Handle<Font> = asset_server.load("fonts/Caveat-Medium.ttf");

    commands
        .spawn((
            Text("fps: ".to_string()),
            TextFont { font_size: 60.0, font: font.clone(), ..Default::default() },
            TextColor(Color::WHITE),
            Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(5.0),
                left: Val::Px(15.0),
                ..default()
            },
            ZIndex(2),
        ))
        .with_child((
            FpsText,
            TextColor(Color::Srgba(GOLD)),
            TextFont { font_size: 60.0, font, ..Default::default() },
            TextSpan::default(),
        ));
}

fn fps_update_system(diagnostics: Res<DiagnosticsStore>, mut query: Query<&mut TextSpan, With<FpsText>>) {
    for mut text in &mut query {
        if let Some(fps) = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS) {
            if let Some(value) = fps.smoothed() {
                **text = format!("{value:.2}");
            }
        }
    }
}

// ---------- App ----------
fn main() {
    App::new()
        .add_plugins((
            DefaultPlugins.set(ImagePlugin::default_nearest()),
            FrameTimeDiagnosticsPlugin::default(),
            BevyBurnBridgePlugin::<BurnBackend>::default(),
            // WorldInspectorPlugin::new(),
            PanCamPlugin::default(), // pan/zoom controls
        ))
        .register_type::<ViewerParams>()
        .register_type::<Colormap>()
        .register_type::<RenderModeRes>()
        .register_type::<RenderMode>()
        .register_type::<StepConfig>()
        .insert_resource(ViewerParams::default())
        .insert_resource(RenderModeRes::default())
        .insert_resource(StepConfig::default())
        .add_systems(Startup, cache_viewer_params)
        .init_resource::<SparseUafState>()
        .add_systems(Startup, (fps_display_setup, setup))
        .add_systems(Update, (fps_update_system, apply_viewer_param_changes, update_field))
        .run();
}
