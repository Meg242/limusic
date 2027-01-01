// Modified by Longbridge for gpui-fast.
//! A frame's batches drawn with state set only when it changes.
//!
//! Upstream's `DirectXRenderer::render` draws each batch through its
//! `PipelineState`, which binds the whole pipeline, the sampler and the
//! texture, and maps the batch constant buffer, for every batch; each path
//! batch also collects its vertices and sprites into new `Vec`s. This draws
//! the same batches in the same order with the same draws, but binds through
//! [`DrawState`], which skips what is already bound, collects path vertices
//! and sprites into buffers kept from frame to frame, and uploads parent and
//! rounded-clip child scenes in a single pass per frame.
//!
//! Upstream's loop still runs while a graphics debugger such as PIX captures
//! the frame, so that each batch keeps its labeled event.

use std::ops::Range;
use std::slice;

use anyhow::{Context as _, Result};
use collections::FxHashMap;
use gpui::{
    AtlasTextureId, MonochromeSprite, Path, PolychromeSprite, PrimitiveBatch, Quad, ScaledPixels,
    Scene, Shadow, SubpixelSprite, Underline,
};
use windows::Win32::{
    Foundation::RECT,
    Graphics::{
        Direct3D::{D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP},
        Direct3D11::{
            ID3D11Buffer, ID3D11Device, ID3D11DeviceContext, ID3D11RenderTargetView,
            ID3D11SamplerState, ID3D11ShaderResourceView, ID3D11Texture2D,
        },
    },
};

use crate::directx_renderer::{
    DirectXGlobalElements, DirectXRenderPipelines, DirectXResources, PathRasterizationSprite,
    PathSprite, PipelineState, RENDER_TARGET_FORMAT,
};
use crate::fast::draw_state::DrawState;
use crate::fast::globals::UploadedGlobals;
use crate::fast::layers::{TileCache, composite};
use crate::{DirectXAtlas, DirectXRenderer};

/// Base offsets into the single-pass uploaded instance buffers for one `Scene`.
#[derive(Clone, Copy, Default)]
struct SceneOffsets {
    shadows: usize,
    quads: usize,
    underlines: usize,
    mono: usize,
    subpixel: usize,
    poly: usize,
}

/// One draw or clip-stack operation produced by partial-frame culling.
enum CulledOp {
    PushClip(crate::fast::rounded_clip::Clip),
    PopClip,
    Shadows {
        range: Range<usize>,
        mask: u8,
    },
    Quads {
        range: Range<usize>,
        mask: u8,
    },
    Underlines {
        range: Range<usize>,
        mask: u8,
    },
    Mono {
        texture_id: AtlasTextureId,
        range: Range<usize>,
        mask: u8,
    },
    Subpixel {
        texture_id: AtlasTextureId,
        range: Range<usize>,
        mask: u8,
    },
    Poly {
        texture_id: AtlasTextureId,
        range: Range<usize>,
        mask: u8,
    },
}

/// Reusable staging buffers for concatenating a parent `Scene` and all nested
/// rounded-clip child scenes into one GPU buffer upload per pipeline per frame,
/// and for storing culled partial-frame batches and clip ops.
#[derive(Default)]
struct UploadScratch {
    shadows: Vec<Shadow>,
    quads: Vec<Quad>,
    underlines: Vec<Underline>,
    mono: Vec<MonochromeSprite>,
    subpixel: Vec<SubpixelSprite>,
    poly: Vec<PolychromeSprite>,
    offsets: FxHashMap<usize, SceneOffsets>,
    ops: Vec<CulledOp>,
}

impl UploadScratch {
    fn clear(&mut self) {
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.mono.clear();
        self.subpixel.clear();
        self.poly.clear();
        self.offsets.clear();
        self.ops.clear();
    }

    fn collect_culled(
        &mut self,
        scene: &Scene,
        clip_bounds: Option<[f32; 4]>,
        ctx: &crate::fast::damage::HashCtx,
        rects: &[RECT],
    ) {
        use crate::fast::damage;
        for batch in scene.batches() {
            match batch {
                PrimitiveBatch::Shadows(range) => {
                    let start = self.shadows.len();
                    let mut mask = 0u8;
                    for shadow in &scene.shadows[range] {
                        if let Some(r) = damage::shadow_rect(shadow, clip_bounds, ctx) {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.shadows.push(*shadow);
                                mask |= m;
                            }
                        }
                    }
                    if self.shadows.len() > start {
                        self.ops.push(CulledOp::Shadows {
                            range: start..self.shadows.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::Quads(range) => {
                    let start = self.quads.len();
                    let mut mask = 0u8;
                    for quad in &scene.quads[range] {
                        if let Some(r) =
                            damage::clipped_rect(quad.bounds, quad.content_mask, clip_bounds, ctx)
                        {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.quads.push(*quad);
                                mask |= m;
                            }
                        }
                    }
                    if self.quads.len() > start {
                        self.ops.push(CulledOp::Quads {
                            range: start..self.quads.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    let start = self.underlines.len();
                    let mut mask = 0u8;
                    for ul in &scene.underlines[range] {
                        if let Some(r) =
                            damage::clipped_rect(ul.bounds, ul.content_mask, clip_bounds, ctx)
                        {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.underlines.push(*ul);
                                mask |= m;
                            }
                        }
                    }
                    if self.underlines.len() > start {
                        self.ops.push(CulledOp::Underlines {
                            range: start..self.underlines.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                    let start = self.mono.len();
                    let mut mask = 0u8;
                    for sp in &scene.monochrome_sprites[range] {
                        if let Some(r) = damage::transformed_rect(
                            sp.bounds,
                            sp.transformation,
                            sp.content_mask,
                            clip_bounds,
                            ctx,
                        ) {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.mono.push(sp.clone());
                                mask |= m;
                            }
                        }
                    }
                    if self.mono.len() > start {
                        self.ops.push(CulledOp::Mono {
                            texture_id,
                            range: start..self.mono.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                    let start = self.subpixel.len();
                    let mut mask = 0u8;
                    for sp in &scene.subpixel_sprites[range] {
                        if let Some(r) = damage::transformed_rect(
                            sp.bounds,
                            sp.transformation,
                            sp.content_mask,
                            clip_bounds,
                            ctx,
                        ) {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.subpixel.push(sp.clone());
                                mask |= m;
                            }
                        }
                    }
                    if self.subpixel.len() > start {
                        self.ops.push(CulledOp::Subpixel {
                            texture_id,
                            range: start..self.subpixel.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                    if let Some(group) = crate::fast::rounded_clip::group(scene, texture_id) {
                        for sp in &scene.polychrome_sprites[range] {
                            let Some(next_clip) = damage::rounded_clip_rect(
                                sp.bounds,
                                clip_bounds,
                                ctx.width,
                                ctx.height,
                            ) else {
                                continue;
                            };
                            if damage::rect_mask(next_clip, rects) == 0 {
                                continue;
                            }
                            let Some((clip, child)) =
                                crate::fast::rounded_clip::clip_from_group(group, sp)
                            else {
                                continue;
                            };
                            self.ops.push(CulledOp::PushClip(clip));
                            let ops_before = self.ops.len();
                            self.collect_culled(child, Some(next_clip), ctx, rects);
                            if self.ops.len() == ops_before {
                                // No descendant primitive intersects any dirty rect:
                                // skip binding/unbinding `b2` completely.
                                self.ops.pop();
                            } else {
                                self.ops.push(CulledOp::PopClip);
                            }
                        }
                        continue;
                    }
                    let start = self.poly.len();
                    let mut mask = 0u8;
                    for sp in &scene.polychrome_sprites[range] {
                        if let Some(r) =
                            damage::clipped_rect(sp.bounds, sp.content_mask, clip_bounds, ctx)
                        {
                            let m = damage::rect_mask(r, rects);
                            if m != 0 {
                                self.poly.push(sp.clone());
                                mask |= m;
                            }
                        }
                    }
                    if self.poly.len() > start {
                        self.ops.push(CulledOp::Poly {
                            texture_id,
                            range: start..self.poly.len(),
                            mask,
                        });
                    }
                }
                PrimitiveBatch::Paths(_) | PrimitiveBatch::Surfaces(_) => {}
            }
        }
    }

    fn collect(&mut self, scene: &Scene) {
        let key = scene as *const Scene as usize;
        if self.offsets.contains_key(&key) {
            return;
        }
        let offsets = SceneOffsets {
            shadows: self.shadows.len(),
            quads: self.quads.len(),
            underlines: self.underlines.len(),
            mono: self.mono.len(),
            subpixel: self.subpixel.len(),
            poly: self.poly.len(),
        };
        self.offsets.insert(key, offsets);
        self.shadows.extend_from_slice(&scene.shadows);
        self.quads.extend_from_slice(&scene.quads);
        self.underlines.extend_from_slice(&scene.underlines);
        self.mono.extend_from_slice(&scene.monochrome_sprites);
        self.subpixel.extend_from_slice(&scene.subpixel_sprites);
        self.poly.extend_from_slice(&scene.polychrome_sprites);

        if scene.layers.frames.is_empty() {
            return;
        }
        for batch in scene.batches() {
            if let PrimitiveBatch::PolychromeSprites { texture_id, .. } = batch
                && let Some(group) = crate::fast::rounded_clip::group(scene, texture_id)
                && let Some(child) = group.content.scene()
            {
                self.collect(child);
            }
        }
    }

    fn offsets_for(&self, scene: &Scene) -> SceneOffsets {
        self.offsets
            .get(&(scene as *const Scene as usize))
            .copied()
            .unwrap_or_default()
    }
}

/// The renderer's gpui-fast state, kept from frame to frame.
#[derive(Default)]
pub(crate) struct FrameState {
    pub(crate) globals: UploadedGlobals,
    pub(crate) state: DrawState,
    path_vertices: Vec<PathRasterizationSprite>,
    path_sprites: Vec<PathSprite>,
    uploads: UploadScratch,
    /// The scroll layer tiles the frames composite.
    pub(crate) layers: TileCache,
    pub(crate) rounded_masks: crate::fast::rounded_clip::Masks,
}

/// The Direct3D objects a scene is drawn with.
pub(crate) struct Target<'a> {
    pub(crate) device: &'a ID3D11Device,
    pub(crate) device_context: &'a ID3D11DeviceContext,
    pub(crate) atlas: &'a DirectXAtlas,
    pub(crate) globals: &'a DirectXGlobalElements,
    /// What the frame's paths are drawn through; `None` for targets that
    /// never draw paths.
    pub(crate) paths: Option<PathTargets<'a>>,
}

/// The render target a frame's paths are drawn into and upstream's path
/// intermediate textures they are rasterized through: the window's, from its
/// [`DirectXResources`], or ones the layer pixel tests make for their target.
#[derive(Clone, Copy)]
pub(crate) struct PathTargets<'a> {
    pub(crate) render_target_view: &'a Option<ID3D11RenderTargetView>,
    pub(crate) intermediate_texture: &'a ID3D11Texture2D,
    pub(crate) intermediate_srv: &'a Option<ID3D11ShaderResourceView>,
    pub(crate) msaa_texture: &'a ID3D11Texture2D,
    pub(crate) msaa_view: &'a Option<ID3D11RenderTargetView>,
}

impl<'a> PathTargets<'a> {
    pub(crate) fn of(resources: &'a DirectXResources) -> Self {
        PathTargets {
            render_target_view: &resources.render_target_view,
            intermediate_texture: &resources.path_intermediate_texture,
            intermediate_srv: &resources.path_intermediate_srv,
            msaa_texture: &resources.path_intermediate_msaa_texture,
            msaa_view: &resources.path_intermediate_msaa_view,
        }
    }
}

/// Draws `scene`'s batches in place of `DirectXRenderer::render`'s loop,
/// uploading all parent and rounded-clip child instances in one pass.
/// Returns `false`, having drawn nothing, when a graphics debugger is
/// capturing and upstream's labeled loop should run instead; that loop
/// cannot draw layer tiles, so a scene compositing them is drawn here
/// regardless.
pub(crate) fn draw_batches(
    renderer: &mut DirectXRenderer,
    scene: &Scene,
    scissor_rects: Option<&[RECT]>,
) -> Result<bool> {
    let devices = renderer.devices.as_ref().context("devices missing")?;
    let capturing = devices
        .annotation
        .as_ref()
        .is_some_and(|annotation| unsafe { annotation.GetStatus().as_bool() });
    if capturing && scene.layers.frames.is_empty() && scissor_rects.is_none() {
        return Ok(false);
    }
    let resources = renderer.resources.as_ref().context("resources missing")?;
    let target = Target {
        device: &devices.device,
        device_context: &devices.device_context,
        atlas: &renderer.atlas,
        globals: &renderer.globals,
        paths: Some(PathTargets::of(resources)),
    };
    draw_scene_scissored(
        &target,
        &mut renderer.pipelines,
        &mut renderer.fast_frame,
        scene,
        scissor_rects,
    )?;
    Ok(true)
}

/// Uploads `scene`'s instances directly to the pipelines' buffers, as
/// `DirectXRenderer::upload_scene_buffers` does.
pub(crate) fn upload(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    scene: &Scene,
) -> Result<()> {
    let (device, context) = (target.device, target.device_context);
    if !scene.shadows.is_empty() {
        pipelines
            .shadow_pipeline
            .update_buffer(device, context, &scene.shadows)?;
    }
    if !scene.quads.is_empty() {
        pipelines
            .quad_pipeline
            .update_buffer(device, context, &scene.quads)?;
    }
    if !scene.underlines.is_empty() {
        pipelines
            .underline_pipeline
            .update_buffer(device, context, &scene.underlines)?;
    }
    if !scene.monochrome_sprites.is_empty() {
        pipelines
            .mono_sprites
            .update_buffer(device, context, &scene.monochrome_sprites)?;
    }
    if !scene.subpixel_sprites.is_empty() {
        pipelines
            .subpixel_sprites
            .update_buffer(device, context, &scene.subpixel_sprites)?;
    }
    if !scene.polychrome_sprites.is_empty() {
        pipelines
            .poly_sprites
            .update_buffer(device, context, &scene.polychrome_sprites)?;
    }
    Ok(())
}

fn has_rounded_clips(scene: &Scene) -> bool {
    scene.layers.frames.iter().any(|frame| frame.tile_size == 0)
}

fn upload_scratch(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    uploads: &UploadScratch,
) -> Result<()> {
    let (device, context) = (target.device, target.device_context);
    if !uploads.shadows.is_empty() {
        pipelines
            .shadow_pipeline
            .update_buffer(device, context, &uploads.shadows)?;
    }
    if !uploads.quads.is_empty() {
        pipelines
            .quad_pipeline
            .update_buffer(device, context, &uploads.quads)?;
    }
    if !uploads.underlines.is_empty() {
        pipelines
            .underline_pipeline
            .update_buffer(device, context, &uploads.underlines)?;
    }
    if !uploads.mono.is_empty() {
        pipelines
            .mono_sprites
            .update_buffer(device, context, &uploads.mono)?;
    }
    if !uploads.subpixel.is_empty() {
        pipelines
            .subpixel_sprites
            .update_buffer(device, context, &uploads.subpixel)?;
    }
    if !uploads.poly.is_empty() {
        pipelines
            .poly_sprites
            .update_buffer(device, context, &uploads.poly)?;
    }
    Ok(())
}

fn upload_scene_tree(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
) -> Result<()> {
    if !has_rounded_clips(scene) {
        frame.uploads.offsets.clear();
        return upload(target, pipelines, scene);
    }
    frame.uploads.clear();
    frame.uploads.collect(scene);
    upload_scratch(target, pipelines, &frame.uploads)
}

/// Uploads and draws `scene`'s batches into the render target bound on the
/// device context.
pub(crate) fn draw_scene(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
) -> Result<()> {
    draw_scene_scissored(target, pipelines, frame, scene, None)
}

pub(crate) fn draw_scene_scissored(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
    scissor_rects: Option<&[RECT]>,
) -> Result<()> {
    if let Some(rects) = scissor_rects
        && !rects.is_empty()
        && rects.len() <= 8
        && !crate::fast::damage::has_unsupported_features(scene)
    {
        return draw_scene_culled(target, pipelines, frame, scene, rects);
    }
    upload_scene_tree(target, pipelines, frame, scene)?;
    frame.state.forget();
    crate::fast::rounded_clip::unbind(target, &mut frame.rounded_masks)?;
    if let Some([rect]) = scissor_rects {
        unsafe {
            target
                .device_context
                .RSSetScissorRects(Some(slice::from_ref(rect)));
        }
    }
    let result = draw_scene_masked(target, pipelines, frame, scene, scissor_rects);
    let _ = crate::fast::rounded_clip::unbind(target, &mut frame.rounded_masks);
    result
}

fn draw_scene_culled(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
    rects: &[RECT],
) -> Result<()> {
    let max_w = rects.iter().map(|r| r.right).max().unwrap_or(0).max(1) as f32;
    let max_h = rects.iter().map(|r| r.bottom).max().unwrap_or(0).max(1) as f32;
    let ctx = crate::fast::damage::HashCtx {
        width: max_w,
        height: max_h,
        cols: 1,
        rows: 1,
    };
    frame.uploads.clear();
    frame.uploads.collect_culled(scene, None, &ctx, rects);
    if frame.uploads.ops.is_empty() {
        return Ok(());
    }
    upload_scratch(target, pipelines, &frame.uploads)?;
    frame.state.forget();
    crate::fast::rounded_clip::unbind(target, &mut frame.rounded_masks)?;
    if let [rect] = rects {
        unsafe {
            target
                .device_context
                .RSSetScissorRects(Some(slice::from_ref(rect)));
        }
    }

    let batch_params = target
        .globals
        .batch_params_buffer
        .as_ref()
        .context("batch params buffer missing")?;
    let device_context = target.device_context;
    let multi_rects = (rects.len() > 1).then_some(rects);

    let result = (|| -> Result<()> {
        let FrameState {
            state,
            uploads,
            rounded_masks,
            ..
        } = frame;
        for op in &uploads.ops {
            match *op {
                CulledOp::PushClip(clip) => {
                    crate::fast::rounded_clip::push_clip(target, rounded_masks, clip)?;
                }
                CulledOp::PopClip => {
                    crate::fast::rounded_clip::pop_clip(target, rounded_masks)?;
                }
                CulledOp::Shadows { ref range, mask } => {
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.shadow_pipeline,
                        range.start,
                        range.len(),
                        None,
                        mask,
                    )?;
                }
                CulledOp::Quads { ref range, mask } => {
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.quad_pipeline,
                        range.start,
                        range.len(),
                        None,
                        mask,
                    )?;
                }
                CulledOp::Underlines { ref range, mask } => {
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.underline_pipeline,
                        range.start,
                        range.len(),
                        None,
                        mask,
                    )?;
                }
                CulledOp::Mono {
                    texture_id,
                    ref range,
                    mask,
                } => {
                    let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                        continue;
                    };
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.mono_sprites,
                        range.start,
                        range.len(),
                        Some(&view),
                        mask,
                    )?;
                }
                CulledOp::Subpixel {
                    texture_id,
                    ref range,
                    mask,
                } => {
                    let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                        continue;
                    };
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.subpixel_sprites,
                        range.start,
                        range.len(),
                        Some(&view),
                        mask,
                    )?;
                }
                CulledOp::Poly {
                    texture_id,
                    ref range,
                    mask,
                } => {
                    let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                        continue;
                    };
                    let mut draw = Draw {
                        device_context,
                        state,
                        batch_params,
                        sampler: &target.globals.sampler,
                        multi_rects,
                    };
                    draw.instances_masked(
                        &pipelines.poly_sprites,
                        range.start,
                        range.len(),
                        Some(&view),
                        mask,
                    )?;
                }
            }
        }
        Ok(())
    })();
    let _ = crate::fast::rounded_clip::unbind(target, &mut frame.rounded_masks);
    result.with_context(|| scene_too_large(scene))
}

pub(crate) fn draw_scene_masked(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    scene: &Scene,
    scissor_rects: Option<&[RECT]>,
) -> Result<()> {
    let batch_params = target
        .globals
        .batch_params_buffer
        .as_ref()
        .context("batch params buffer missing")?;
    let device_context = target.device_context;
    let offsets = frame.uploads.offsets_for(scene);
    // When there is a single scissor rect, it is already bound once before
    // `draw_scene_masked`; only multi-rect frames rebind per batch.
    let multi_rects = scissor_rects.filter(|rects| rects.len() > 1);

    for batch in scene.batches() {
        if let PrimitiveBatch::PolychromeSprites {
            texture_id,
            ref range,
        } = batch
            && let Some(group) = crate::fast::rounded_clip::group(scene, texture_id)
        {
            for index in range.clone() {
                crate::fast::rounded_clip::draw_group(
                    target,
                    pipelines,
                    frame,
                    group,
                    &scene.polychrome_sprites[index],
                    scissor_rects,
                )?;
            }
            continue;
        }
        let FrameState {
            state,
            path_vertices,
            path_sprites,
            layers,
            ..
        } = frame;
        let mut draw = Draw {
            device_context,
            state,
            batch_params,
            sampler: &target.globals.sampler,
            multi_rects,
        };
        match batch {
            PrimitiveBatch::Shadows(range) => draw.instances(
                &pipelines.shadow_pipeline,
                offsets.shadows + range.start,
                range.len(),
                None,
            ),
            PrimitiveBatch::Quads(range) => draw.instances(
                &pipelines.quad_pipeline,
                offsets.quads + range.start,
                range.len(),
                None,
            ),
            PrimitiveBatch::Paths(range) => {
                let paths = &scene.paths[range];
                if paths.is_empty() {
                    continue;
                }
                let Some(targets) = &target.paths else {
                    // Layer tiles never hold paths (spec §5.6).
                    debug_assert!(false, "paths drawn into a target without path textures");
                    continue;
                };
                rasterize_paths(
                    &mut draw,
                    target.device,
                    targets,
                    &mut pipelines.path_rasterization_pipeline,
                    path_vertices,
                    paths,
                )
                .and_then(|()| {
                    composite_paths(
                        &mut draw,
                        target.device,
                        targets,
                        &mut pipelines.path_sprite_pipeline,
                        path_sprites,
                        paths,
                    )
                })
            }
            PrimitiveBatch::Underlines(range) => draw.instances(
                &pipelines.underline_pipeline,
                offsets.underlines + range.start,
                range.len(),
                None,
            ),
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                // The atlas has released the texture; upstream skips the batch.
                let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                    continue;
                };
                let pipeline = &pipelines.mono_sprites;
                draw.instances(pipeline, offsets.mono + range.start, range.len(), Some(&view))
            }
            PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                // The atlas has released the texture; upstream skips the batch.
                let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                    continue;
                };
                let pipeline = &pipelines.subpixel_sprites;
                draw.instances(
                    pipeline,
                    offsets.subpixel + range.start,
                    range.len(),
                    Some(&view),
                )
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range }
                if composite::is_layer_texture(texture_id) =>
            {
                let sprites = &scene.polychrome_sprites;
                composite::tile_runs(sprites, range).try_for_each(|run| {
                    let Some(view) =
                        composite::texture_for_run(layers, texture_id, &sprites[run.clone()])
                    else {
                        return Ok(());
                    };
                    let pipeline = &pipelines.poly_sprites;
                    let sampler = std::mem::replace(&mut draw.sampler, layers.sampler());
                    let drawn = draw.instances(
                        pipeline,
                        offsets.poly + run.start,
                        run.len(),
                        Some(view),
                    );
                    draw.sampler = sampler;
                    drawn
                })
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                // The atlas has released the texture; upstream skips the batch.
                let Some([view]) = target.atlas.get_texture_view(texture_id) else {
                    continue;
                };
                let pipeline = &pipelines.poly_sprites;
                draw.instances(pipeline, offsets.poly + range.start, range.len(), Some(&view))
            }
            // Upstream draws nothing for surfaces on Windows either.
            PrimitiveBatch::Surfaces(_) => Ok(()),
        }
        .with_context(|| scene_too_large(scene))?;
    }
    Ok(())
}

/// What every batch's draw needs.
struct Draw<'a> {
    device_context: &'a ID3D11DeviceContext,
    state: &'a mut DrawState,
    batch_params: &'a ID3D11Buffer,
    sampler: &'a Option<ID3D11SamplerState>,
    multi_rects: Option<&'a [RECT]>,
}

impl Draw<'_> {
    /// Upstream's `PipelineState::draw_range` (and `draw_range_with_texture`
    /// when `texture` is given).
    fn instances<T>(
        &mut self,
        pipeline: &PipelineState<T>,
        first_instance: usize,
        instance_count: usize,
        texture: Option<&Option<ID3D11ShaderResourceView>>,
    ) -> Result<()> {
        self.instances_masked(pipeline, first_instance, instance_count, texture, u8::MAX)
    }

    fn instances_masked<T>(
        &mut self,
        pipeline: &PipelineState<T>,
        first_instance: usize,
        instance_count: usize,
        texture: Option<&Option<ID3D11ShaderResourceView>>,
        rect_mask: u8,
    ) -> Result<()> {
        if instance_count == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            first_instance + instance_count <= pipeline.buffer_size,
            "DirectX instance range exceeds the {} buffer",
            pipeline.label
        );
        let context = self.device_context;
        self.state
            .set_batch_start(context, self.batch_params, first_instance as u32)?;
        self.state
            .set_pipeline(context, pipeline, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
        if let Some(texture) = texture {
            self.state.set_texture(context, texture, self.sampler);
        }
        if let Some(rects) = self.multi_rects {
            for (i, rect) in rects.iter().enumerate() {
                if (rect_mask & (1u8 << i)) == 0 {
                    continue;
                }
                unsafe {
                    context.RSSetScissorRects(Some(slice::from_ref(rect)));
                    context.DrawInstanced(4, instance_count as u32, 0, 0);
                }
            }
        } else {
            unsafe { context.DrawInstanced(4, instance_count as u32, 0, 0) };
        }
        Ok(())
    }
}

/// Upstream's `DirectXRenderer::draw_paths_to_intermediate`.
fn rasterize_paths(
    draw: &mut Draw<'_>,
    device: &ID3D11Device,
    targets: &PathTargets<'_>,
    pipeline: &mut PipelineState<PathRasterizationSprite>,
    vertices: &mut Vec<PathRasterizationSprite>,
    paths: &[Path<ScaledPixels>],
) -> Result<()> {
    let context = draw.device_context;
    unsafe {
        context.ClearRenderTargetView(targets.msaa_view.as_ref().unwrap(), &[0.0; 4]);
        context.OMSetRenderTargets(Some(slice::from_ref(targets.msaa_view)), None);
    }
    draw.state.forget_views();

    vertices.clear();
    for path in paths {
        let bounds = path.clipped_bounds();
        vertices.extend(path.vertices.iter().map(|v| PathRasterizationSprite {
            xy_position: v.xy_position,
            st_position: v.st_position,
            color: path.color,
            bounds,
        }));
    }
    pipeline.update_buffer(device, context, vertices)?;
    draw.state
        .set_pipeline(context, pipeline, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    unsafe {
        context.DrawInstanced(vertices.len() as u32, 1, 0, 0);
        context.ResolveSubresource(
            targets.intermediate_texture,
            0,
            targets.msaa_texture,
            0,
            RENDER_TARGET_FORMAT,
        );
        context.OMSetRenderTargets(Some(slice::from_ref(targets.render_target_view)), None);
    }
    draw.state.forget_views();
    Ok(())
}

/// Upstream's `DirectXRenderer::draw_paths_from_intermediate`.
fn composite_paths(
    draw: &mut Draw<'_>,
    device: &ID3D11Device,
    targets: &PathTargets<'_>,
    pipeline: &mut PipelineState<PathSprite>,
    sprites: &mut Vec<PathSprite>,
    paths: &[Path<ScaledPixels>],
) -> Result<()> {
    let (Some(first_path), Some(last_path)) = (paths.first(), paths.last()) else {
        return Ok(());
    };

    // Each pixel must be copied only once, in case of transparent paths.
    // Paths of one draw order are disjoint and copied one by one; a batch
    // mixing draw orders is copied as one rect spanning all of them.
    sprites.clear();
    if last_path.order == first_path.order {
        sprites.extend(paths.iter().map(|path| PathSprite {
            bounds: path.clipped_bounds(),
        }));
    } else {
        let mut bounds = first_path.clipped_bounds();
        for path in &paths[1..] {
            bounds = bounds.union(&path.clipped_bounds());
        }
        sprites.push(PathSprite { bounds });
    }

    let context = draw.device_context;
    pipeline.update_buffer(device, context, sprites)?;
    draw.state
        .set_pipeline(context, pipeline, D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
    draw.state
        .set_texture(context, targets.intermediate_srv, draw.sampler);
    unsafe { context.DrawInstanced(4, sprites.len() as u32, 0, 0) };
    Ok(())
}

fn scene_too_large(scene: &Scene) -> String {
    format!(
        "scene too large:\
        {} paths, {} shadows, {} quads, {} underlines, {} mono, {} subpixel, {} poly, {} surfaces",
        scene.paths.len(),
        scene.shadows.len(),
        scene.quads.len(),
        scene.underlines.len(),
        scene.monochrome_sprites.len(),
        scene.subpixel_sprites.len(),
        scene.polychrome_sprites.len(),
        scene.surfaces.len(),
    )
}
