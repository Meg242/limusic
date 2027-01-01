// LIMUSIC: Renderer-level tile damage tracking for DX11 scissor partial
// repaint and DXGI `Present1` dirty rectangles.
//!
//! Divides the window into `64x64` physical pixel tiles and folds an
//! order-sensitive, field-by-field 64-bit hash of every visible primitive into
//! the tiles it touches. Comparing against the last successfully presented
//! frame produces:
//! - [`DamagePlan::Unchanged`]: skip both drawing and `Present1`,
//! - [`DamagePlan::Partial`]: up to 4 strictly non-overlapping `RECT`s covering
//!   every changed tile, for `ID3D11DeviceContext1::ClearView`, hardware
//!   scissor clipping, and `IDXGISwapChain1::Present1`,
//! - [`DamagePlan::Full`]: full-frame clear, draw, and `Present` on resize,
//!   device loss, atlas eviction, paths/scroll layers, or >80% damaged area.

use std::hash::Hasher as _;

use collections::FxHasher;
use gpui::{
    AtlasTextureId, AtlasTile, Bounds, ContentMask, Corners, Edges, Hsla, PaddedBool32,
    PolychromeSprite, PrimitiveBatch, Quad, ScaledPixels, Scene, Shadow, TransformationMatrix,
    Underline, WindowBackgroundAppearance,
};
use smallvec::SmallVec;
use windows::Win32::Foundation::RECT;

use crate::fast::dynamic_textures;
use crate::fast::rounded_clip;

pub(crate) const TILE_SIZE: u32 = 64;
const MAX_DIRTY_RECTS: usize = 4;
/// Fall back to a full frame only when the coalesced dirty rects exceed 80% of
/// the window area (e.g. full-page scroll), keeping lyrics column glides (~40%)
/// on the partial path.
const FULL_FALLBACK_PCT: u64 = 80;
/// 1-pixel AA margin around clipped primitive bounds so fractional edges never
/// leave stale fringe pixels in an adjacent tile.
pub(crate) const AA_MARGIN: f32 = 1.0;

#[derive(Debug, PartialEq)]
pub(crate) enum DamagePlan {
    Unchanged,
    Partial(SmallVec<[RECT; MAX_DIRTY_RECTS]>),
    Full,
}

#[derive(Default)]
pub(crate) struct DamageTracker {
    width: u32,
    height: u32,
    cols: usize,
    rows: usize,
    background_appearance: Option<WindowBackgroundAppearance>,
    atlas_epoch: u64,
    prev_tiles: Vec<u64>,
    curr_tiles: Vec<u64>,
    dirty_flags: Vec<bool>,
    bfs_queue: Vec<usize>,
    force_full: bool,
    pending_commit: bool,
}

impl DamageTracker {
    pub(crate) fn new() -> Self {
        Self {
            force_full: true,
            ..Default::default()
        }
    }

    /// Marks the next draw as requiring a full-frame render and full `Present`.
    pub(crate) fn invalidate(&mut self) {
        self.force_full = true;
        self.pending_commit = false;
    }

    /// Computes what changed between `scene` and the last successfully
    /// presented frame. Call [`Self::commit`] only after `Present`/`Present1`
    /// returns `S_OK`; otherwise call [`Self::invalidate`].
    pub(crate) fn plan(
        &mut self,
        scene: &Scene,
        width: u32,
        height: u32,
        background_appearance: WindowBackgroundAppearance,
        atlas_epoch: u64,
    ) -> DamagePlan {
        self.pending_commit = false;
        if width == 0 || height == 0 {
            self.force_full = true;
            return DamagePlan::Full;
        }

        let cols = width.div_ceil(TILE_SIZE) as usize;
        let rows = height.div_ceil(TILE_SIZE) as usize;
        let tile_count = cols * rows;

        let baseline_valid = !self.force_full
            && self.width == width
            && self.height == height
            && self.background_appearance == Some(background_appearance)
            && self.atlas_epoch == atlas_epoch
            && self.prev_tiles.len() == tile_count;

        self.width = width;
        self.height = height;
        self.cols = cols;
        self.rows = rows;
        self.background_appearance = Some(background_appearance);
        self.atlas_epoch = atlas_epoch;

        // If the scene uses features that bypass our hash model (vector paths,
        // scroll layer tiles, or native surfaces), render full-frame and do not
        // trust `curr_tiles` as a partial baseline for the next frame.
        if has_unsupported_features(scene) {
            self.force_full = true;
            return DamagePlan::Full;
        }

        self.curr_tiles.clear();
        self.curr_tiles.resize(tile_count, 0);
        let ctx = HashCtx {
            width: width as f32,
            height: height as f32,
            cols,
            rows,
        };
        hash_scene(scene, 0, None, &ctx, &mut self.curr_tiles);
        self.pending_commit = true;

        if !baseline_valid {
            return DamagePlan::Full;
        }

        self.dirty_flags.clear();
        self.dirty_flags.resize(tile_count, false);
        let mut any_dirty = false;
        for i in 0..tile_count {
            if self.curr_tiles[i] != self.prev_tiles[i] {
                self.dirty_flags[i] = true;
                any_dirty = true;
            }
        }
        if !any_dirty {
            self.pending_commit = false;
            return DamagePlan::Unchanged;
        }

        let rects = coalesce_dirty_rects(
            &mut self.dirty_flags,
            &mut self.bfs_queue,
            cols,
            rows,
            width as i32,
            height as i32,
        );
        if rects.is_empty() {
            self.pending_commit = false;
            return DamagePlan::Unchanged;
        }

        let dirty_area: u64 = rects.iter().map(rect_area).sum();
        let total_area = u64::from(width) * u64::from(height);
        if dirty_area.saturating_mul(100) > total_area.saturating_mul(FULL_FALLBACK_PCT) {
            return DamagePlan::Full;
        }

        DamagePlan::Partial(rects)
    }

    /// Commits the planned frame's tile hashes after a `S_OK` presentation.
    pub(crate) fn commit(&mut self) {
        if self.pending_commit {
            std::mem::swap(&mut self.prev_tiles, &mut self.curr_tiles);
            self.force_full = false;
            self.pending_commit = false;
        } else {
            self.force_full = true;
        }
    }
}

pub(crate) fn has_unsupported_features(scene: &Scene) -> bool {
    if !scene.paths.is_empty() || !scene.surfaces.is_empty() {
        return true;
    }
    for frame in &scene.layers.frames {
        if frame.tile_size != 0 {
            return true;
        }
        if let Some(child) = frame.content.scene()
            && has_unsupported_features(child)
        {
            return true;
        }
    }
    false
}

pub(crate) struct HashCtx {
    pub(crate) width: f32,
    pub(crate) height: f32,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
}

fn hash_scene(
    scene: &Scene,
    clip_hash: u64,
    clip_bounds: Option<[f32; 4]>,
    ctx: &HashCtx,
    tiles: &mut [u64],
) {
    for batch in scene.batches() {
        match batch {
            PrimitiveBatch::Shadows(range) => {
                for shadow in &scene.shadows[range] {
                    let h = hash_shadow(shadow, clip_hash);
                    if let Some(rect) = shadow_rect(shadow, clip_bounds, ctx) {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::Quads(range) => {
                for quad in &scene.quads[range] {
                    let h = hash_quad(quad, clip_hash);
                    if let Some(rect) =
                        clipped_rect(quad.bounds, quad.content_mask, clip_bounds, ctx)
                    {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::Underlines(range) => {
                for ul in &scene.underlines[range] {
                    let h = hash_underline(ul, clip_hash);
                    if let Some(rect) = clipped_rect(ul.bounds, ul.content_mask, clip_bounds, ctx) {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                for sp in &scene.monochrome_sprites[range] {
                    let h = hash_mono_or_subpixel(
                        3,
                        texture_id,
                        &sp.tile,
                        sp.bounds,
                        sp.content_mask,
                        sp.color,
                        sp.transformation,
                        clip_hash,
                    );
                    if let Some(rect) = transformed_rect(
                        sp.bounds,
                        sp.transformation,
                        sp.content_mask,
                        clip_bounds,
                        ctx,
                    ) {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                for sp in &scene.subpixel_sprites[range] {
                    let h = hash_mono_or_subpixel(
                        4,
                        texture_id,
                        &sp.tile,
                        sp.bounds,
                        sp.content_mask,
                        sp.color,
                        sp.transformation,
                        clip_hash,
                    );
                    if let Some(rect) = transformed_rect(
                        sp.bounds,
                        sp.transformation,
                        sp.content_mask,
                        clip_bounds,
                        ctx,
                    ) {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                if let Some(group) = rounded_clip::group(scene, texture_id) {
                    if let Some(child) = group.content.scene() {
                        let radii_bg = child
                            .layers
                            .frames
                            .iter()
                            .find(|f| f.key.0 == u32::MAX)
                            .map(|f| f.background);
                        for sp in &scene.polychrome_sprites[range] {
                            let child_clip_hash =
                                hash_rounded_clip(clip_hash, sp.bounds, sp.corner_radii, radii_bg);
                            let next_clip =
                                rounded_clip_rect(sp.bounds, clip_bounds, ctx.width, ctx.height);
                            if let Some(next_clip) = next_clip {
                                hash_scene(child, child_clip_hash, Some(next_clip), ctx, tiles);
                            }
                        }
                    }
                    continue;
                }
                let dyn_gen = dynamic_textures::generation(texture_id).unwrap_or(0);
                for sp in &scene.polychrome_sprites[range] {
                    let h = hash_polychrome(texture_id, dyn_gen, sp, clip_hash);
                    if let Some(rect) = clipped_rect(sp.bounds, sp.content_mask, clip_bounds, ctx) {
                        fold_rect(tiles, ctx, rect, h);
                    }
                }
            }
            PrimitiveBatch::Paths(_) | PrimitiveBatch::Surfaces(_) => {}
        }
    }
}

#[inline]
fn fold_rect(tiles: &mut [u64], ctx: &HashCtx, rect: [f32; 4], prim_hash: u64) {
    let x0 = ((rect[0].floor() as i32).max(0) as u32 / TILE_SIZE) as usize;
    let y0 = ((rect[1].floor() as i32).max(0) as u32 / TILE_SIZE) as usize;
    let x1 = (((rect[2].ceil() as i32).max(1) - 1) as u32 / TILE_SIZE) as usize;
    let y1 = (((rect[3].ceil() as i32).max(1) - 1) as u32 / TILE_SIZE) as usize;
    let x1 = x1.min(ctx.cols - 1);
    let y1 = y1.min(ctx.rows - 1);
    for ty in y0..=y1 {
        let row = ty * ctx.cols;
        for tx in x0..=x1 {
            let slot = &mut tiles[row + tx];
            *slot = slot.rotate_left(13).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ prim_hash;
        }
    }
}

#[inline]
pub(crate) fn intersect_f32(a: [f32; 4], b: [f32; 4]) -> Option<[f32; 4]> {
    let l = a[0].max(b[0]);
    let t = a[1].max(b[1]);
    let r = a[2].min(b[2]);
    let bot = a[3].min(b[3]);
    (r > l && bot > t).then_some([l, t, r, bot])
}

#[inline]
pub(crate) fn rounded_clip_rect(
    bounds: Bounds<ScaledPixels>,
    clip_bounds: Option<[f32; 4]>,
    width: f32,
    height: f32,
) -> Option<[f32; 4]> {
    let sb = [
        (bounds.origin.x.0 - AA_MARGIN).max(0.0),
        (bounds.origin.y.0 - AA_MARGIN).max(0.0),
        (bounds.right().0 + AA_MARGIN).min(width),
        (bounds.bottom().0 + AA_MARGIN).min(height),
    ];
    if sb[2] <= sb[0] || sb[3] <= sb[1] {
        return None;
    }
    match clip_bounds {
        Some(cb) => intersect_f32(cb, sb),
        None => Some(sb),
    }
}

#[inline]
pub(crate) fn rect_mask(r: [f32; 4], rects: &[RECT]) -> u8 {
    let mut mask = 0u8;
    for (i, rect) in rects.iter().enumerate().take(8) {
        if r[0] < rect.right as f32
            && r[2] > rect.left as f32
            && r[1] < rect.bottom as f32
            && r[3] > rect.top as f32
        {
            mask |= 1u8 << i;
        }
    }
    mask
}

#[inline]
fn finalize_rect(
    raw: [f32; 4],
    mask: ContentMask<ScaledPixels>,
    clip_bounds: Option<[f32; 4]>,
    ctx: &HashCtx,
) -> Option<[f32; 4]> {
    let m = [
        mask.bounds.origin.x.0,
        mask.bounds.origin.y.0,
        mask.bounds.right().0,
        mask.bounds.bottom().0,
    ];
    let mut r = intersect_f32(raw, m)?;
    if let Some(cb) = clip_bounds {
        r = intersect_f32(r, cb)?;
    }
    let expanded = [
        (r[0] - AA_MARGIN).max(0.0),
        (r[1] - AA_MARGIN).max(0.0),
        (r[2] + AA_MARGIN).min(ctx.width),
        (r[3] + AA_MARGIN).min(ctx.height),
    ];
    (expanded[2] > expanded[0] && expanded[3] > expanded[1]).then_some(expanded)
}

#[inline]
pub(crate) fn clipped_rect(
    bounds: Bounds<ScaledPixels>,
    mask: ContentMask<ScaledPixels>,
    clip_bounds: Option<[f32; 4]>,
    ctx: &HashCtx,
) -> Option<[f32; 4]> {
    let raw = [
        bounds.origin.x.0,
        bounds.origin.y.0,
        bounds.right().0,
        bounds.bottom().0,
    ];
    finalize_rect(raw, mask, clip_bounds, ctx)
}

#[inline]
pub(crate) fn shadow_rect(
    shadow: &Shadow,
    clip_bounds: Option<[f32; 4]>,
    ctx: &HashCtx,
) -> Option<[f32; 4]> {
    let pad = (shadow.blur_radius.0.abs() * 3.0).ceil();
    let raw = if shadow.inset != 0 {
        [
            shadow.element_bounds.origin.x.0,
            shadow.element_bounds.origin.y.0,
            shadow.element_bounds.right().0,
            shadow.element_bounds.bottom().0,
        ]
    } else {
        [
            shadow.bounds.origin.x.0 - pad,
            shadow.bounds.origin.y.0 - pad,
            shadow.bounds.right().0 + pad,
            shadow.bounds.bottom().0 + pad,
        ]
    };
    finalize_rect(raw, shadow.content_mask, clip_bounds, ctx)
}

#[inline]
pub(crate) fn transformed_rect(
    bounds: Bounds<ScaledPixels>,
    tm: TransformationMatrix,
    mask: ContentMask<ScaledPixels>,
    clip_bounds: Option<[f32; 4]>,
    ctx: &HashCtx,
) -> Option<[f32; 4]> {
    let x0 = bounds.origin.x.0;
    let y0 = bounds.origin.y.0;
    let x1 = bounds.right().0;
    let y1 = bounds.bottom().0;
    let raw = if tm == TransformationMatrix::unit() {
        [x0, y0, x1, y1]
    } else {
        let m = tm.rotation_scale;
        let t = tm.translation;
        let corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)];
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for (x, y) in corners {
            let tx = m[0][0] * x + m[0][1] * y + t[0];
            let ty = m[1][0] * x + m[1][1] * y + t[1];
            min_x = min_x.min(tx);
            min_y = min_y.min(ty);
            max_x = max_x.max(tx);
            max_y = max_y.max(ty);
        }
        [min_x, min_y, max_x, max_y]
    };
    finalize_rect(raw, mask, clip_bounds, ctx)
}

#[inline]
fn hash_f32(v: f32, h: &mut FxHasher) {
    h.write_u32(if v == 0.0 { 0 } else { v.to_bits() });
}

#[inline]
fn hash_bounds(b: Bounds<ScaledPixels>, h: &mut FxHasher) {
    hash_f32(b.origin.x.0, h);
    hash_f32(b.origin.y.0, h);
    hash_f32(b.size.width.0, h);
    hash_f32(b.size.height.0, h);
}

#[inline]
fn hash_corners(c: Corners<ScaledPixels>, h: &mut FxHasher) {
    hash_f32(c.top_left.0, h);
    hash_f32(c.top_right.0, h);
    hash_f32(c.bottom_right.0, h);
    hash_f32(c.bottom_left.0, h);
}

#[inline]
fn hash_edges(e: Edges<ScaledPixels>, h: &mut FxHasher) {
    hash_f32(e.top.0, h);
    hash_f32(e.right.0, h);
    hash_f32(e.bottom.0, h);
    hash_f32(e.left.0, h);
}

#[inline]
fn hash_hsla(c: Hsla, h: &mut FxHasher) {
    hash_f32(c.h, h);
    hash_f32(c.s, h);
    hash_f32(c.l, h);
    hash_f32(c.a, h);
}

#[inline]
fn hash_texture_id(id: AtlasTextureId, h: &mut FxHasher) {
    h.write_u32(id.index);
    h.write_u8(id.kind as u8);
}

#[inline]
fn hash_tile(tile: &AtlasTile, h: &mut FxHasher) {
    hash_texture_id(tile.texture_id, h);
    h.write_u32(tile.tile_id.0);
    h.write_i32(tile.bounds.origin.x.0);
    h.write_i32(tile.bounds.origin.y.0);
    h.write_i32(tile.bounds.size.width.0);
    h.write_i32(tile.bounds.size.height.0);
}

fn hash_shadow(s: &Shadow, clip_hash: u64) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(0);
    h.write_u64(clip_hash);
    hash_f32(s.blur_radius.0, &mut h);
    hash_bounds(s.bounds, &mut h);
    hash_corners(s.corner_radii, &mut h);
    hash_bounds(s.content_mask.bounds, &mut h);
    hash_hsla(s.color, &mut h);
    hash_bounds(s.element_bounds, &mut h);
    hash_corners(s.element_corner_radii, &mut h);
    h.write_u32(s.inset);
    h.finish()
}

fn hash_quad(q: &Quad, clip_hash: u64) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(1);
    h.write_u64(clip_hash);
    h.write_u8(q.border_style as u8);
    hash_bounds(q.bounds, &mut h);
    hash_bounds(q.content_mask.bounds, &mut h);
    q.background.hash_into(&mut h);
    hash_hsla(q.border_color, &mut h);
    hash_corners(q.corner_radii, &mut h);
    hash_edges(q.border_widths, &mut h);
    h.finish()
}

fn hash_underline(u: &Underline, clip_hash: u64) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(2);
    h.write_u64(clip_hash);
    hash_bounds(u.bounds, &mut h);
    hash_bounds(u.content_mask.bounds, &mut h);
    hash_hsla(u.color, &mut h);
    hash_f32(u.thickness.0, &mut h);
    h.write_u8(u8::from(u.wavy == PaddedBool32::from(true)));
    h.finish()
}

#[allow(clippy::too_many_arguments)]
fn hash_mono_or_subpixel(
    kind: u8,
    texture_id: AtlasTextureId,
    tile: &AtlasTile,
    bounds: Bounds<ScaledPixels>,
    mask: ContentMask<ScaledPixels>,
    color: Hsla,
    tm: TransformationMatrix,
    clip_hash: u64,
) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(kind);
    h.write_u64(clip_hash);
    hash_texture_id(texture_id, &mut h);
    hash_tile(tile, &mut h);
    hash_bounds(bounds, &mut h);
    hash_bounds(mask.bounds, &mut h);
    hash_hsla(color, &mut h);
    hash_f32(tm.rotation_scale[0][0], &mut h);
    hash_f32(tm.rotation_scale[0][1], &mut h);
    hash_f32(tm.rotation_scale[1][0], &mut h);
    hash_f32(tm.rotation_scale[1][1], &mut h);
    hash_f32(tm.translation[0], &mut h);
    hash_f32(tm.translation[1], &mut h);
    h.finish()
}

fn hash_polychrome(
    texture_id: AtlasTextureId,
    dyn_gen: u64,
    sp: &PolychromeSprite,
    clip_hash: u64,
) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(5);
    h.write_u64(clip_hash);
    hash_texture_id(texture_id, &mut h);
    h.write_u64(dyn_gen);
    hash_tile(&sp.tile, &mut h);
    h.write_u8(u8::from(sp.grayscale == PaddedBool32::from(true)));
    hash_f32(sp.opacity, &mut h);
    hash_bounds(sp.bounds, &mut h);
    hash_bounds(sp.content_mask.bounds, &mut h);
    hash_corners(sp.corner_radii, &mut h);
    h.finish()
}

fn hash_rounded_clip(
    parent_hash: u64,
    bounds: Bounds<ScaledPixels>,
    horizontal: Corners<ScaledPixels>,
    vertical: Option<gpui::Rgba>,
) -> u64 {
    let mut h = FxHasher::default();
    h.write_u8(6);
    h.write_u64(parent_hash);
    hash_bounds(bounds, &mut h);
    hash_corners(horizontal, &mut h);
    if let Some(v) = vertical {
        hash_f32(v.r, &mut h);
        hash_f32(v.g, &mut h);
        hash_f32(v.b, &mut h);
        hash_f32(v.a, &mut h);
    }
    h.finish()
}

#[inline]
fn rect_area(r: &RECT) -> u64 {
    let w = (r.right - r.left).max(0) as u64;
    let h = (r.bottom - r.top).max(0) as u64;
    w * h
}

#[inline]
fn rects_overlap(a: &RECT, b: &RECT) -> bool {
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
}

#[inline]
fn rect_union(a: &RECT, b: &RECT) -> RECT {
    RECT {
        left: a.left.min(b.left),
        top: a.top.min(b.top),
        right: a.right.max(b.right),
        bottom: a.bottom.max(b.bottom),
    }
}

/// Groups dirty tiles into at most `MAX_DIRTY_RECTS` strictly non-overlapping
/// `RECT`s clamped to `[0, width] x [0, height]`.
fn coalesce_dirty_rects(
    dirty: &mut [bool],
    queue: &mut Vec<usize>,
    cols: usize,
    rows: usize,
    width: i32,
    height: i32,
) -> SmallVec<[RECT; MAX_DIRTY_RECTS]> {
    let mut rects: Vec<RECT> = Vec::new();
    let tile = TILE_SIZE as i32;

    for idx in 0..dirty.len() {
        if !dirty[idx] {
            continue;
        }
        dirty[idx] = false;
        queue.clear();
        queue.push(idx);
        let mut min_x = usize::MAX;
        let mut min_y = usize::MAX;
        let mut max_x = 0usize;
        let mut max_y = 0usize;

        while let Some(cur) = queue.pop() {
            let cx = cur % cols;
            let cy = cur / cols;
            min_x = min_x.min(cx);
            min_y = min_y.min(cy);
            max_x = max_x.max(cx);
            max_y = max_y.max(cy);

            if cx > 0 && dirty[cur - 1] {
                dirty[cur - 1] = false;
                queue.push(cur - 1);
            }
            if cx + 1 < cols && dirty[cur + 1] {
                dirty[cur + 1] = false;
                queue.push(cur + 1);
            }
            if cy > 0 && dirty[cur - cols] {
                dirty[cur - cols] = false;
                queue.push(cur - cols);
            }
            if cy + 1 < rows && dirty[cur + cols] {
                dirty[cur + cols] = false;
                queue.push(cur + cols);
            }
        }

        let r = RECT {
            left: (min_x as i32 * tile).min(width),
            top: (min_y as i32 * tile).min(height),
            right: ((max_x as i32 + 1) * tile).min(width),
            bottom: ((max_y as i32 + 1) * tile).min(height),
        };
        if r.right > r.left && r.bottom > r.top {
            rects.push(r);
        }
    }

    // Merge overlapping pairs first, then reduce count to <= MAX_DIRTY_RECTS by
    // merging the pair that wastes the least extra area.
    loop {
        let mut overlap_pair = None;
        'outer: for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                if rects_overlap(&rects[i], &rects[j]) {
                    overlap_pair = Some((i, j));
                    break 'outer;
                }
            }
        }
        let merge_pair = if let Some(pair) = overlap_pair {
            Some(pair)
        } else if rects.len() > MAX_DIRTY_RECTS {
            let mut best = None;
            let mut best_waste = u64::MAX;
            for i in 0..rects.len() {
                for j in (i + 1)..rects.len() {
                    let u = rect_union(&rects[i], &rects[j]);
                    let waste = rect_area(&u).saturating_sub(rect_area(&rects[i]) + rect_area(&rects[j]));
                    if waste < best_waste {
                        best_waste = waste;
                        best = Some((i, j));
                    }
                }
            }
            best
        } else {
            None
        };

        let Some((i, j)) = merge_pair else {
            break;
        };
        rects[i] = rect_union(&rects[i], &rects[j]);
        rects.swap_remove(j);
    }

    SmallVec::from_vec(rects)
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        AtlasTextureKind, Background, DevicePixels, MonochromeSprite, Point, Size, TileId, point,
        size,
    };

    fn scaled_bounds(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(y)),
            size: size(ScaledPixels(w), ScaledPixels(h)),
        }
    }

    fn quad_at(x: f32, y: f32, w: f32, h: f32, color: Hsla) -> Quad {
        Quad {
            order: 0,
            border_style: gpui::BorderStyle::Solid,
            bounds: scaled_bounds(x, y, w, h),
            content_mask: ContentMask {
                bounds: scaled_bounds(0., 0., 1920., 1080.),
            },
            background: Background::from(color),
            border_color: Hsla::transparent_black(),
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    fn scene_with_quads(quads: &[Quad]) -> Scene {
        let mut s = Scene::default();
        for q in quads {
            s.insert_primitive(*q);
        }
        s.finish();
        s
    }

    #[test]
    fn identical_scene_produces_unchanged() {
        let mut tracker = DamageTracker::new();
        let s = scene_with_quads(&[quad_at(10., 10., 100., 50., gpui::red())]);
        assert_eq!(
            tracker.plan(&s, 1920, 1080, WindowBackgroundAppearance::Opaque, 0),
            DamagePlan::Full
        );
        tracker.commit();
        assert_eq!(
            tracker.plan(&s, 1920, 1080, WindowBackgroundAppearance::Opaque, 0),
            DamagePlan::Unchanged
        );
    }

    #[test]
    fn moved_quad_damages_both_old_and_new_tiles() {
        let mut tracker = DamageTracker::new();
        let s1 = scene_with_quads(&[
            quad_at(0., 0., 1920., 1080., gpui::black()),
            quad_at(100., 100., 50., 40., gpui::red()),
        ]);
        assert_eq!(
            tracker.plan(&s1, 1920, 1080, WindowBackgroundAppearance::Opaque, 0),
            DamagePlan::Full
        );
        tracker.commit();

        let s2 = scene_with_quads(&[
            quad_at(0., 0., 1920., 1080., gpui::black()),
            quad_at(1000., 600., 50., 40., gpui::red()),
        ]);
        let DamagePlan::Partial(rects) =
            tracker.plan(&s2, 1920, 1080, WindowBackgroundAppearance::Opaque, 0)
        else {
            panic!("expected partial damage");
        };
        assert_eq!(rects.len(), 2, "two disjoint regions: {rects:?}");
        assert!(!rects_overlap(&rects[0], &rects[1]));
        let covers = |x: i32, y: i32| {
            rects
                .iter()
                .any(|r| r.left <= x && x < r.right && r.top <= y && y < r.bottom)
        };
        assert!(covers(120, 120), "old location must be damaged");
        assert!(covers(1020, 620), "new location must be damaged");
    }

    #[test]
    fn z_order_swap_marks_overlapping_tiles_dirty() {
        let mut tracker = DamageTracker::new();
        let a = quad_at(100., 100., 100., 100., gpui::red());
        let b = quad_at(150., 150., 100., 100., gpui::blue());
        let s1 = scene_with_quads(&[a, b]);
        assert_eq!(
            tracker.plan(&s1, 1920, 1080, WindowBackgroundAppearance::Opaque, 0),
            DamagePlan::Full
        );
        tracker.commit();

        let s2 = scene_with_quads(&[b, a]);
        let DamagePlan::Partial(rects) =
            tracker.plan(&s2, 1920, 1080, WindowBackgroundAppearance::Opaque, 0)
        else {
            panic!("expected partial damage on z-order swap");
        };
        assert!(
            rects
                .iter()
                .any(|r| r.left <= 160 && 160 < r.right && r.top <= 160 && 160 < r.bottom)
        );
    }

    #[test]
    fn shadow_blur_tail_is_covered_in_damage() {
        let mut tracker = DamageTracker::new();
        let mut s1 = Scene::default();
        s1.insert_primitive(quad_at(0., 0., 1920., 1080., gpui::black()));
        s1.finish();
        assert_eq!(
            tracker.plan(&s1, 1920, 1080, WindowBackgroundAppearance::Opaque, 0),
            DamagePlan::Full
        );
        tracker.commit();

        let mut s2 = Scene::default();
        s2.insert_primitive(quad_at(0., 0., 1920., 1080., gpui::black()));
        s2.insert_primitive(Shadow {
            order: 0,
            blur_radius: ScaledPixels(50.0),
            bounds: scaled_bounds(400., 400., 100., 100.),
            corner_radii: Corners::default(),
            content_mask: ContentMask {
                bounds: scaled_bounds(0., 0., 1920., 1080.),
            },
            color: gpui::black(),
            element_bounds: scaled_bounds(400., 400., 100., 100.),
            element_corner_radii: Corners::default(),
            inset: 0,
            pad: 0,
        });
        s2.finish();

        let DamagePlan::Partial(rects) =
            tracker.plan(&s2, 1920, 1080, WindowBackgroundAppearance::Opaque, 0)
        else {
            panic!("expected partial damage for shadow");
        };
        // 3 * blur_radius = 150px outside [400, 500] => reaches [250, 650]
        let covers = |x: i32, y: i32| {
            rects
                .iter()
                .any(|r| r.left <= x && x < r.right && r.top <= y && y < r.bottom)
        };
        assert!(covers(260, 450), "left blur tail must be covered");
        assert!(covers(640, 450), "right blur tail must be covered");
    }

    #[test]
    fn transformed_sprite_bounds_cover_translated_target() {
        let mut tracker = DamageTracker::new();
        let s1 = scene_with_quads(&[quad_at(0., 0., 1920., 1080., gpui::black())]);
        tracker.plan(&s1, 1920, 1080, WindowBackgroundAppearance::Opaque, 0);
        tracker.commit();

        let mut s2 = Scene::default();
        s2.insert_primitive(quad_at(0., 0., 1920., 1080., gpui::black()));
        s2.insert_primitive(MonochromeSprite {
            order: 0,
            pad: 0,
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: AtlasTextureKind::Monochrome,
                },
                tile_id: TileId(1),
                padding: 0,
                bounds: Bounds {
                    origin: Point::new(DevicePixels(0), DevicePixels(0)),
                    size: Size::new(DevicePixels(16), DevicePixels(16)),
                },
            },
            bounds: scaled_bounds(10., 10., 20., 20.),
            content_mask: ContentMask {
                bounds: scaled_bounds(0., 0., 1920., 1080.),
            },
            color: gpui::white(),
            transformation: TransformationMatrix::unit()
                .translate(point(ScaledPixels(800.), ScaledPixels(400.))),
        });
        s2.finish();

        let DamagePlan::Partial(rects) =
            tracker.plan(&s2, 1920, 1080, WindowBackgroundAppearance::Opaque, 0)
        else {
            panic!("expected partial damage");
        };
        assert!(
            rects
                .iter()
                .any(|r| r.left <= 815 && 815 < r.right && r.top <= 415 && 415 < r.bottom),
            "transformed glyph location must be damaged: {rects:?}"
        );
    }

    #[test]
    fn coalescer_caps_at_four_non_overlapping_rects() {
        let mut dirty = vec![false; 30 * 17];
        // 6 separated dirty tiles across the screen
        for (x, y) in [(1, 1), (5, 1), (10, 1), (15, 8), (20, 8), (25, 14)] {
            dirty[y * 30 + x] = true;
        }
        let mut queue = Vec::new();
        let rects = coalesce_dirty_rects(&mut dirty, &mut queue, 30, 17, 1920, 1080);
        assert!(rects.len() <= MAX_DIRTY_RECTS);
        for i in 0..rects.len() {
            for j in (i + 1)..rects.len() {
                assert!(!rects_overlap(&rects[i], &rects[j]));
            }
        }
    }

    #[test]
    fn atlas_eviction_or_uncommitted_present_forces_full() {
        let mut tracker = DamageTracker::new();
        let s = scene_with_quads(&[quad_at(10., 10., 100., 50., gpui::red())]);
        assert_eq!(
            tracker.plan(&s, 1920, 1080, WindowBackgroundAppearance::Opaque, 1),
            DamagePlan::Full
        );
        // Not committed (e.g. DXGI_STATUS_OCCLUDED) => next frame must still be Full.
        tracker.invalidate();
        assert_eq!(
            tracker.plan(&s, 1920, 1080, WindowBackgroundAppearance::Opaque, 1),
            DamagePlan::Full
        );
        tracker.commit();
        // Atlas eviction epoch bumped => Full.
        assert_eq!(
            tracker.plan(&s, 1920, 1080, WindowBackgroundAppearance::Opaque, 2),
            DamagePlan::Full
        );
    }
}
