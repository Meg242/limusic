// Modified by Longbridge for gpui-fast.
//! Pixel tests of scroll layers on Direct3D 11: the same content drawn
//! directly and through layer tiles must come out byte for byte the same.
//!
//! [`Harness`] draws scenes without a window: it owns the objects the
//! renderer would, built by the renderer's own constructors, and draws
//! through `fast::frame` and `fast::layers::raster` as the renderer does,
//! into a texture it reads back. It runs on a hardware device, or on WARP
//! where there is none; where neither can be created the tests skip.

use std::borrow::Cow;
use std::rc::Rc;
use std::slice;

use anyhow::{Context as _, Result};
use gpui::{
    AtlasKey, AtlasTile, Bounds, ContentMask, Corners, DevicePixels, Edges, FontId, GlyphId, Hsla,
    ImageId, LayerFrame, LayerKey, MonochromeSprite, Path, PlatformAtlas, PolychromeSprite, Quad,
    RenderGlyphParams, RenderImageParams, Rgba, ScaledPixels, Scene, SceneLayers, Shadow, Size,
    SubpixelSprite, TileCoord, TransformationMatrix, Underline, layer_tile_id,
    layer_tile_texture_id, linear_color_stop, linear_gradient, point, px, rgba, size,
};
use windows::Win32::{
    Foundation::HMODULE,
    Graphics::{
        Direct3D::{
            D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP,
            D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
        },
        Direct3D11::{
            D3D11_BIND_RENDER_TARGET, D3D11_CPU_ACCESS_READ, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            D3D11_CULL_NONE, D3D11_FILL_SOLID, D3D11_MAP_READ, D3D11_MAPPED_SUBRESOURCE,
            D3D11_RASTERIZER_DESC, D3D11_SDK_VERSION, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
            D3D11_USAGE_STAGING, D3D11_VIEWPORT, D3D11CreateDevice, ID3D11Device,
            ID3D11DeviceContext, ID3D11Texture2D,
        },
        Dxgi::Common::DXGI_SAMPLE_DESC,
    },
};

use crate::DirectXAtlas;
use crate::directx_renderer::{
    DirectXGlobalElements, DirectXRenderPipelines, RENDER_TARGET_FORMAT,
    create_path_intermediate_msaa_texture_and_view, create_path_intermediate_texture,
};
use crate::fast::damage::{DamagePlan, DamageTracker};
use crate::fast::frame::{FrameState, PathTargets, Target, draw_scene_scissored};
use crate::fast::layers::TileCache;
use crate::fast::layers::raster::{clear_color, rasterize};
use crate::fast::layers::tile_cache::create_globals;

const TILE: u32 = 512;

#[cfg(feature = "test-support")]
#[path = "../../../../gpui/src/fast/rounded_clip_fixtures.rs"]
mod rounded_clip_tests;

#[cfg(feature = "test-support")]
#[gpui::test]
fn rounded_overflow_retained_child_follows_ancestor_clip(cx: &mut gpui::TestAppContext) {
    let mut harness = Harness::new().expect("retained clipping regression requires a GPU");
    rounded_clip_tests::retained_frames(cx, |scene, size| {
        harness.render(scene, size, rgba(0xffffffff))
    });
}

#[cfg(feature = "test-support")]
fn render_div_fixture(cx: &mut gpui::TestAppContext, build: fn() -> gpui::Div) -> (Vec<u8>, usize) {
    let mut harness =
        Harness::new().expect("rounded clipping regression requires Direct3D or WARP");
    rounded_clip_tests::render_with(cx, build, |scene, size| {
        harness.render(scene, size, rgba(0xffffffff))
    })
}

#[cfg(feature = "test-support")]
#[gpui::test]
fn rounded_overflow_inside_scroll_tiles_matches_direct_pixels(cx: &mut gpui::TestAppContext) {
    let mut harness =
        Harness::new().expect("rounded clipping regression requires Direct3D or WARP");
    rounded_clip_tests::render_with(cx, rounded_clip_tests::square_fixture, |scene, size| {
        let direct = harness.render(scene, size, rgba(0xffffffff));
        let tiled = rounded_clip_tests::tiled_scene(scene, size);
        let actual = harness.render(&tiled, size, rgba(0xffffffff));
        assert_same_pixels(&actual, &direct, size.width.0 as usize);
        actual
    });
}

#[test]
fn harness_renders_a_quad_at_the_right_pixels() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let mut scene = Scene::default();
    scene.insert_primitive(quad(sp(4., 4., 8., 8.), Hsla::from(rgba(0xff0000ff))));
    scene.finish();
    let pixels = harness.render(&scene, device_size(32, 32), rgba(0xffffffff));
    assert_eq!(pixel(&pixels, 32, 8, 8), [255, 0, 0, 255]);
    assert_eq!(pixel(&pixels, 32, 1, 1), [255, 255, 255, 255]);
}

#[test]
fn a_tile_is_cleared_to_the_bytes_an_opaque_quad_of_its_background_writes() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let mut scene = Scene::default();
    scene.insert_primitive(quad(sp(0., 0., 16., 16.), Hsla::from(background())));
    scene.finish();
    let direct = harness.render(&scene, device_size(16, 16), rgba(0x000000ff));
    let tiles = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let assembled = rasterize_and_assemble(&mut harness, Scene::default(), &tiles);
    assert_eq!(
        pixel(&assembled, 2 * TILE as usize, 3, 3),
        pixel(&direct, 16, 3, 3)
    );
    assert_eq!(clear_color(background())[3], 1.);
}

#[test]
fn a_rasterized_tile_equals_the_same_content_drawn_directly() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let direct = harness.render(
        &content(&harness, (0., 0.), no_mask().bounds),
        device_size(1024, 1024),
        background(),
    );
    let tiles = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let content = content(&harness, (0., 0.), no_mask().bounds);
    let assembled = rasterize_and_assemble(&mut harness, content, &tiles);
    assert_same_pixels(&assembled, &direct, 1024);
}

#[test]
fn tiles_of_negative_coordinates_rasterize_like_positive_ones() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let direct = harness.render(
        &content(&harness, (0., 0.), no_mask().bounds),
        device_size(1024, 1024),
        background(),
    );
    let tiles = [(-1, -1), (0, -1), (-1, 0), (0, 0)];
    let shifted = content(&harness, (-(TILE as f32), -(TILE as f32)), no_mask().bounds);
    let assembled = rasterize_and_assemble(&mut harness, shifted, &tiles);
    assert_same_pixels(&assembled, &direct, 1024);
}

#[test]
fn a_composited_layer_equals_direct_drawing() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    composite_and_compare(&mut harness, (37., -91.), false);
}

#[test]
fn a_composited_layer_equals_direct_drawing_at_even_translations() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    composite_and_compare(&mut harness, (-38., 92.), false);
}

/// Paths something draws over stay out of the tiles: the core draws them,
/// and what it draws over them, over the composited tiles
/// (`gpui::fast::layers::overlay`), as without a layer. That holds at odd
/// translations too, as the paths are rasterized where they show.
#[test]
fn covered_paths_drawn_over_the_tiles_equal_direct_drawing() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    for translation in [(37., -91.), (-38., 92.), (3., 5.), (101., -233.)] {
        composite_and_compare(&mut harness, translation, true);
    }
}

/// Draws a window with a viewport over a scroll layer at `translation`, once
/// from the content directly and once from the layer's tiles, twice (the
/// second frame from the cached tiles), and compares the pixels. With
/// `covered`, [`add_covered_paths`] is drawn after the content, over the
/// tiles.
fn composite_and_compare(harness: &mut Harness, translation: (f32, f32), covered: bool) {
    let window = device_size(700, 500);
    let viewport = sp(40., 30., 600., 400.);

    let mut direct = Scene::default();
    direct.insert_primitive(panel());
    add_content(&mut direct, harness, translation, viewport);
    if covered {
        add_covered_paths(&mut direct, harness, translation, viewport);
    }
    direct.insert_primitive(scrollbar());
    direct.finish();
    let expected = harness.render(&direct, window, rgba(0x000000ff));

    let key = LayerKey(5);
    let tiles = [coord(0, 0), coord(1, 0), coord(0, 1), coord(1, 1)];
    let layer = layer_frame(key, 1, content(harness, (0., 0.), no_mask().bounds), &tiles);
    let overlay = |scene: &mut Scene| {
        if covered {
            add_covered_paths(scene, harness, translation, viewport);
        }
    };
    let composited = composited_scene(layer, &tiles, translation, viewport, &overlay);
    let actual = harness.render(&composited, window, rgba(0x000000ff));
    assert_same_pixels(&actual, &expected, 700);

    // A frame that only scrolled draws the cached tiles again.
    let actual = harness.render(&composited, window, rgba(0x000000ff));
    assert_same_pixels(&actual, &expected, 700);
}

/// A composited tile the cache does not hold, which the frame's rasterization
/// normally prevents, draws nothing rather than failing.
#[test]
fn a_composited_tile_the_cache_lacks_draws_nothing() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let window = device_size(700, 500);
    let viewport = sp(40., 30., 600., 400.);
    let mut without = Scene::default();
    without.insert_primitive(panel());
    without.insert_primitive(scrollbar());
    without.finish();
    let expected = harness.render(&without, window, rgba(0x000000ff));

    let tiles = [coord(0, 0), coord(1, 0)];
    let layer = layer_frame(LayerKey(8), 1, Scene::default(), &tiles);
    let composited = composited_scene(layer, &tiles, (0., 0.), viewport, &|_| {});
    let actual = harness.render_without_rasterizing(&composited, window, rgba(0x000000ff));
    assert_same_pixels(&actual, &expected, 700);
}

fn panel() -> Quad {
    quad(sp(0., 0., 700., 500.), Hsla::from(background()))
}

fn scrollbar() -> Quad {
    quad(sp(620., 40., 12., 120.), Hsla::from(rgba(0x888888ff)))
}

/// A window scene: a panel, `layer`'s `tiles` composited at `translation`
/// inside `viewport`, what `overlay` draws over them, and a scrollbar over
/// them.
fn composited_scene(
    layer: LayerFrame,
    tiles: &[TileCoord],
    translation: (f32, f32),
    viewport: Bounds<ScaledPixels>,
    overlay: &dyn Fn(&mut Scene),
) -> Scene {
    let key = layer.key;
    let mut composited = Scene::default();
    composited.insert_primitive(panel());
    composited.push_layer(viewport);
    for &tile in tiles {
        let bounds = layer.tile_bounds(tile);
        composited.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds: sp(
                bounds.origin.x.0 + translation.0,
                bounds.origin.y.0 + translation.1,
                TILE as f32,
                TILE as f32,
            ),
            content_mask: ContentMask { bounds: viewport },
            corner_radii: Corners::default(),
            tile: AtlasTile {
                texture_id: layer_tile_texture_id(key),
                tile_id: layer_tile_id(tile),
                padding: 0,
                bounds: Bounds {
                    origin: point(DevicePixels(0), DevicePixels(0)),
                    size: device_size(TILE as i32, TILE as i32),
                },
            },
        });
    }
    composited.pop_layer();
    overlay(&mut composited);
    composited.insert_primitive(scrollbar());
    composited.layers.frames.push(layer);
    composited.finish();
    composited
}

#[test]
fn dirty_tiles_are_rasterized_once_they_are_shown() {
    let mut cache = TileCache::default();
    let key = LayerKey(3);
    let all = [coord(0, 0), coord(1, 0), coord(0, 1), coord(1, 1)];
    let mut rasterized = 0;
    let mut frame =
        |cache: &mut TileCache, generation, dirty: &[TileCoord], shown: &[TileCoord]| {
            let layers = scene_layers(key, generation, dirty);
            let planned = cache.begin_frame(&layers, shown.iter().map(|tile| (key, *tile)));
            rasterized += planned.len();
            planned
                .into_iter()
                .map(|(_, tile)| tile)
                .collect::<Vec<_>>()
        };

    let [a, b, c, _] = all;
    // A new layer: only the dirty tiles shown. The others wait until they are.
    let mut shown = vec![a, b];
    shown.sort();
    assert_eq!(frame(&mut cache, 1, &all, &[a, b]), shown);
    // The same generation again: nothing.
    assert_eq!(frame(&mut cache, 1, &all, &[a, b]), vec![]);
    // The next generation dirties a held tile that is not shown: it waits.
    assert_eq!(frame(&mut cache, 2, &[b, c], &[a]), vec![]);
    // Shown again, it is rasterized, and only it.
    assert_eq!(frame(&mut cache, 2, &[b, c], &[a, b]), vec![b]);
    // A dirty tile never shown before is rasterized once it is.
    assert_eq!(frame(&mut cache, 3, &[], &[a, b, c]), vec![c]);
    // A skipped generation may have dirtied any tile: shown tiles again.
    assert_eq!(frame(&mut cache, 5, &[], &[a]), vec![a]);
    // A shown tile the cache never had.
    assert_eq!(frame(&mut cache, 5, &[], &[coord(2, 0)]), vec![coord(2, 0)]);
    assert_eq!(rasterized, 6);
}

#[test]
fn tiles_are_evicted_least_recently_composited_first_within_the_budget() {
    const SIDE: u32 = 16;
    let tile_bytes = (SIDE * SIDE * 4) as u64;
    let key = LayerKey(4);
    let mut cache = TileCache::default();
    let layers = SceneLayers {
        frames: vec![LayerFrame {
            tile_size: SIDE,
            ..layer_frame(key, 1, Scene::default(), &[])
        }],
    };
    let frame = |cache: &mut TileCache, shown: &[TileCoord], budget: u64| {
        cache.begin_frame(&layers, shown.iter().map(|tile| (key, *tile)));
        cache.evict_to_budget(budget);
    };
    let (a, b, c, d, e) = (
        coord(0, 0),
        coord(1, 0),
        coord(2, 0),
        coord(3, 0),
        coord(4, 0),
    );

    frame(&mut cache, &[a, b, c], 3 * tile_bytes);
    frame(&mut cache, &[b, c, d], 3 * tile_bytes);
    assert!(
        !cache.holds(key, a),
        "the least recently composited tile goes"
    );
    assert!(cache.holds(key, b) && cache.holds(key, c) && cache.holds(key, d));

    frame(&mut cache, &[c], 3 * tile_bytes);
    frame(&mut cache, &[d, e], tile_bytes);
    assert!(!cache.holds(key, b) && !cache.holds(key, c));
    assert!(
        cache.holds(key, d) && cache.holds(key, e),
        "tiles composited this frame stay, over budget or not"
    );
}

#[test]
fn releasing_tiles_empties_the_cache_and_the_next_frame_rasterizes_again() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let key = LayerKey(1);
    let tiles = [(0, 0), (1, 0), (0, 1), (1, 1)];
    let content = content(&harness, (0., 0.), no_mask().bounds);
    rasterize_and_assemble(&mut harness, content, &tiles);
    assert!(harness.frame.layers.holds(key, coord(0, 0)));

    // What `fast::layers::release_tiles` does on resize, scale change and
    // device loss.
    harness.frame.layers.clear();
    assert!(harness.frame.layers.is_empty());

    let content = self::content(&harness, (0., 0.), no_mask().bounds);
    let assembled = rasterize_and_assemble(&mut harness, content, &tiles);
    let direct = harness.render(
        &self::content(&harness, (0., 0.), no_mask().bounds),
        device_size(1024, 1024),
        background(),
    );
    assert_same_pixels(&assembled, &direct, 1024);
}

// --- layer helpers --- //

fn coord(x: i32, y: i32) -> TileCoord {
    TileCoord { x, y }
}

fn background() -> Rgba {
    rgba(0x336699ff)
}

fn layer_frame(key: LayerKey, generation: u64, content: Scene, dirty: &[TileCoord]) -> LayerFrame {
    LayerFrame {
        key,
        generation,
        background: background(),
        tile_size: TILE,
        content: Rc::new(content).into(),
        dirty_tiles: dirty.to_vec(),
    }
}

fn scene_layers(key: LayerKey, generation: u64, dirty: &[TileCoord]) -> SceneLayers {
    SceneLayers {
        frames: vec![layer_frame(key, generation, Scene::default(), dirty)],
    }
}

/// Draws a frame that rasterizes `tiles` of `content` and puts the tiles
/// together into one image, `tiles[0]` at its top left.
fn rasterize_and_assemble(harness: &mut Harness, content: Scene, tiles: &[(i32, i32)]) -> Vec<u8> {
    let key = LayerKey(1);
    let coords: Vec<TileCoord> = tiles.iter().map(|&(x, y)| coord(x, y)).collect();
    // The frame composites the tiles, where they were painted: tiles are
    // rasterized once a frame shows them.
    let layer = layer_frame(key, 1, content, &coords);
    let mut frame = Scene::default();
    for &tile in &coords {
        let bounds = layer.tile_bounds(tile);
        frame.insert_primitive(PolychromeSprite {
            order: 0,
            pad: 0,
            grayscale: false.into(),
            opacity: 1.,
            bounds,
            content_mask: ContentMask { bounds },
            corner_radii: Corners::default(),
            tile: AtlasTile {
                texture_id: layer_tile_texture_id(key),
                tile_id: layer_tile_id(tile),
                padding: 0,
                bounds: Bounds {
                    origin: point(DevicePixels(0), DevicePixels(0)),
                    size: device_size(TILE as i32, TILE as i32),
                },
            },
        });
    }
    frame.layers.frames.push(layer);
    frame.finish();
    harness.render(&frame, device_size(16, 16), background());

    let (min_x, min_y) = (tiles[0].0, tiles[0].1);
    let side = TILE as usize;
    let width = 2 * side;
    let mut image = vec![0; width * width * 4];
    for tile in coords {
        let texture = harness
            .frame
            .layers
            .texture(key, tile)
            .expect("tile rasterized")
            .texture
            .clone();
        let pixels = read_back(&harness.device, &harness.context, &texture).expect("read back");
        let x0 = (tile.x - min_x) as usize * side;
        let y0 = (tile.y - min_y) as usize * side;
        for y in 0..side {
            let from = y * side * 4;
            let to = ((y0 + y) * width + x0) * 4;
            image[to..to + side * 4].copy_from_slice(&pixels[from..from + side * 4]);
        }
    }
    image
}

fn assert_same_pixels(actual: &[u8], expected: &[u8], width: usize) {
    assert_eq!(actual.len(), expected.len());
    let differing: Vec<(usize, usize)> = (0..actual.len() / 4)
        .filter(|i| actual[i * 4..i * 4 + 4] != expected[i * 4..i * 4 + 4])
        .map(|i| (i % width, i / width))
        .collect();
    if differing.is_empty() {
        return;
    }
    let (min_x, max_x) = differing
        .iter()
        .fold((usize::MAX, 0), |(lo, hi), (x, _)| (lo.min(*x), hi.max(*x)));
    let (min_y, max_y) = differing
        .iter()
        .fold((usize::MAX, 0), |(lo, hi), (_, y)| (lo.min(*y), hi.max(*y)));
    panic!(
        "{} pixels differ, within x {min_x}..={max_x}, y {min_y}..={max_y}; first at {:?}: {:?} instead of {:?}",
        differing.len(),
        differing[0],
        pixel(actual, width, differing[0].0, differing[0].1),
        pixel(expected, width, differing[0].0, differing[0].1),
    );
}

/// Content of every primitive kind a tile holds, spread over the four tiles
/// of (0, 0)..(1024, 1024) and across their edges, moved by `offset` and
/// clipped to `clip`.
fn content(harness: &Harness, offset: (f32, f32), clip: Bounds<ScaledPixels>) -> Scene {
    let mut scene = Scene::default();
    add_content(&mut scene, harness, offset, clip);
    scene.finish();
    scene
}

/// Inserts [`content`]'s primitives into `scene`.
fn add_content(
    scene: &mut Scene,
    harness: &Harness,
    offset: (f32, f32),
    clip: Bounds<ScaledPixels>,
) {
    let (ox, oy) = offset;
    let at = |x: f32, y: f32, w: f32, h: f32| sp(x + ox, y + oy, w, h);
    let mask = |bounds: Bounds<ScaledPixels>| ContentMask {
        bounds: bounds.intersect(&clip),
    };

    scene.insert_primitive(Quad {
        content_mask: mask(clip),
        ..quad(at(100., 100., 200., 150.), Hsla::from(rgba(0xcc3322ff)))
    });
    // Rounded corners and a border, across the edge of tiles (0, 0) and (1, 0).
    scene.insert_primitive(Quad {
        bounds: at(450.5, 60., 150., 120.),
        content_mask: mask(at(0., 0., 1024., 1024.)),
        background: Hsla::from(rgba(0xeeeeeeff)).into(),
        border_color: Hsla::from(rgba(0x222222ff)),
        corner_radii: Corners::all(ScaledPixels(12.)),
        border_widths: Edges::all(ScaledPixels(3.)),
        ..Default::default()
    });
    // The shadow's tail crosses the tile edge its bounds stop short of.
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(8.),
        bounds: at(380., 420., 120., 70.),
        corner_radii: Corners::all(ScaledPixels(6.)),
        content_mask: mask(clip),
        color: Hsla::from(rgba(0x00000080)),
        element_bounds: at(380., 420., 120., 70.),
        element_corner_radii: Corners::all(ScaledPixels(6.)),
        inset: 0,
        pad: 0,
    });
    scene.insert_primitive(Quad {
        bounds: at(600., 600., 300., 200.),
        content_mask: mask(clip),
        background: linear_gradient(
            45.,
            linear_color_stop(rgba(0xff0000ff), 0.),
            linear_color_stop(rgba(0x0000ffff), 1.),
        ),
        corner_radii: Corners::all(ScaledPixels(20.)),
        ..Default::default()
    });
    scene.insert_primitive(Underline {
        order: 0,
        pad: 0,
        bounds: at(50., 505., 900., 8.),
        content_mask: mask(clip),
        color: Hsla::from(rgba(0xffcc00ff)),
        thickness: ScaledPixels(2.),
        wavy: true.into(),
    });
    scene.insert_primitive(Underline {
        order: 0,
        pad: 0,
        bounds: at(200., 530., 400., 2.),
        content_mask: mask(clip),
        color: Hsla::from(rgba(0x11aa88ff)),
        thickness: ScaledPixels(1.),
        wavy: false.into(),
    });
    // A clipped quad whose mask crosses a tile edge.
    scene.insert_primitive(Quad {
        bounds: at(700., 200., 200., 200.),
        content_mask: mask(at(490., 250., 300., 100.)),
        background: Hsla::from(rgba(0x44aa44ff)).into(),
        ..Default::default()
    });

    // Glyphs across the vertical and the horizontal tile edge.
    let mono = glyph_tile(harness, 1, false);
    scene.insert_primitive(MonochromeSprite {
        order: 0,
        pad: 0,
        bounds: at(505., 700., 16., 16.),
        content_mask: mask(clip),
        color: Hsla::from(rgba(0xffffffff)),
        tile: mono,
        transformation: TransformationMatrix::unit(),
    });
    let subpixel = glyph_tile(harness, 2, true);
    scene.insert_primitive(SubpixelSprite {
        order: 0,
        pad: 0,
        bounds: at(520., 505., 16., 16.),
        content_mask: mask(clip),
        color: Hsla::from(rgba(0x000000ff)),
        tile: subpixel,
        transformation: TransformationMatrix::unit(),
    });
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        grayscale: false.into(),
        opacity: 1.,
        bounds: at(300., 500., 20., 20.),
        content_mask: mask(clip),
        corner_radii: Corners::all(ScaledPixels(4.)),
        tile: image_tile(harness),
    });
}

/// What GPUI Kit draws for a table's rounded frame: paths filling corner
/// notches, a bordered quad and a glyph drawn over them, and a path nothing
/// covers, moved by `offset` and clipped to `clip`, in drawing order.
fn add_covered_paths(
    scene: &mut Scene,
    harness: &Harness,
    (ox, oy): (f32, f32),
    clip: Bounds<ScaledPixels>,
) {
    let mask = ContentMask { bounds: clip };
    for (x, y, dx, dy) in [
        (200., 330., 1., 1.),
        (330.5, 330., -1., 1.),
        (200., 410.25, 1., -1.),
    ] {
        let corner = point(px(x + ox), px(y + oy));
        let mut path = Path::new(corner);
        path.line_to(corner + point(px(9. * dx), px(0.)));
        path.curve_to(corner + point(px(0.), px(9. * dy)), corner);
        path.line_to(corner);
        path.content_mask = ContentMask {
            bounds: clip.map(|c| px(c.0)),
        };
        path.color = Hsla::from(rgba(0x3366ccff)).into();
        scene.insert_primitive(path.scale(1.));
    }
    scene.insert_primitive(Quad {
        bounds: sp(200. + ox, 330. + oy, 130.5, 80.25),
        content_mask: mask,
        background: Hsla::from(rgba(0x00000000)).into(),
        border_color: Hsla::from(rgba(0x222222ff)),
        corner_radii: Corners::all(ScaledPixels(9.)),
        border_widths: Edges::all(ScaledPixels(1.)),
        ..Default::default()
    });
    scene.insert_primitive(MonochromeSprite {
        order: 0,
        pad: 0,
        bounds: sp(204. + ox, 334. + oy, 16., 16.),
        content_mask: mask,
        color: Hsla::from(rgba(0xff8800ff)),
        tile: glyph_tile(harness, 1, false),
        transformation: TransformationMatrix::unit(),
    });
    let mut path = Path::new(point(px(250. + ox), px(360. + oy)));
    path.line_to(point(px(290.5 + ox), px(372. + oy)));
    path.curve_to(
        point(px(255. + ox), px(400. + oy)),
        point(px(300. + ox), px(395. + oy)),
    );
    path.line_to(point(px(250. + ox), px(360. + oy)));
    path.content_mask = ContentMask {
        bounds: clip.map(|c| px(c.0)),
    };
    path.color = Hsla::from(rgba(0x8800ffcc)).into();
    scene.insert_primitive(path.scale(1.));
}

/// A 16×16 glyph of a made-up font, uploaded to the harness's atlas: a
/// monochrome one, or a subpixel one.
fn glyph_tile(harness: &Harness, glyph: u32, subpixel: bool) -> AtlasTile {
    let key = AtlasKey::Glyph(RenderGlyphParams {
        font_id: FontId(9_999),
        glyph_id: GlyphId(glyph),
        font_size: px(12.),
        subpixel_variant: point(0, 0),
        scale_factor: 1.,
        is_emoji: false,
        subpixel_rendering: subpixel,
        dilation: 0,
    });
    let bytes_per_pixel = if subpixel { 4 } else { 1 };
    let bytes: Vec<u8> = (0..16 * 16 * bytes_per_pixel)
        .map(|i| ((i * 37) % 256) as u8)
        .collect();
    harness
        .atlas
        .get_or_insert_with(key, &mut || {
            Ok(Some((device_size(16, 16), Cow::Owned(bytes.clone()))))
        })
        .expect("glyph uploaded")
        .expect("glyph tile")
}

/// A 20×20 image uploaded to the harness's atlas.
fn image_tile(harness: &Harness) -> AtlasTile {
    let key = AtlasKey::Image(RenderImageParams {
        image_id: ImageId(9_999),
        frame_index: 0,
    });
    let bytes: Vec<u8> = (0..20 * 20)
        .flat_map(|i: u32| {
            [
                (i * 7 % 256) as u8,
                (i * 13 % 256) as u8,
                (i * 3 % 256) as u8,
                255,
            ]
        })
        .collect();
    harness
        .atlas
        .get_or_insert_with(key, &mut || {
            Ok(Some((device_size(20, 20), Cow::Owned(bytes.clone()))))
        })
        .expect("image uploaded")
        .expect("image tile")
}

// --- helpers --- //

fn sp(x: f32, y: f32, w: f32, h: f32) -> Bounds<ScaledPixels> {
    Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: size(ScaledPixels(w), ScaledPixels(h)),
    }
}

/// A content mask that clips nothing the tests draw.
fn no_mask() -> ContentMask<ScaledPixels> {
    ContentMask {
        bounds: sp(-10_000., -10_000., 20_000., 20_000.),
    }
}

fn quad(bounds: Bounds<ScaledPixels>, color: Hsla) -> Quad {
    Quad {
        bounds,
        content_mask: no_mask(),
        background: color.into(),
        ..Default::default()
    }
}

fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    size(DevicePixels(width), DevicePixels(height))
}

/// The RGBA bytes of the pixel at (`x`, `y`) of a `width`-wide readback.
fn pixel(pixels: &[u8], width: usize, x: usize, y: usize) -> [u8; 4] {
    let at = (y * width + x) * 4;
    [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
}

/// Draws scenes into textures without a window, through the renderer's
/// pipelines and `fast` drawing.
struct Harness {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
    atlas: DirectXAtlas,
    globals: DirectXGlobalElements,
    pipelines: DirectXRenderPipelines,
    frame: FrameState,
}

impl Harness {
    /// A harness on a hardware device, or on WARP where there is none, or
    /// `None` when neither can be created (the tests then skip).
    fn new() -> Option<Harness> {
        let (device, context) = [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP]
            .into_iter()
            .find_map(create_device)?;
        Self::on(device, context)
    }

    fn on(device: ID3D11Device, context: ID3D11DeviceContext) -> Option<Harness> {
        let pipelines = DirectXRenderPipelines::new(&device)
            .inspect_err(|error| eprintln!("no pipelines: {error:#}"))
            .ok()?;
        let globals = DirectXGlobalElements::new(&device).ok()?;
        set_rasterizer_state(&device, &context).ok()?;
        let atlas = DirectXAtlas::new(&device, &context);
        Some(Harness {
            device,
            context,
            atlas,
            globals,
            pipelines,
            frame: FrameState::default(),
        })
    }

    /// Draws `scene` into a `size` texture cleared to `clear`, as the
    /// renderer draws a frame (rasterizing the layer tiles it needs first),
    /// and returns its pixels as RGBA bytes, row by row.
    fn render(&mut self, scene: &Scene, size: Size<DevicePixels>, clear: Rgba) -> Vec<u8> {
        self.draw(scene, size, clear, true).expect("frame drawn")
    }

    /// [`Self::render`] without rasterizing any layer tile.
    fn render_without_rasterizing(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        clear: Rgba,
    ) -> Vec<u8> {
        self.draw(scene, size, clear, false).expect("frame drawn")
    }

    fn draw(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        clear: Rgba,
        rasterize_tiles: bool,
    ) -> Result<Vec<u8>> {
        if rasterize_tiles {
            let tiles = Target {
                device: &self.device,
                device_context: &self.context,
                atlas: &self.atlas,
                globals: &self.globals,
                paths: None,
            };
            rasterize(&tiles, &mut self.pipelines, &mut self.frame, scene)?;
        }

        let (width, height) = (size.width.0 as u32, size.height.0 as u32);
        let texture = create_target_texture(&self.device, width, height)?;
        self.render_into(&texture, width, height, scene, clear, None)?;
        read_back(&self.device, &self.context, &texture)
    }

    /// Renders `scene_a` full-frame, then applies `scene_b` partially using
    /// `DamageTracker`, `ID3D11DeviceContext1::ClearView`, and hardware
    /// scissor clipping.
    fn render_partial_after(
        &mut self,
        scene_a: &Scene,
        scene_b: &Scene,
        size: Size<DevicePixels>,
        clear: Rgba,
    ) -> (DamagePlan, Vec<u8>) {
        let (width, height) = (size.width.0 as u32, size.height.0 as u32);
        let texture = create_target_texture(&self.device, width, height).unwrap();
        let mut tracker = DamageTracker::new();
        let appearance = gpui::WindowBackgroundAppearance::Opaque;
        assert_eq!(
            tracker.plan(scene_a, width, height, appearance, self.atlas.eviction_epoch()),
            DamagePlan::Full
        );
        self.render_into(&texture, width, height, scene_a, clear, None)
            .unwrap();
        tracker.commit();

        let plan = tracker.plan(scene_b, width, height, appearance, self.atlas.eviction_epoch());
        if let DamagePlan::Partial(ref rects) = plan {
            self.render_into(&texture, width, height, scene_b, clear, Some(rects))
                .unwrap();
            tracker.commit();
        }
        let pixels = read_back(&self.device, &self.context, &texture).unwrap();
        (plan, pixels)
    }

    fn render_into(
        &mut self,
        texture: &ID3D11Texture2D,
        width: u32,
        height: u32,
        scene: &Scene,
        clear: Rgba,
        scissor_rects: Option<&[windows::Win32::Foundation::RECT]>,
    ) -> Result<()> {
        let mut render_target = None;
        unsafe {
            self.device
                .CreateRenderTargetView(texture, None, Some(&mut render_target))?
        };
        let (intermediate_texture, intermediate_srv) =
            create_path_intermediate_texture(&self.device, width, height)?;
        let (msaa_texture, msaa_view) =
            create_path_intermediate_msaa_texture_and_view(&self.device, width, height)?;
        let target = Target {
            device: &self.device,
            device_context: &self.context,
            atlas: &self.atlas,
            globals: &self.globals,
            paths: Some(PathTargets {
                render_target_view: &render_target,
                intermediate_texture: &intermediate_texture,
                intermediate_srv: &intermediate_srv,
                msaa_texture: &msaa_texture,
                msaa_view: &msaa_view,
            }),
        };
        let globals = create_globals(&self.device, width, height)?;
        let context = &self.context;
        let color = [clear.r, clear.g, clear.b, clear.a];
        if let Some(rects) = scissor_rects {
            use windows::core::Interface as _;
            let context1: windows::Win32::Graphics::Direct3D11::ID3D11DeviceContext1 =
                context.cast()?;
            let scissor_rs = create_rasterizer_state_with(&self.device, true)?;
            unsafe {
                context1.ClearView(
                    render_target.as_ref().context("render target view")?,
                    &color,
                    Some(rects),
                );
                context.RSSetState(&scissor_rs);
            }
        } else {
            let normal_rs = create_rasterizer_state_with(&self.device, false)?;
            unsafe {
                context.RSSetState(&normal_rs);
                context.ClearRenderTargetView(
                    render_target.as_ref().context("render target view")?,
                    &color,
                );
            }
        }
        unsafe {
            context.OMSetRenderTargets(Some(slice::from_ref(&render_target)), None);
            context.RSSetViewports(Some(&[D3D11_VIEWPORT {
                TopLeftX: 0.,
                TopLeftY: 0.,
                Width: width as f32,
                Height: height as f32,
                MinDepth: 0.,
                MaxDepth: 1.,
            }]));
            context.VSSetConstantBuffers(0, Some(slice::from_ref(&globals)));
            context
                .VSSetConstantBuffers(1, Some(slice::from_ref(&self.globals.batch_params_buffer)));
            context.PSSetConstantBuffers(0, Some(slice::from_ref(&globals)));
        }
        let res = draw_scene_scissored(
            &target,
            &mut self.pipelines,
            &mut self.frame,
            scene,
            scissor_rects,
        );
        let normal_rs = create_rasterizer_state_with(&self.device, false)?;
        unsafe {
            context.RSSetState(&normal_rs);
            context.OMSetRenderTargets(None, None);
        }
        res
    }
}

fn create_device(driver_type: D3D_DRIVER_TYPE) -> Option<(ID3D11Device, ID3D11DeviceContext)> {
    let mut device = None;
    let mut context = None;
    unsafe {
        D3D11CreateDevice(
            None,
            driver_type,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[
                D3D_FEATURE_LEVEL_11_1,
                D3D_FEATURE_LEVEL_11_0,
                D3D_FEATURE_LEVEL_10_1,
            ]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
    }
    .ok()?;
    Some((device?, context?))
}

/// The rasterizer state `DirectXResources::new` sets.
fn set_rasterizer_state(device: &ID3D11Device, context: &ID3D11DeviceContext) -> Result<()> {
    let state = create_rasterizer_state_with(device, false)?;
    unsafe { context.RSSetState(&state) };
    Ok(())
}

fn create_rasterizer_state_with(
    device: &ID3D11Device,
    scissor_enable: bool,
) -> Result<windows::Win32::Graphics::Direct3D11::ID3D11RasterizerState> {
    let desc = D3D11_RASTERIZER_DESC {
        FillMode: D3D11_FILL_SOLID,
        CullMode: D3D11_CULL_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        ScissorEnable: scissor_enable.into(),
        MultisampleEnable: true.into(),
        AntialiasedLineEnable: false.into(),
    };
    let mut state = None;
    unsafe { device.CreateRasterizerState(&desc, Some(&mut state))? };
    state.context("creating test rasterizer state")
}

fn create_target_texture(
    device: &ID3D11Device,
    width: u32,
    height: u32,
) -> Result<ID3D11Texture2D> {
    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: RENDER_TARGET_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: D3D11_USAGE_DEFAULT,
        BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
        CPUAccessFlags: 0,
        MiscFlags: 0,
    };
    let mut texture = None;
    unsafe { device.CreateTexture2D(&desc, None, Some(&mut texture))? };
    texture.context("creating the harness's target")
}

/// The pixels of `texture`, a BGRA texture, as RGBA bytes, row by row: copied
/// into a staging texture and mapped, as `DirectXRenderer::render_to_image`
/// reads the window back.
fn read_back(
    device: &ID3D11Device,
    context: &ID3D11DeviceContext,
    texture: &ID3D11Texture2D,
) -> Result<Vec<u8>> {
    let mut desc = D3D11_TEXTURE2D_DESC::default();
    unsafe { texture.GetDesc(&mut desc) };
    let (width, height) = (desc.Width as usize, desc.Height as usize);
    let staging_desc = D3D11_TEXTURE2D_DESC {
        Usage: D3D11_USAGE_STAGING,
        BindFlags: 0,
        CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
        MiscFlags: 0,
        ..desc
    };
    let mut staging = None;
    unsafe { device.CreateTexture2D(&staging_desc, None, Some(&mut staging))? };
    let staging: ID3D11Texture2D = staging.context("creating a staging texture")?;
    let mut pixels = vec![0u8; width * height * 4];
    unsafe {
        context.CopyResource(&staging, texture);
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        context.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped))?;
        // SAFETY: the mapping holds `RowPitch * height` bytes, `RowPitch` is
        // at least a row's `width * 4`, and `pixels` is a fresh allocation.
        let source = mapped.pData as *const u8;
        for row in 0..height {
            std::ptr::copy_nonoverlapping(
                source.add(row * mapped.RowPitch as usize),
                pixels.as_mut_ptr().add(row * width * 4),
                width * 4,
            );
        }
        context.Unmap(&staging, 0);
    }
    for pixel in pixels.chunks_exact_mut(4) {
        pixel.swap(0, 2);
    }
    Ok(pixels)
}

// Core test-support comes from the target dev-dependency. This test does not
// enable this crate's feature-gated cross-workspace rounded-clip fixture suite.
#[gpui::test]
fn composition_whole_scene_matches_replayed_surface_pixels(cx: &mut gpui::TestAppContext) {
    use crate::fast::composition_scene::whole_scene_layer;
    struct View;
    impl gpui::Render for View {
        fn render(
            &mut self,
            _: &mut gpui::Window,
            _: &mut gpui::Context<Self>,
        ) -> impl gpui::IntoElement {
            use gpui::{ParentElement as _, Styled as _};
            gpui::div().size(gpui::px(64.)).bg(gpui::white()).child(
                gpui::div()
                    .size(gpui::px(64.))
                    .rounded(gpui::px(24.))
                    .overflow_hidden()
                    .child(gpui::div().size(gpui::px(64.)).bg(gpui::black())),
            )
        }
    }
    use gpui::AppContext as _;
    let window = cx.update(|cx| {
        cx.open_window(Default::default(), |_, cx| cx.new(|_| View))
            .unwrap()
    });
    let mut harness = Harness::new().expect("composition regression requires Direct3D or WARP");
    window
        .update(cx, |_, window, cx| {
            window.draw(cx).clear(cx);
            let scene = window.painted_scene();
            assert!(
                !scene.layers.frames.is_empty(),
                "rounded clips were compiled"
            );
            let full = gpui::ComposedSceneLayer {
                surface: gpui::CompositionSurfaceId::default(),
                ranges: vec![0..scene.len()],
            };
            let empty = gpui::ComposedSceneLayer {
                ranges: vec![],
                ..full.clone()
            };
            for (layers, expected_target) in [
                (vec![full.clone(), empty.clone()], 0),
                (vec![empty.clone(), full.clone()], 1),
                (vec![full.clone()], 0),
                (vec![empty.clone(), full, empty], 1),
            ] {
                let (target_index, borrowed) = whole_scene_layer(scene, &layers).unwrap();
                assert_eq!(target_index, expected_target);
                assert!(std::ptr::eq(borrowed, scene));
                // The former per-surface path: replay the target's ranges
                // into a fresh scene and finish, independent of selection.
                let mut replayed = Scene::default();
                for range in &layers[expected_target].ranges {
                    replayed.replay_balanced(range.clone(), scene).unwrap();
                }
                replayed.finish();
                let side = (64. * window.scale_factor()) as i32;
                let extent = size(DevicePixels(side), DevicePixels(side));
                let expected = harness.render(&replayed, extent, rgba(0xffffffff));
                let actual = harness.render(borrowed, extent, rgba(0xffffffff));
                assert_eq!(actual, expected);
                assert_eq!(pixel(&actual, side as usize, 1, 1), [255, 255, 255, 255]);
                assert_eq!(
                    pixel(&actual, side as usize, side as usize / 2, side as usize / 2),
                    [0, 0, 0, 255]
                );
            }
        })
        .unwrap();
}

#[test]
fn partial_damage_matches_full_render_bit_for_bit() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let extent = device_size(512, 512);
    let bg = Hsla::from(rgba(0x101018ff));
    let sub_tile = harness
        .atlas
        .get_or_insert_with(
            AtlasKey::Glyph(RenderGlyphParams {
                font_id: FontId(1),
                glyph_id: GlyphId(42),
                font_size: px(24.),
                subpixel_variant: point(0, 0),
                scale_factor: 1.0,
                is_emoji: false,
                subpixel_rendering: true,
                dilation: 0,
            }),
            &mut || {
                let mut bytes = vec![0u8; 16 * 16 * 4];
                for y in 2..14 {
                    for x in 2..14 {
                        let idx = (y * 16 + x) * 4;
                        bytes[idx] = 200;
                        bytes[idx + 1] = 160;
                        bytes[idx + 2] = 240;
                        bytes[idx + 3] = 255;
                    }
                }
                Ok(Some((device_size(16, 16), Cow::Owned(bytes))))
            },
        )
        .unwrap()
        .unwrap();

    // Scene A: opaque background, static box + shadow on left, two overlapping boxes, subpixel glyph.
    let mut scene_a = Scene::default();
    scene_a.insert_primitive(quad(sp(0., 0., 512., 512.), bg));
    scene_a.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(24.),
        bounds: sp(40., 40., 80., 80.),
        corner_radii: Corners::all(ScaledPixels(8.)),
        content_mask: ContentMask {
            bounds: sp(0., 0., 512., 512.),
        },
        color: Hsla::from(rgba(0x00000080)),
        element_bounds: sp(40., 40., 80., 80.),
        element_corner_radii: Corners::all(ScaledPixels(8.)),
        inset: 0,
        pad: 0,
    });
    scene_a.insert_primitive(quad(sp(40., 40., 80., 80.), Hsla::from(rgba(0x334455ff))));
    scene_a.insert_primitive(quad(sp(200., 80., 60., 60.), Hsla::from(rgba(0xff2244ff))));
    scene_a.insert_primitive(quad(sp(230., 100., 60., 60.), Hsla::from(rgba(0x22cc88ff))));
    scene_a.insert_primitive(SubpixelSprite {
        order: 0,
        pad: 0,
        tile: sub_tile.clone(),
        bounds: sp(320., 320., 16., 16.),
        content_mask: ContentMask {
            bounds: sp(0., 0., 512., 512.),
        },
        color: Hsla::from(rgba(0x888888ff)),
        transformation: TransformationMatrix::unit(),
    });
    scene_a.finish();

    // Scene B: static left shadow+box UNCHANGED, overlapping pair z-swapped, subpixel glyph lit & moved.
    let mut scene_b = Scene::default();
    scene_b.insert_primitive(quad(sp(0., 0., 512., 512.), bg));
    scene_b.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(24.),
        bounds: sp(40., 40., 80., 80.),
        corner_radii: Corners::all(ScaledPixels(8.)),
        content_mask: ContentMask {
            bounds: sp(0., 0., 512., 512.),
        },
        color: Hsla::from(rgba(0x00000080)),
        element_bounds: sp(40., 40., 80., 80.),
        element_corner_radii: Corners::all(ScaledPixels(8.)),
        inset: 0,
        pad: 0,
    });
    scene_b.insert_primitive(quad(sp(40., 40., 80., 80.), Hsla::from(rgba(0x334455ff))));
    scene_b.insert_primitive(quad(sp(230., 100., 60., 60.), Hsla::from(rgba(0x22cc88ff))));
    scene_b.insert_primitive(quad(sp(200., 80., 60., 60.), Hsla::from(rgba(0xff2244ff))));
    scene_b.insert_primitive(SubpixelSprite {
        order: 0,
        pad: 0,
        tile: sub_tile,
        bounds: sp(320., 320., 16., 16.),
        content_mask: ContentMask {
            bounds: sp(0., 0., 512., 512.),
        },
        color: Hsla::from(rgba(0xffffffff)),
        transformation: TransformationMatrix::unit()
            .translate(point(ScaledPixels(90.), ScaledPixels(40.))),
    });
    scene_b.finish();

    let (plan, partial_pixels) =
        harness.render_partial_after(&scene_a, &scene_b, extent, rgba(0xffffffff));
    match &plan {
        DamagePlan::Partial(rects) => {
            assert!(!rects.is_empty() && rects.len() <= 4, "rects={rects:?}");
        }
        other => panic!("expected partial damage plan, got {other:?}"),
    }
    let full_pixels = harness.render(&scene_b, extent, rgba(0xffffffff));
    assert_same_pixels(&partial_pixels, &full_pixels, 512);
}

fn wrap_rounded_clip(
    mut child: Scene,
    clip_bounds: Bounds<ScaledPixels>,
    radius: f32,
    key_offset: u32,
) -> Scene {
    use gpui::{AtlasTextureId, AtlasTextureKind, LayerContent, TileId};
    child.layers.frames.push(LayerFrame {
        key: LayerKey(u32::MAX),
        generation: 0,
        background: Rgba {
            r: radius,
            g: radius,
            b: radius,
            a: radius,
        },
        tile_size: 0,
        content: Scene::default().into(),
        dirty_tiles: Vec::new(),
    });
    child.finish();

    let mut parent = Scene::default();
    let key = LayerKey(0x0100_0000 + key_offset);
    parent.layers.frames.push(LayerFrame {
        key,
        generation: 0,
        background: Rgba::default(),
        tile_size: 0,
        content: LayerContent::from(child),
        dirty_tiles: Vec::new(),
    });
    parent.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        grayscale: false.into(),
        opacity: 1.,
        bounds: clip_bounds,
        content_mask: ContentMask {
            bounds: clip_bounds,
        },
        corner_radii: Corners::all(ScaledPixels(radius)),
        tile: AtlasTile {
            texture_id: AtlasTextureId {
                index: 0xF100_0000 + key_offset,
                kind: AtlasTextureKind::Polychrome,
            },
            tile_id: TileId(0),
            padding: 0,
            bounds: Default::default(),
        },
    });
    parent
}

#[test]
fn rounded_clip_inline_and_fallback_partial_damage_match_full_render() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let extent = device_size(256, 256);
    let bg = Hsla::from(rgba(0x112233ff));

    // Nested inline rounded clips (depth = 2 <= 16) + sibling updated quad for partial damage.
    let build_scene = |inner_color: Rgba, badge_color: Rgba| {
        let mut leaf = Scene::default();
        leaf.insert_primitive(quad(sp(20., 20., 120., 120.), Hsla::from(inner_color)));
        let inner = wrap_rounded_clip(leaf, sp(20., 20., 120., 120.), 28., 0);
        let mut outer = wrap_rounded_clip(inner, sp(16., 16., 128., 128.), 36., 1);
        let mut root = Scene::default();
        root.insert_primitive(quad(sp(0., 0., 256., 256.), bg));
        // Embed outer clip group directly into root scene.
        let frame = outer.layers.frames.pop().unwrap();
        let sprite = outer.polychrome_sprites.pop().unwrap();
        root.layers.frames.push(frame);
        root.insert_primitive(sprite);
        root.insert_primitive(quad(sp(180., 180., 40., 40.), Hsla::from(badge_color)));
        root.finish();
        root
    };

    let scene_a = build_scene(rgba(0xcc4422ff), rgba(0x33aa66ff));
    let scene_b = build_scene(rgba(0xcc4422ff), rgba(0xffee22ff));
    let (plan, partial_b) =
        harness.render_partial_after(&scene_a, &scene_b, extent, rgba(0xffffffff));
    assert!(matches!(plan, DamagePlan::Partial(_)), "plan={plan:?}");
    let full_b = harness.render(&scene_b, extent, rgba(0xffffffff));
    assert_same_pixels(&partial_b, &full_b, 256);
    // Outer rounded corner at (17, 17) must remain background (clipped by b2 cbuffer).
    assert_eq!(pixel(&full_b, 256, 17, 17), [0x11, 0x22, 0x33, 255]);
    // Center of rounded box must show inner quad color.
    assert_eq!(pixel(&full_b, 256, 80, 80), [0xcc, 0x44, 0x22, 255]);

    // Also update the quad *inside* the nested rounded clip to verify partial repaint through b2.
    let scene_c = build_scene(rgba(0x4488eeff), rgba(0xffee22ff));
    let (plan_c, partial_c) =
        harness.render_partial_after(&scene_b, &scene_c, extent, rgba(0xffffffff));
    assert!(matches!(plan_c, DamagePlan::Partial(_)), "plan_c={plan_c:?}");
    let full_c = harness.render(&scene_c, extent, rgba(0xffffffff));
    assert_same_pixels(&partial_c, &full_c, 256);

    // Deep nesting (>16) exercises the `t15` texture fallback and unwinds back to inline/unbound.
    let mut deep = Scene::default();
    deep.insert_primitive(quad(sp(0., 0., 64., 64.), Hsla::from(rgba(0x000000ff))));
    for depth in 0..18u32 {
        deep = wrap_rounded_clip(deep, sp(0., 0., 64., 64.), 20. + depth as f32 * 0.1, depth);
    }
    let mut deep_root = Scene::default();
    deep_root.insert_primitive(quad(sp(0., 0., 64., 64.), Hsla::from(rgba(0xffffffff))));
    let frame = deep.layers.frames.pop().unwrap();
    let sprite = deep.polychrome_sprites.pop().unwrap();
    deep_root.layers.frames.push(frame);
    deep_root.insert_primitive(sprite);
    deep_root.finish();
    let deep_pixels = harness.render(&deep_root, device_size(64, 64), rgba(0xffffffff));
    assert_eq!(pixel(&deep_pixels, 64, 0, 0), [255, 255, 255, 255]);
    assert_eq!(pixel(&deep_pixels, 64, 32, 32), [0, 0, 0, 255]);
}

/// LIMUSIC: a harness on each graphics card of the machine: a driver's own fault shows on its card
/// alone.
fn harness_per_adapter() -> Vec<(String, Harness)> {
    use windows::Win32::Graphics::{
        Direct3D::D3D_DRIVER_TYPE_UNKNOWN,
        Dxgi::{CreateDXGIFactory1, IDXGIFactory1},
    };
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else {
        return Vec::new();
    };
    (0..)
        .map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok())
        .filter_map(|adapter| {
            let name = unsafe { adapter.GetDesc1() }.ok()?.Description;
            let name = String::from_utf16_lossy(&name).trim_end_matches('\0').to_owned();
            let (mut device, mut context) = (None, None);
            unsafe {
                D3D11CreateDevice(
                    &adapter,
                    D3D_DRIVER_TYPE_UNKNOWN,
                    HMODULE::default(),
                    D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                    Some(&[D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0]),
                    D3D11_SDK_VERSION,
                    Some(&mut device),
                    None,
                    Some(&mut context),
                )
            }
            .ok()?;
            Some((name, Harness::on(device?, context?)?))
        })
        .collect()
}

/// LIMUSIC: text drawn after a rounded clip, outside it, is there, and `b2` is never left unbound
/// between clips: an Intel UHD then lost that text in a wide window. A scene this small does not set
/// the driver off, so the binding is checked as well as the pixels.
#[test]
fn text_outside_a_rounded_clip_is_drawn_on_every_adapter() {
    for (name, mut harness) in harness_per_adapter() {
        let extent = device_size(256, 256);
        let text = |x: f32, y: f32, tile: AtlasTile| SubpixelSprite {
            order: 0,
            pad: 0,
            bounds: sp(x, y, 16., 16.),
            content_mask: no_mask(),
            color: Hsla::from(rgba(0xffffffff)),
            tile,
            transformation: TransformationMatrix::unit(),
        };
        let build = |harness: &Harness, clipped: bool| {
            let mut root = Scene::default();
            root.insert_primitive(quad(sp(0., 0., 256., 256.), Hsla::from(rgba(0x000000ff))));
            for (n, y) in [(0u32, 20.), (1, 120.)] {
                if clipped {
                    let mut pill = Scene::default();
                    let fill = Hsla::from(rgba(0x222222ff));
                    pill.insert_primitive(quad(sp(100., y, 120., 40.), fill));
                    pill.insert_primitive(text(150., y + 12., glyph_tile(harness, 1, true)));
                    let mut pill = wrap_rounded_clip(pill, sp(100., y, 120., 40.), 20., n);
                    root.layers.frames.push(pill.layers.frames.pop().unwrap());
                    root.insert_primitive(pill.polychrome_sprites.pop().unwrap());
                }
                root.insert_primitive(text(20., y + 60., glyph_tile(harness, 2 + n, true)));
            }
            root.finish();
            root
        };
        let (with, without) = (build(&harness, true), build(&harness, false));
        let plain = harness.render(&without, extent, rgba(0x000000ff));
        for frame in 0..4 {
            let pixels = harness.render(&with, extent, rgba(0x000000ff));
            for y in [80, 180] {
                for (x, y) in (0..16).flat_map(|x| (0..16).map(move |dy| (20 + x, y + dy))) {
                    let (got, want) = (pixel(&pixels, 256, x, y), pixel(&plain, 256, x, y));
                    assert_eq!(got, want, "{name}, frame {frame}, at {x}, {y}");
                }
            }
            let lit = (80..96).any(|y| pixel(&pixels, 256, 28, y)[0] > 40);
            assert!(lit, "{name}: the glyph itself is visible");
            let mut bound = [None];
            unsafe { harness.context.PSGetConstantBuffers(2, Some(&mut bound)) };
            assert!(bound[0].is_some(), "{name}: b2 says no clip, it is never left unbound");
        }
    }
}

#[test]
fn partial_damage_multi_rect_culling_matches_full_render() {
    let Some(mut harness) = Harness::new() else {
        eprintln!("skipped: no Direct3D 11 device");
        return;
    };
    let extent = device_size(512, 512);
    let bg = Hsla::from(rgba(0x0b0e14ff));

    let make = |top_left_color: Rgba, bottom_right_color: Rgba| {
        let mut root = Scene::default();
        root.insert_primitive(quad(sp(0., 0., 512., 512.), bg));
        // Untouched rounded-clip card in the middle (must be completely culled out of partial draw).
        let mut card_leaf = Scene::default();
        card_leaf.insert_primitive(quad(sp(180., 180., 120., 120.), Hsla::from(rgba(0x4466aaff))));
        let mut card = wrap_rounded_clip(card_leaf, sp(180., 180., 120., 120.), 24., 0);
        let frame = card.layers.frames.pop().unwrap();
        let sprite = card.polychrome_sprites.pop().unwrap();
        root.layers.frames.push(frame);
        root.insert_primitive(sprite);

        // Two far-apart elements that change simultaneously -> 2 disjoint dirty rects.
        root.insert_primitive(quad(sp(12., 12., 40., 40.), Hsla::from(top_left_color)));
        root.insert_primitive(quad(sp(440., 440., 48., 48.), Hsla::from(bottom_right_color)));
        root.finish();
        root
    };

    let scene_a = make(rgba(0xee3355ff), rgba(0x22bb77ff));
    let scene_b = make(rgba(0xffcc22ff), rgba(0x9944ffff));
    let (plan, partial_pixels) =
        harness.render_partial_after(&scene_a, &scene_b, extent, rgba(0xffffffff));
    match &plan {
        DamagePlan::Partial(rects) => {
            assert_eq!(rects.len(), 2, "expected 2 disjoint dirty rects, got {rects:?}");
        }
        other => panic!("expected multi-rect partial plan, got {other:?}"),
    }
    let full_pixels = harness.render(&scene_b, extent, rgba(0xffffffff));
    assert_same_pixels(&partial_pixels, &full_pixels, 512);
}
