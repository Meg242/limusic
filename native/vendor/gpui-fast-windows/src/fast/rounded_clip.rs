// Modified by Longbridge for gpui-fast.
//! Rounded scopes evaluate padding-edge geometry directly in the colour shader.
//! Up to 16 nested scopes are uploaded into a persistent dynamic constant buffer
//! (`b2`) with zero per-frame texture allocations; deeper nesting falls back to
//! an immutable geometry texture (`t15`). Each child appends its geometry and
//! restores the enclosing stack afterward; no mask render targets or passes are
//! needed.

use std::{path::PathBuf, slice};

use anyhow::{Context as _, Result};
use gpui::{AtlasTextureId, LayerFrame, Scene};
use windows::{
    Win32::{
        Foundation::RECT,
        Graphics::Direct3D11::{
            D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_SHADER_RESOURCE, D3D11_BUFFER_DESC,
            D3D11_CPU_ACCESS_WRITE, D3D11_MAP_WRITE_DISCARD, D3D11_SUBRESOURCE_DATA,
            D3D11_TEXTURE2D_DESC, D3D11_USAGE_DYNAMIC, D3D11_USAGE_IMMUTABLE, ID3D11Buffer,
            ID3D11Device, ID3D11DeviceContext, ID3D11RenderTargetView, ID3D11ShaderResourceView,
            ID3D11Texture2D,
        },
        Graphics::Dxgi::Common::{DXGI_FORMAT_R32G32B32A32_FLOAT, DXGI_SAMPLE_DESC},
    },
    core::Interface as _,
};

use crate::directx_renderer::{
    DirectXRenderPipelines, create_path_intermediate_msaa_texture_and_view,
    create_path_intermediate_texture,
};
use crate::fast::frame::{FrameState, PathTargets, Target, draw_scene_masked};

const INLINE_CAPACITY: usize = 16;

pub(crate) fn shader_path(original: PathBuf, out_dir: &str) -> PathBuf {
    if original
        .file_name()
        .is_some_and(|name| name == "shaders.hlsl")
    {
        PathBuf::from(out_dir).join("rounded_clip_shaders.hlsl")
    } else {
        original
    }
}

pub(crate) fn group(scene: &Scene, texture: AtlasTextureId) -> Option<&LayerFrame> {
    if texture.index < 0xF100_0000 {
        return None;
    }
    let key = texture.index - 0xF000_0000;
    scene
        .layers
        .frames
        .iter()
        .find(|frame| frame.key.0 == key && frame.tile_size == 0)
}

#[derive(Default)]
pub(crate) struct Masks {
    device: Option<ID3D11Device>,
    params_buffer: Option<ID3D11Buffer>,
    /// LIMUSIC: no clips, all zeroes. See [`Masks::ensure_empty_buffer`].
    empty_buffer: Option<ID3D11Buffer>,
    clips: Vec<Clip>,
    bound_clips: Vec<Clip>,
    bound_active: bool,
    bound_texture: bool,
    paths: Vec<PathSlot>,
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq)]
pub(crate) struct Clip {
    pub(crate) bounds: [f32; 4],
    pub(crate) horizontal: [f32; 4],
    pub(crate) vertical: [f32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct ClipParams {
    count: u32,
    use_texture: u32,
    _pad: [u32; 2],
    inline: [Clip; INLINE_CAPACITY],
}

const _: () = assert!(std::mem::size_of::<ClipParams>() == 16 + INLINE_CAPACITY * 48);
const _: () = assert!(std::mem::size_of::<ClipParams>() % 16 == 0);

struct PathSlot {
    size: (u32, u32),
    used: bool,
    image: PathImage,
}

#[derive(Clone)]
struct PathImage {
    intermediate: ID3D11Texture2D,
    view: Option<ID3D11ShaderResourceView>,
    msaa: ID3D11Texture2D,
    msaa_target: Option<ID3D11RenderTargetView>,
}

impl Masks {
    fn for_device(&mut self, device: &ID3D11Device) {
        if self.device.as_ref() != Some(device) {
            *self = Self {
                device: Some(device.clone()),
                ..Default::default()
            };
        }
    }

    fn ensure_params_buffer(&mut self, device: &ID3D11Device) -> Result<&ID3D11Buffer> {
        if self.params_buffer.is_none() {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: std::mem::size_of::<ClipParams>() as u32,
                Usage: D3D11_USAGE_DYNAMIC,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
                ..Default::default()
            };
            let mut buffer = None;
            unsafe {
                device.CreateBuffer(&desc, None, Some(&mut buffer))?;
            }
            self.params_buffer = buffer;
        }
        self.params_buffer
            .as_ref()
            .context("rounded clip params buffer")
    }

    /// LIMUSIC: what `b2` holds outside every clip. An unbound buffer should read as zero, which
    /// says "no clip" too, but on an Intel UHD a wide window then lost all its subpixel text
    /// outside the clips, as if the last one still held. Bound zeroes draw it.
    fn ensure_empty_buffer(&mut self, device: &ID3D11Device) -> Result<&ID3D11Buffer> {
        if self.empty_buffer.is_none() {
            let desc = D3D11_BUFFER_DESC {
                ByteWidth: std::mem::size_of::<ClipParams>() as u32,
                Usage: D3D11_USAGE_IMMUTABLE,
                BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
                ..Default::default()
            };
            let zeroes = [0u8; std::mem::size_of::<ClipParams>()];
            let data = D3D11_SUBRESOURCE_DATA {
                pSysMem: zeroes.as_ptr().cast(),
                ..Default::default()
            };
            let mut buffer = None;
            unsafe {
                device.CreateBuffer(&desc, Some(&data), Some(&mut buffer))?;
            }
            self.empty_buffer = buffer;
        }
        self.empty_buffer
            .as_ref()
            .context("empty rounded clip buffer")
    }

    fn write_params(&mut self, device: &ID3D11Device, context: &ID3D11DeviceContext) -> Result<()> {
        let count = u32::try_from(self.clips.len())?;
        let use_texture = u32::from(self.clips.len() > INLINE_CAPACITY);
        let mut inline = [Clip::default(); INLINE_CAPACITY];
        if use_texture == 0 {
            for (dst, src) in inline.iter_mut().zip(self.clips.iter()) {
                *dst = *src;
            }
        }
        let params = ClipParams {
            count,
            use_texture,
            _pad: [0; 2],
            inline,
        };
        let buffer = self.ensure_params_buffer(device)?;
        unsafe {
            let mut mapped = std::mem::zeroed();
            context.Map(buffer, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped))?;
            std::ptr::copy_nonoverlapping(&params, mapped.pData as *mut ClipParams, 1);
            context.Unmap(buffer, 0);
        }
        Ok(())
    }

    fn clip_view(&self, device: &ID3D11Device) -> Result<Option<ID3D11ShaderResourceView>> {
        // Fallback for >16 nested rounded clips: three full-precision texels per edge.
        let desc = D3D11_TEXTURE2D_DESC {
            Width: 3,
            Height: u32::try_from(self.clips.len())?,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_IMMUTABLE,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            ..Default::default()
        };
        let data = D3D11_SUBRESOURCE_DATA {
            pSysMem: self.clips.as_ptr().cast(),
            SysMemPitch: std::mem::size_of::<Clip>() as u32,
            ..Default::default()
        };
        let mut texture = None;
        let mut view = None;
        unsafe {
            device.CreateTexture2D(&desc, Some(&data), Some(&mut texture))?;
            device.CreateShaderResourceView(
                texture.as_ref().context("clip geometry texture")?,
                None,
                Some(&mut view),
            )?;
        }
        Ok(view)
    }

    fn paths(&mut self, device: &ID3D11Device, size: (u32, u32)) -> Result<PathImage> {
        if let Some(slot) = self.paths.iter_mut().find(|slot| slot.size == size) {
            slot.used = true;
            return Ok(slot.image.clone());
        }
        let (intermediate, view) = create_path_intermediate_texture(device, size.0, size.1)?;
        let (msaa, msaa_target) =
            create_path_intermediate_msaa_texture_and_view(device, size.0, size.1)?;
        let image = PathImage {
            intermediate,
            view,
            msaa,
            msaa_target,
        };
        self.paths.push(PathSlot {
            size,
            used: true,
            image: image.clone(),
        });
        Ok(image)
    }
}

pub(crate) fn begin_frame(masks: &mut Masks) {
    masks.clips.clear();
    masks.bound_clips.clear();
    masks.bound_active = false;
    masks.bound_texture = false;
    masks.paths.retain(|slot| slot.used);
    for slot in &mut masks.paths {
        slot.used = false;
    }
}

/// Binds the current `masks.clips` stack to pixel shader constant buffer `b2`
/// (and `t15` only when nesting exceeds 16).
pub(crate) fn sync(target: &Target<'_>, masks: &mut Masks) -> Result<()> {
    masks.for_device(target.device);
    if masks.clips.is_empty() {
        if masks.bound_active {
            let empty = Some(masks.ensure_empty_buffer(target.device)?.clone());
            unsafe {
                target
                    .device_context
                    .PSSetConstantBuffers(2, Some(slice::from_ref(&empty)));
            }
            masks.bound_active = false;
        }
        if masks.bound_texture {
            let none_srv: Option<ID3D11ShaderResourceView> = None;
            unsafe {
                target
                    .device_context
                    .PSSetShaderResources(15, Some(slice::from_ref(&none_srv)));
            }
            masks.bound_texture = false;
        }
        masks.bound_clips.clear();
        return Ok(());
    }
    if masks.bound_active && masks.bound_clips == masks.clips {
        return Ok(());
    }
    masks.write_params(target.device, target.device_context)?;
    let cb = masks.params_buffer.clone();
    if masks.clips.len() > INLINE_CAPACITY {
        let view = masks.clip_view(target.device)?;
        unsafe {
            target
                .device_context
                .PSSetConstantBuffers(2, Some(slice::from_ref(&cb)));
            target
                .device_context
                .PSSetShaderResources(15, Some(slice::from_ref(&view)));
        }
        masks.bound_texture = true;
    } else {
        unsafe {
            target
                .device_context
                .PSSetConstantBuffers(2, Some(slice::from_ref(&cb)));
        }
        if masks.bound_texture {
            let none_srv: Option<ID3D11ShaderResourceView> = None;
            unsafe {
                target
                    .device_context
                    .PSSetShaderResources(15, Some(slice::from_ref(&none_srv)));
            }
            masks.bound_texture = false;
        }
    }
    masks.bound_active = true;
    masks.bound_clips.clear();
    masks.bound_clips.extend_from_slice(&masks.clips);
    Ok(())
}

/// Extracts the analytic rounded clip geometry and child scene for `group`.
pub(crate) fn clip_from_group<'a>(
    group: &'a LayerFrame,
    sprite: &gpui::PolychromeSprite,
) -> Option<(Clip, &'a Scene)> {
    let child = group.content.scene()?;
    let radii = child
        .layers
        .frames
        .iter()
        .find(|frame| frame.key.0 == u32::MAX)?
        .background;
    let b = sprite.bounds;
    let r = sprite.corner_radii;
    let clip = Clip {
        bounds: [b.origin.x.0, b.origin.y.0, b.right().0, b.bottom().0],
        horizontal: [
            r.top_left.0,
            r.top_right.0,
            r.bottom_right.0,
            r.bottom_left.0,
        ],
        vertical: [radii.r, radii.g, radii.b, radii.a],
    };
    Some((clip, child))
}

pub(crate) fn push_clip(target: &Target<'_>, masks: &mut Masks, clip: Clip) -> Result<()> {
    masks.for_device(target.device);
    masks.clips.push(clip);
    sync(target, masks)
}

pub(crate) fn pop_clip(target: &Target<'_>, masks: &mut Masks) -> Result<()> {
    masks.clips.pop();
    sync(target, masks)
}

/// Ensures `b2` holds no clips and `t15` is unbound on a fresh scene draw (before any clips run).
pub(crate) fn unbind(target: &Target<'_>, masks: &mut Masks) -> Result<()> {
    masks.clips.clear();
    masks.bound_active = true;
    masks.bound_texture = true;
    sync(target, masks)
}

pub(crate) fn draw_group(
    target: &Target<'_>,
    pipelines: &mut DirectXRenderPipelines,
    frame: &mut FrameState,
    group: &LayerFrame,
    sprite: &gpui::PolychromeSprite,
    scissor_rects: Option<&[RECT]>,
) -> Result<()> {
    let child = group.content.scene().context("rounded clip content")?;
    let radii = child
        .layers
        .frames
        .iter()
        .find(|frame| frame.key.0 == u32::MAX)
        .context("rounded clip geometry")?
        .background;
    frame.rounded_masks.for_device(target.device);
    let b = sprite.bounds;
    let r = sprite.corner_radii;
    frame.rounded_masks.clips.push(Clip {
        bounds: [b.origin.x.0, b.origin.y.0, b.right().0, b.bottom().0],
        horizontal: [
            r.top_left.0,
            r.top_right.0,
            r.bottom_right.0,
            r.bottom_left.0,
        ],
        vertical: [radii.r, radii.g, radii.b, radii.a],
    });
    let result = (|| {
        sync(target, &mut frame.rounded_masks)?;
        if target.paths.is_some() {
            return draw_scene_masked(target, pipelines, frame, child, scissor_rects);
        }
        // Fallback path when drawing into a scroll layer tile that has no path
        // intermediate textures of its own.
        let context = target.device_context;
        let mut parent = [None];
        unsafe {
            context.OMGetRenderTargets(Some(&mut parent), None);
        }
        let render_target = parent[0].clone().context("rounded clip render target")?;
        let resource = unsafe { render_target.GetResource()? };
        let texture: ID3D11Texture2D = resource.cast()?;
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe {
            texture.GetDesc(&mut desc);
        }
        let size = (desc.Width, desc.Height);
        let fallback = frame.rounded_masks.paths(target.device, size)?;
        let parent_view = Some(render_target);
        let content_target = Target {
            device: target.device,
            device_context: context,
            atlas: target.atlas,
            globals: target.globals,
            paths: Some(PathTargets {
                render_target_view: &parent_view,
                intermediate_texture: &fallback.intermediate,
                intermediate_srv: &fallback.view,
                msaa_texture: &fallback.msaa,
                msaa_view: &fallback.msaa_target,
            }),
        };
        draw_scene_masked(&content_target, pipelines, frame, child, scissor_rects)
    })();
    frame.rounded_masks.clips.pop();
    sync(target, &mut frame.rounded_masks)?;
    result
}
