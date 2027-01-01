use std::sync::OnceLock;

use anyhow::{Context, Result};
use gpui_util::ResultExt;
use itertools::Itertools;
use windows::Win32::{
    Foundation::{HMODULE, LUID},
    Graphics::{
        Direct3D::{
            D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_10_1,
            D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1,
        },
        Direct3D11::{
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_CREATE_DEVICE_DEBUG,
            D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS, D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS,
            D3D11_SDK_VERSION, D3D11CreateDevice, ID3D11Device, ID3D11DeviceContext,
        },
        Dxgi::{
            CreateDXGIFactory2, DXGI_CREATE_FACTORY_DEBUG, DXGI_CREATE_FACTORY_FLAGS,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, DXGI_GPU_PREFERENCE_MINIMUM_POWER, IDXGIAdapter1,
            IDXGIFactory6,
        },
        Gdi::HMONITOR,
    },
};
use windows::core::Interface;

/// LIMUSIC: optional explicit GPU preference override (`low`, `high`, `default`).
/// When unset, we match the DXGI adapter physically driving the window's monitor,
/// falling back to `DXGI_GPU_PREFERENCE_MINIMUM_POWER` before any window is shown
/// so hybrid laptops never wake a sleeping discrete GPU in the tray or copy across
/// adapters on the integrated panel.
pub(crate) fn gpu_pref_override() -> Option<&'static str> {
    static PREF: OnceLock<Option<String>> = OnceLock::new();
    PREF.get_or_init(|| {
        std::env::var("LIMUSIC_GPU_PREF")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| matches!(s.as_str(), "low" | "high" | "default"))
    })
    .as_deref()
}

#[inline]
pub(crate) fn luid_eq(a: LUID, b: LUID) -> bool {
    a.LowPart == b.LowPart && a.HighPart == b.HighPart
}

/// Returns the adapter LUID that physically drives `monitor`, if any DXGI output matches.
pub(crate) fn adapter_luid_for_monitor(
    dxgi_factory: &IDXGIFactory6,
    monitor: HMONITOR,
) -> Option<LUID> {
    if monitor.is_invalid() {
        return None;
    }
    for adapter_index in 0.. {
        let Ok(adapter) = (unsafe { dxgi_factory.EnumAdapters1(adapter_index) }) else {
            break;
        };
        for output_index in 0.. {
            let Ok(output) = (unsafe { adapter.EnumOutputs(output_index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { output.GetDesc() }
                && desc.Monitor == monitor
            {
                return unsafe { adapter.GetDesc1() }.ok().map(|d| d.AdapterLuid);
            }
        }
    }
    None
}

pub(crate) fn try_to_recover_from_device_lost<T>(mut f: impl FnMut() -> Result<T>) -> Result<T> {
    (0..5)
        .map(|i| {
            if i > 0 {
                // Add a small delay before retrying
                std::thread::sleep(std::time::Duration::from_millis(100 + i * 10));
            }
            f()
        })
        .find_or_last(Result::is_ok)
        .unwrap()
        .context("DirectXRenderer failed to recover from lost device after multiple attempts")
}

#[derive(Clone)]
pub(crate) struct DirectXDevices {
    pub(crate) adapter: IDXGIAdapter1,
    pub(crate) dxgi_factory: IDXGIFactory6,
    pub(crate) device: ID3D11Device,
    pub(crate) device_context: ID3D11DeviceContext,
}

impl DirectXDevices {
    pub(crate) fn new_for_monitor(preferred_monitor: Option<HMONITOR>) -> Result<Self> {
        let debug_layer_available = check_debug_layer_available();
        let dxgi_factory =
            get_dxgi_factory(debug_layer_available).context("Creating DXGI factory")?;
        let (adapter, device, device_context, feature_level) =
            get_adapter(&dxgi_factory, debug_layer_available, preferred_monitor)
                .context("Getting DXGI adapter")?;
        match feature_level {
            D3D_FEATURE_LEVEL_11_1 => {
                log::info!("Created device with Direct3D 11.1 feature level.")
            }
            D3D_FEATURE_LEVEL_11_0 => {
                log::info!("Created device with Direct3D 11.0 feature level.")
            }
            D3D_FEATURE_LEVEL_10_1 => {
                log::info!("Created device with Direct3D 10.1 feature level.")
            }
            _ => unreachable!(),
        }

        Ok(Self {
            adapter,
            dxgi_factory,
            device,
            device_context,
        })
    }

    pub(crate) fn adapter_luid(&self) -> Option<LUID> {
        unsafe { self.adapter.GetDesc1() }
            .ok()
            .map(|d| d.AdapterLuid)
    }
}

#[inline]
fn check_debug_layer_available() -> bool {
    #[cfg(debug_assertions)]
    {
        use windows::Win32::Graphics::Dxgi::{DXGIGetDebugInterface1, IDXGIInfoQueue};

        unsafe { DXGIGetDebugInterface1::<IDXGIInfoQueue>(0) }
            .log_err()
            .is_some()
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}

#[inline]
fn get_dxgi_factory(debug_layer_available: bool) -> Result<IDXGIFactory6> {
    let factory_flag = if debug_layer_available {
        DXGI_CREATE_FACTORY_DEBUG
    } else {
        #[cfg(debug_assertions)]
        log::warn!(
            "Failed to get DXGI debug interface. DirectX debugging features will be disabled."
        );
        DXGI_CREATE_FACTORY_FLAGS::default()
    };
    unsafe { Ok(CreateDXGIFactory2(factory_flag)?) }
}

fn try_create_for_adapter(
    adapter: IDXGIAdapter1,
    debug_layer_available: bool,
    reason: &str,
) -> Option<(
    IDXGIAdapter1,
    ID3D11Device,
    ID3D11DeviceContext,
    D3D_FEATURE_LEVEL,
)> {
    let gpu_name = unsafe { adapter.GetDesc1() }
        .ok()
        .map(|desc| {
            String::from_utf16_lossy(&desc.Description)
                .trim_matches(char::from(0))
                .to_string()
        })
        .unwrap_or_else(|| "unknown".into());
    let mut context: Option<ID3D11DeviceContext> = None;
    let mut feature_level = D3D_FEATURE_LEVEL::default();
    let device = get_device(
        &adapter,
        Some(&mut context),
        Some(&mut feature_level),
        debug_layer_available,
    )
    .log_err()?;
    log::info!("Using GPU ({reason}): {gpu_name}");
    Some((adapter, device, context.unwrap(), feature_level))
}

#[inline]
fn get_adapter(
    dxgi_factory: &IDXGIFactory6,
    debug_layer_available: bool,
    preferred_monitor: Option<HMONITOR>,
) -> Result<(
    IDXGIAdapter1,
    ID3D11Device,
    ID3D11DeviceContext,
    D3D_FEATURE_LEVEL,
)> {
    let pref_override = gpu_pref_override();

    // 1. Auto mode with a target monitor: match the adapter physically driving
    // that monitor so DWM avoids cross-adapter hybrid GPU copies.
    if pref_override.is_none()
        && let Some(monitor) = preferred_monitor.filter(|m| !m.is_invalid())
        && let Some(target_luid) = adapter_luid_for_monitor(dxgi_factory, monitor)
    {
        for adapter_index in 0.. {
            let Ok(adapter) = (unsafe { dxgi_factory.EnumAdapters1(adapter_index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { adapter.GetDesc1() }
                && luid_eq(desc.AdapterLuid, target_luid)
                && let Some(created) =
                    try_create_for_adapter(adapter, debug_layer_available, "monitor-matched")
            {
                return Ok(created);
            }
        }
    }

    // 2. Explicit preference override, or default minimum-power before any window
    // opens (keeps discrete GPUs asleep while running minimized in the tray).
    let dxgi_pref = match pref_override {
        Some("high") => Some((DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, "high-perf")),
        Some("low") => Some((DXGI_GPU_PREFERENCE_MINIMUM_POWER, "min-power")),
        Some("default") => None,
        _ => Some((DXGI_GPU_PREFERENCE_MINIMUM_POWER, "min-power")),
    };
    if let Some((pref, label)) = dxgi_pref {
        for adapter_index in 0.. {
            let Ok(adapter) =
                (unsafe { dxgi_factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(adapter_index, pref) })
            else {
                break;
            };
            if let Some(created) = try_create_for_adapter(adapter, debug_layer_available, label) {
                return Ok(created);
            }
        }
    }

    // 3. Legacy fallback: EnumAdapters(0..).
    for adapter_index in 0.. {
        let adapter: IDXGIAdapter1 = unsafe { dxgi_factory.EnumAdapters(adapter_index)?.cast()? };
        if let Some(created) = try_create_for_adapter(adapter, debug_layer_available, "default") {
            return Ok(created);
        }
    }

    unreachable!()
}

#[inline]
fn get_device(
    adapter: &IDXGIAdapter1,
    context: Option<*mut Option<ID3D11DeviceContext>>,
    feature_level: Option<*mut D3D_FEATURE_LEVEL>,
    debug_layer_available: bool,
) -> Result<ID3D11Device> {
    let mut device: Option<ID3D11Device> = None;
    let device_flags = if debug_layer_available {
        D3D11_CREATE_DEVICE_BGRA_SUPPORT | D3D11_CREATE_DEVICE_DEBUG
    } else {
        D3D11_CREATE_DEVICE_BGRA_SUPPORT
    };
    unsafe {
        D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            device_flags,
            // 4x MSAA is required for Direct3D Feature Level 10.1 or better
            Some(&[
                D3D_FEATURE_LEVEL_11_1,
                D3D_FEATURE_LEVEL_11_0,
                D3D_FEATURE_LEVEL_10_1,
            ]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            feature_level,
            context,
        )?;
    }
    let device = device.unwrap();
    let mut data = D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS::default();
    unsafe {
        device
            .CheckFeatureSupport(
                D3D11_FEATURE_D3D10_X_HARDWARE_OPTIONS,
                &mut data as *mut _ as _,
                std::mem::size_of::<D3D11_FEATURE_DATA_D3D10_X_HARDWARE_OPTIONS>() as u32,
            )
            .context("Checking GPU device feature support")?;
    }
    if data
        .ComputeShaders_Plus_RawAndStructuredBuffers_Via_Shader_4_x
        .as_bool()
    {
        Ok(device)
    } else {
        Err(anyhow::anyhow!(
            "Required feature StructuredBuffer is not supported by GPU/driver"
        ))
    }
}
