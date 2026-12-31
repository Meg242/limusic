use std::{
    sync::{LazyLock, OnceLock},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use gpui::{FrameRequestSource, refresh_interval_from_hz};
use gpui_util::ResultExt;
use windows::{
    Win32::{
        Foundation::{HWND, LUID},
        Graphics::{
            Dwm::{DWM_TIMING_INFO, DwmFlush, DwmGetCompositionTimingInfo},
            Dxgi::{CreateDXGIFactory1, IDXGIFactory1, IDXGIOutput},
            Gdi::{
                DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW, HMONITOR,
                MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow,
            },
        },
        System::{
            LibraryLoader::{GetModuleHandleW, GetProcAddress},
            Performance::QueryPerformanceFrequency,
        },
    },
    core::{PCWSTR, s, w},
};

static QPC_TICKS_PER_SECOND: LazyLock<u64> = LazyLock::new(|| {
    let mut frequency = 0;
    // On systems that run Windows XP or later, the function will always succeed and
    // will thus never return zero.
    unsafe { QueryPerformanceFrequency(&mut frequency).unwrap() };
    frequency as u64
});

const VSYNC_INTERVAL_THRESHOLD: Duration = Duration::from_millis(1);
const IMMEDIATE_RETURN_THRESHOLD: Duration = Duration::from_micros(250);
const DEFAULT_VSYNC_INTERVAL: Duration = Duration::from_micros(16_666); // ~60Hz
const REENUM_COOLDOWN: Duration = Duration::from_secs(1);
const MAX_CONSECUTIVE_IMMEDIATE_RETURNS: u8 = 8;
const CCHDEVICENAME: usize = 32;

pub(crate) struct VSyncProvider {
    interval: Duration,
    f: Box<dyn Fn() -> bool>,
}

impl VSyncProvider {
    #[allow(dead_code)]
    pub(crate) fn new() -> Self {
        let interval = get_dwm_interval()
            .context("Failed to get DWM interval")
            .log_err()
            .unwrap_or(DEFAULT_VSYNC_INTERVAL);
        let f = Box::new(|| unsafe { DwmFlush().is_ok() });
        Self { interval, f }
    }

    #[allow(dead_code)]
    pub(crate) fn wait_for_vsync(&self) -> FrameRequestSource {
        let vsync_start = Instant::now();
        let wait_succeeded = (self.f)();
        let elapsed = vsync_start.elapsed();
        // DwmFlush and DCompositionWaitForCompositorClock returns very early
        // instead of waiting until vblank when the monitor goes to sleep or is
        // unplugged (nothing to present due to desktop occlusion). We use 1ms as
        // a threshold for the duration of the wait functions and fallback to
        // Sleep() if it returns before that. This could happen during normal
        // operation for the first call after the vsync thread becomes non-idle,
        // but it shouldn't happen often.
        if !wait_succeeded || elapsed < VSYNC_INTERVAL_THRESHOLD {
            log::trace!("VSyncProvider::wait_for_vsync() took less time than expected");
            std::thread::sleep(self.interval);
            FrameRequestSource::LocalSchedule
        } else {
            FrameRequestSource::NativeCallback
        }
    }
}

pub(crate) fn monitor_for_hwnd(hwnd: HWND) -> isize {
    if hwnd.is_invalid() {
        return 0;
    }
    let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    if monitor.is_invalid() {
        0
    } else {
        monitor.0 as isize
    }
}

pub(crate) fn is_valid_monitor(mon: isize) -> bool {
    hmonitor_from_id(mon).is_some_and(|hmonitor| get_monitor_info(hmonitor).is_some())
}

fn hmonitor_from_id(mon: isize) -> Option<HMONITOR> {
    if mon == 0 {
        None
    } else {
        Some(HMONITOR(mon as *mut std::ffi::c_void))
    }
}

#[repr(C)]
struct D3dkmtOpenAdapterFromGdiDisplayName {
    device_name: [u16; CCHDEVICENAME],
    adapter: u32,
    adapter_luid: LUID,
    vid_pn_source_id: u32,
}

#[repr(C)]
struct D3dkmtWaitForVerticalBlankEvent {
    adapter: u32,
    device: u32,
    vid_pn_source_id: u32,
}

#[repr(C)]
struct D3dkmtCloseAdapter {
    adapter: u32,
}

type OpenAdapterFromGdiDisplayNameFn =
    unsafe extern "system" fn(*mut D3dkmtOpenAdapterFromGdiDisplayName) -> i32;
type WaitForVerticalBlankEventFn =
    unsafe extern "system" fn(*const D3dkmtWaitForVerticalBlankEvent) -> i32;
type CloseAdapterFn = unsafe extern "system" fn(*const D3dkmtCloseAdapter) -> i32;

struct D3dkmtFns {
    open_adapter: OpenAdapterFromGdiDisplayNameFn,
    wait_vblank: WaitForVerticalBlankEventFn,
    close_adapter: CloseAdapterFn,
}

fn d3dkmt_fns() -> Option<&'static D3dkmtFns> {
    static FNS: OnceLock<Option<D3dkmtFns>> = OnceLock::new();
    FNS.get_or_init(|| unsafe {
        let gdi32 = GetModuleHandleW(w!("gdi32.dll")).ok()?;
        let open_adapter = GetProcAddress(gdi32, s!("D3DKMTOpenAdapterFromGdiDisplayName"))?;
        let wait_vblank = GetProcAddress(gdi32, s!("D3DKMTWaitForVerticalBlankEvent"))?;
        let close_adapter = GetProcAddress(gdi32, s!("D3DKMTCloseAdapter"))?;
        Some(D3dkmtFns {
            open_adapter: std::mem::transmute::<_, OpenAdapterFromGdiDisplayNameFn>(open_adapter),
            wait_vblank: std::mem::transmute::<_, WaitForVerticalBlankEventFn>(wait_vblank),
            close_adapter: std::mem::transmute::<_, CloseAdapterFn>(close_adapter),
        })
    })
    .as_ref()
}

struct D3dkmtOutput {
    adapter: u32,
    vid_pn_source_id: u32,
}

impl D3dkmtOutput {
    fn open(hmonitor: HMONITOR) -> Option<Self> {
        let fns = d3dkmt_fns()?;
        let info = get_monitor_info(hmonitor)?;
        let mut open = D3dkmtOpenAdapterFromGdiDisplayName {
            device_name: info.szDevice,
            adapter: 0,
            adapter_luid: LUID::default(),
            vid_pn_source_id: 0,
        };
        let status = unsafe { (fns.open_adapter)(&mut open) };
        if status >= 0 && open.adapter != 0 {
            Some(Self {
                adapter: open.adapter,
                vid_pn_source_id: open.vid_pn_source_id,
            })
        } else {
            None
        }
    }

    fn wait_for_vblank(&self) -> bool {
        let Some(fns) = d3dkmt_fns() else {
            return false;
        };
        let wait = D3dkmtWaitForVerticalBlankEvent {
            adapter: self.adapter,
            device: 0,
            vid_pn_source_id: self.vid_pn_source_id,
        };
        unsafe { (fns.wait_vblank)(&wait) >= 0 }
    }
}

impl Drop for D3dkmtOutput {
    fn drop(&mut self) {
        if let Some(fns) = d3dkmt_fns() {
            let close = D3dkmtCloseAdapter {
                adapter: self.adapter,
            };
            unsafe {
                (fns.close_adapter)(&close);
            }
        }
    }
}

enum NativeMonitorOutput {
    Dxgi(IDXGIOutput),
    D3dkmt(D3dkmtOutput),
}

trait MonitorBackendOps {
    type Output;

    fn resolve_primary(&mut self, mon: isize) -> Option<Self::Output>;
    fn resolve_secondary(&mut self, mon: isize) -> Option<Self::Output>;
    fn is_primary(&self, output: &Self::Output) -> bool;
    fn wait_output(&mut self, output: &Self::Output) -> (bool, Duration);
    fn wait_dwm(&mut self) -> (bool, Duration);
    fn refresh_interval(&mut self, mon: isize) -> Duration;
    fn sleep(&mut self, duration: Duration);
}

struct NativeMonitorOps;

impl MonitorBackendOps for NativeMonitorOps {
    type Output = NativeMonitorOutput;

    fn resolve_primary(&mut self, mon: isize) -> Option<Self::Output> {
        let hmonitor = hmonitor_from_id(mon)?;
        find_dxgi_output(hmonitor).map(NativeMonitorOutput::Dxgi)
    }

    fn resolve_secondary(&mut self, mon: isize) -> Option<Self::Output> {
        let hmonitor = hmonitor_from_id(mon)?;
        D3dkmtOutput::open(hmonitor).map(NativeMonitorOutput::D3dkmt)
    }

    fn is_primary(&self, output: &Self::Output) -> bool {
        matches!(output, NativeMonitorOutput::Dxgi(_))
    }

    fn wait_output(&mut self, output: &Self::Output) -> (bool, Duration) {
        let start = Instant::now();
        let ok = match output {
            NativeMonitorOutput::Dxgi(dxgi) => unsafe { dxgi.WaitForVBlank().is_ok() },
            NativeMonitorOutput::D3dkmt(d3dkmt) => d3dkmt.wait_for_vblank(),
        };
        (ok, start.elapsed())
    }

    fn wait_dwm(&mut self) -> (bool, Duration) {
        let start = Instant::now();
        let ok = unsafe { DwmFlush().is_ok() };
        (ok, start.elapsed())
    }

    fn refresh_interval(&mut self, mon: isize) -> Duration {
        monitor_refresh_interval(hmonitor_from_id(mon))
    }

    fn sleep(&mut self, duration: Duration) {
        std::thread::sleep(duration);
    }
}

enum MonitorWaitState<O> {
    Unresolved,
    Ready(O),
    FallbackDwm { retry_after: Option<Instant> },
    Cooldown { until: Instant },
}

struct MonitorVSyncCore<B: MonitorBackendOps> {
    mon: isize,
    state: MonitorWaitState<B::Output>,
    interval: Duration,
    last_epoch: u64,
    consecutive_immediate: u8,
    ops: B,
}

impl<B: MonitorBackendOps> MonitorVSyncCore<B> {
    fn new(mon: isize, mut ops: B) -> Self {
        let interval = ops.refresh_interval(mon);
        let state = if mon == 0 {
            MonitorWaitState::FallbackDwm { retry_after: None }
        } else {
            MonitorWaitState::Unresolved
        };
        Self {
            mon,
            state,
            interval,
            last_epoch: 0,
            consecutive_immediate: 0,
            ops,
        }
    }

    fn wait_for_monitor(&mut self, device_epoch: u64) -> FrameRequestSource {
        if device_epoch != self.last_epoch {
            self.last_epoch = device_epoch;
            self.consecutive_immediate = 0;
            self.interval = self.ops.refresh_interval(self.mon);
            self.state = if self.mon == 0 {
                MonitorWaitState::FallbackDwm { retry_after: None }
            } else {
                MonitorWaitState::Unresolved
            };
        }

        let now = Instant::now();
        match &self.state {
            MonitorWaitState::Cooldown { until } if now >= *until => {
                self.state = MonitorWaitState::Unresolved;
            }
            MonitorWaitState::FallbackDwm {
                retry_after: Some(until),
            } if now >= *until => {
                self.state = MonitorWaitState::Unresolved;
            }
            _ => {}
        }

        if matches!(self.state, MonitorWaitState::Unresolved) {
            self.interval = self.ops.refresh_interval(self.mon);
            self.consecutive_immediate = 0;
            if let Some(output) = self
                .ops
                .resolve_primary(self.mon)
                .or_else(|| self.ops.resolve_secondary(self.mon))
            {
                self.state = MonitorWaitState::Ready(output);
            } else {
                self.state = MonitorWaitState::FallbackDwm {
                    retry_after: (self.mon != 0).then(|| Instant::now() + REENUM_COOLDOWN),
                };
            }
        }

        match &self.state {
            MonitorWaitState::Ready(output) => {
                let was_primary = self.ops.is_primary(output);
                let (wait_succeeded, elapsed) = self.ops.wait_output(output);

                if wait_succeeded && elapsed >= VSYNC_INTERVAL_THRESHOLD {
                    self.consecutive_immediate = 0;
                    return FrameRequestSource::NativeCallback;
                }

                let should_invalidate = if !wait_succeeded {
                    true
                } else if elapsed < IMMEDIATE_RETURN_THRESHOLD {
                    self.consecutive_immediate = self.consecutive_immediate.saturating_add(1);
                    self.consecutive_immediate >= MAX_CONSECUTIVE_IMMEDIATE_RETURNS
                } else {
                    // Legitimate short wait (250 us .. 1 ms, e.g. waking close to a 240 Hz VBlank):
                    // preserve the < 1 ms sleep guard for this tick without demoting the backend.
                    self.consecutive_immediate = 0;
                    false
                };

                if should_invalidate {
                    self.consecutive_immediate = 0;
                    if was_primary && let Some(secondary) = self.ops.resolve_secondary(self.mon) {
                        let (fallback_ok, fallback_elapsed) = self.ops.wait_output(&secondary);
                        if fallback_ok && fallback_elapsed >= VSYNC_INTERVAL_THRESHOLD {
                            self.state = MonitorWaitState::Ready(secondary);
                            return FrameRequestSource::NativeCallback;
                        }
                    }
                    self.state = MonitorWaitState::Cooldown {
                        until: Instant::now() + REENUM_COOLDOWN,
                    };
                }

                self.interval = self.ops.refresh_interval(self.mon);
                log::trace!(
                    "MonitorVSyncWaiter({:#x}) wait failed or returned early ({elapsed:?})",
                    self.mon
                );
                self.ops.sleep(self.interval);
                FrameRequestSource::LocalSchedule
            }
            MonitorWaitState::FallbackDwm { .. } => {
                let (wait_succeeded, elapsed) = self.ops.wait_dwm();
                if !wait_succeeded || elapsed < VSYNC_INTERVAL_THRESHOLD {
                    self.interval = self.ops.refresh_interval(self.mon);
                    log::trace!("MonitorVSyncWaiter DwmFlush fallback returned early");
                    self.ops.sleep(self.interval);
                    FrameRequestSource::LocalSchedule
                } else {
                    FrameRequestSource::NativeCallback
                }
            }
            MonitorWaitState::Cooldown { .. } => {
                self.ops.sleep(self.interval);
                FrameRequestSource::LocalSchedule
            }
            MonitorWaitState::Unresolved => unreachable!(),
        }
    }
}

pub(crate) struct MonitorVSyncWaiter {
    core: MonitorVSyncCore<NativeMonitorOps>,
}

impl MonitorVSyncWaiter {
    pub(crate) fn new(mon: isize) -> Self {
        Self {
            core: MonitorVSyncCore::new(mon, NativeMonitorOps),
        }
    }

    pub(crate) fn wait_for_monitor(&mut self, device_epoch: u64) -> FrameRequestSource {
        self.core.wait_for_monitor(device_epoch)
    }
}

fn find_dxgi_output(hmonitor: HMONITOR) -> Option<IDXGIOutput> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1().ok()? };
    for adapter_index in 0u32.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(adapter_index) }) else {
            break;
        };
        for output_index in 0u32.. {
            let Ok(output) = (unsafe { adapter.EnumOutputs(output_index) }) else {
                break;
            };
            if let Ok(desc) = unsafe { output.GetDesc() }
                && desc.Monitor == hmonitor
            {
                return Some(output);
            }
        }
    }
    None
}

fn get_monitor_info(hmonitor: HMONITOR) -> Option<MONITORINFOEXW> {
    let mut monitor_info: MONITORINFOEXW = unsafe { std::mem::zeroed() };
    monitor_info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
    let status = unsafe {
        GetMonitorInfoW(
            hmonitor,
            &mut monitor_info as *mut MONITORINFOEXW as *mut MONITORINFO,
        )
    };
    status.as_bool().then_some(monitor_info)
}

fn refresh_interval_for_device(device_name: &[u16; CCHDEVICENAME]) -> Option<Duration> {
    let mut mode = DEVMODEW {
        dmSize: std::mem::size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    let found = unsafe {
        EnumDisplaySettingsW(
            PCWSTR(device_name.as_ptr()),
            ENUM_CURRENT_SETTINGS,
            &mut mode,
        )
    };
    if !found.as_bool() || mode.dmDisplayFrequency <= 1 {
        return None;
    }
    refresh_interval_from_hz(f64::from(mode.dmDisplayFrequency))
}

fn monitor_refresh_interval(hmonitor: Option<HMONITOR>) -> Duration {
    if let Some(hmonitor) = hmonitor
        && !hmonitor.is_invalid()
        && let Some(info) = get_monitor_info(hmonitor)
        && let Some(interval) = refresh_interval_for_device(&info.szDevice)
    {
        return interval;
    }
    get_dwm_interval()
        .context("Failed to get DWM interval")
        .log_err()
        .unwrap_or(DEFAULT_VSYNC_INTERVAL)
}

fn get_dwm_interval() -> Result<Duration> {
    let mut timing_info = DWM_TIMING_INFO {
        cbSize: std::mem::size_of::<DWM_TIMING_INFO>() as u32,
        ..Default::default()
    };
    unsafe { DwmGetCompositionTimingInfo(HWND::default(), &mut timing_info) }?;
    let interval = retrieve_duration(timing_info.qpcRefreshPeriod, *QPC_TICKS_PER_SECOND);
    // Check for interval values that are impossibly low. A 29 microsecond
    // interval was seen (from a qpcRefreshPeriod of 60).
    if interval < VSYNC_INTERVAL_THRESHOLD {
        Ok(retrieve_duration(
            timing_info.rateRefresh.uiDenominator as u64,
            timing_info.rateRefresh.uiNumerator as u64,
        ))
    } else {
        Ok(interval)
    }
}

#[inline]
fn retrieve_duration(counts: u64, ticks_per_second: u64) -> Duration {
    let ticks_per_microsecond = ticks_per_second / 1_000_000;
    Duration::from_micros(counts / ticks_per_microsecond)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn successful_compositor_wait_reports_native_callback() {
        let provider = VSyncProvider {
            interval: Duration::ZERO,
            f: Box::new(|| {
                std::thread::sleep(VSYNC_INTERVAL_THRESHOLD * 2);
                true
            }),
        };

        assert_eq!(
            provider.wait_for_vsync(),
            FrameRequestSource::NativeCallback
        );
    }

    #[test]
    fn failed_compositor_wait_reports_local_schedule_even_after_threshold() {
        let provider = VSyncProvider {
            interval: Duration::ZERO,
            f: Box::new(|| {
                std::thread::sleep(VSYNC_INTERVAL_THRESHOLD * 2);
                false
            }),
        };

        assert_eq!(provider.wait_for_vsync(), FrameRequestSource::LocalSchedule);
    }

    #[test]
    fn invalid_hwnd_returns_zero_monitor() {
        assert_eq!(monitor_for_hwnd(HWND::default()), 0);
        assert!(!is_valid_monitor(0));
    }

    #[derive(Clone, Copy)]
    enum MockOutput {
        Primary,
        Secondary,
    }

    struct MockOps {
        primary_available: bool,
        secondary_available: bool,
        primary_wait: (bool, Duration),
        secondary_wait: (bool, Duration),
        dwm_wait: (bool, Duration),
        interval: Duration,
        primary_resolves: usize,
        secondary_resolves: usize,
        dwm_waits: usize,
        sleeps: Vec<Duration>,
    }

    impl MockOps {
        fn new(interval: Duration) -> Self {
            Self {
                primary_available: true,
                secondary_available: false,
                primary_wait: (true, VSYNC_INTERVAL_THRESHOLD * 2),
                secondary_wait: (true, VSYNC_INTERVAL_THRESHOLD * 2),
                dwm_wait: (true, VSYNC_INTERVAL_THRESHOLD * 2),
                interval,
                primary_resolves: 0,
                secondary_resolves: 0,
                dwm_waits: 0,
                sleeps: Vec::new(),
            }
        }
    }

    impl MonitorBackendOps for MockOps {
        type Output = MockOutput;

        fn resolve_primary(&mut self, _mon: isize) -> Option<Self::Output> {
            self.primary_resolves += 1;
            self.primary_available.then_some(MockOutput::Primary)
        }

        fn resolve_secondary(&mut self, _mon: isize) -> Option<Self::Output> {
            self.secondary_resolves += 1;
            self.secondary_available.then_some(MockOutput::Secondary)
        }

        fn is_primary(&self, output: &Self::Output) -> bool {
            matches!(output, MockOutput::Primary)
        }

        fn wait_output(&mut self, output: &Self::Output) -> (bool, Duration) {
            match output {
                MockOutput::Primary => self.primary_wait,
                MockOutput::Secondary => self.secondary_wait,
            }
        }

        fn wait_dwm(&mut self) -> (bool, Duration) {
            self.dwm_waits += 1;
            self.dwm_wait
        }

        fn refresh_interval(&mut self, _mon: isize) -> Duration {
            self.interval
        }

        fn sleep(&mut self, duration: Duration) {
            self.sleeps.push(duration);
        }
    }

    #[test]
    fn monitor_waiter_caches_output_and_re_resolves_on_device_epoch() {
        let mut core = MonitorVSyncCore::new(0x1234, MockOps::new(Duration::from_micros(6_944)));

        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert!(core.ops.sleeps.is_empty());

        // Bumping device_epoch clears the cached output immediately.
        assert_eq!(core.wait_for_monitor(1), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 2);
    }

    #[test]
    fn monitor_waiter_falls_back_to_secondary_on_hard_error() {
        let mut ops = MockOps::new(Duration::from_micros(6_944));
        ops.secondary_available = true;
        ops.primary_wait = (false, Duration::from_millis(4));
        let mut core = MonitorVSyncCore::new(0x5678, ops);

        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);
        assert!(core.ops.sleeps.is_empty());

        // Subsequent waits stay on the cached secondary backend without re-enumerating.
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);
    }

    #[test]
    fn short_valid_240hz_wait_sleeps_tick_without_demoting_backend() {
        let interval = Duration::from_micros(4_166);
        let mut ops = MockOps::new(interval);
        ops.secondary_available = true;
        // Between 250 us and 1 ms: legitimate wakeup close to 240 Hz VBlank.
        ops.primary_wait = (true, Duration::from_micros(500));
        let mut core = MonitorVSyncCore::new(0x2400, ops);

        for _ in 0..16 {
            assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        }
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 0);
        assert_eq!(core.ops.sleeps.len(), 16);

        // Next full VBlank immediately resumes NativeCallback on the same primary output.
        core.ops.primary_wait = (true, interval);
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 0);
    }

    #[test]
    fn eight_consecutive_immediate_returns_enter_cooldown_without_spin() {
        let interval = Duration::from_micros(6_944);
        let mut ops = MockOps::new(interval);
        ops.primary_wait = (true, Duration::from_micros(50));
        let mut core = MonitorVSyncCore::new(0x9abc, ops);

        // 7 immediate returns followed by a >= 250 us short wait resets the streak.
        for _ in 0..(MAX_CONSECUTIVE_IMMEDIATE_RETURNS - 1) {
            assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        }
        assert_eq!(core.ops.secondary_resolves, 0);
        core.ops.primary_wait = (true, Duration::from_micros(400));
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        assert_eq!(core.consecutive_immediate, 0);

        // 8 consecutive < 250 us returns invalidate into cooldown.
        core.ops.primary_wait = (true, Duration::from_micros(50));
        for _ in 0..MAX_CONSECUTIVE_IMMEDIATE_RETURNS {
            assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        }
        assert!(matches!(core.state, MonitorWaitState::Cooldown { .. }));
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);

        // During cooldown, no DXGI/D3DKMT re-enumeration occurs and it sleeps monitor_interval.
        let sleeps_before = core.ops.sleeps.len();
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);
        assert_eq!(core.ops.sleeps.len(), sleeps_before + 1);
        assert_eq!(core.ops.sleeps.last().copied(), Some(interval));
    }

    #[test]
    fn null_monitor_uses_dwm_fallback_with_early_return_guard() {
        let interval = Duration::from_micros(4_166);
        let mut ops = MockOps::new(interval);
        ops.dwm_wait = (true, Duration::ZERO);
        let mut core = MonitorVSyncCore::new(0, ops);

        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        assert_eq!(core.ops.primary_resolves, 0);
        assert_eq!(core.ops.dwm_waits, 1);
        assert_eq!(core.ops.sleeps, vec![interval]);

        core.ops.dwm_wait = (true, VSYNC_INTERVAL_THRESHOLD * 2);
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.dwm_waits, 2);
    }

    #[test]
    fn monitor_waiter_device_epoch_clears_cooldown_immediately() {
        let interval = Duration::from_micros(6_944);
        let mut ops = MockOps::new(interval);
        ops.primary_wait = (false, Duration::ZERO);
        let mut core = MonitorVSyncCore::new(0x1357, ops);

        // Failure without secondary output enters cooldown.
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        assert_eq!(core.ops.primary_resolves, 1);

        // While in cooldown at the same epoch, no re-enumeration occurs.
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::LocalSchedule);
        assert_eq!(core.ops.primary_resolves, 1);

        // Recovery bumps device_epoch: cooldown clears and output re-resolves immediately.
        core.ops.primary_wait = (true, VSYNC_INTERVAL_THRESHOLD * 2);
        assert_eq!(core.wait_for_monitor(1), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 2);
    }

    #[test]
    fn monitor_waiter_no_output_found_falls_back_to_dwm_without_spinning() {
        let interval = Duration::from_micros(16_666);
        let mut ops = MockOps::new(interval);
        ops.primary_available = false;
        ops.secondary_available = false;
        ops.dwm_wait = (true, VSYNC_INTERVAL_THRESHOLD * 2);
        let mut core = MonitorVSyncCore::new(0x2468, ops);

        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);
        assert_eq!(core.ops.dwm_waits, 1);

        // Stays on DWM fallback during cooldown without re-enumerating DXGI/D3DKMT.
        assert_eq!(core.wait_for_monitor(0), FrameRequestSource::NativeCallback);
        assert_eq!(core.ops.primary_resolves, 1);
        assert_eq!(core.ops.secondary_resolves, 1);
        assert_eq!(core.ops.dwm_waits, 2);
    }
}
