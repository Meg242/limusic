//! Zoom (the web's `zoom.svelte.ts`): everything in the window drawn larger or smaller.
//!
//! The web zooms its page. Here GPUI multiplies the screen's scale factor by the zoom (the
//! vendored `Window::set_zoom`, D103), so text, icons, covers and video are drawn at the screen's
//! own resolution at every size, and every page lays out again in its own pixels, sharp.
//!
//! A size counts only while a window filling the screen keeps [`ROOM`] of its own pixels: past that
//! a side panel holds a song or two and little else fits. That is looser than the window's floor,
//! which stopped a laptop at 125%. A smaller screen draws the largest size that counts there, and
//! the chosen one comes back on a bigger one.

use std::time::{Duration, Instant};

use gpui::{
    canvas, div, prelude::*, px, size, App, Context, DispatchPhase, FontWeight, Global, Hsla,
    PinchEvent, Pixels, ScrollDelta, ScrollEvent, Size, Task, Window,
};
use gpui_component::{button::ButtonVariants as _, ActiveTheme as _, Disableable as _};

use super::{motion, nav, widgets};
use crate::i18n::t;

/// Every size there is, the web's set (`LEVELS`) and three more past it for screens that have the
/// room. Keys, the wheel, the pinch, the bubble and Settings all walk this list.
pub const LEVELS: [f32; 13] = [0.5, 0.67, 0.75, 0.8, 0.9, 1., 1.1, 1.25, 1.5, 1.75, 2., 2.5, 3.];
pub(super) const KEY: &str = "native_zoom";
/// The base minimum for the main window. High zoom does not enlarge the OS minimum.
pub const FLOOR: Size<Pixels> = Size { width: px(640.), height: px(620.) };
/// The least of the window's own pixels a size leaves on the screen: 200% on a 1536 by 864 laptop
/// (1080p at 125%), 250% on a 1920 by 1080 monitor.
const ROOM: Size<Pixels> = Size { width: px(680.), height: px(400.) };
/// How long the bubble stays after the last change, while the pointer is not on it.
const HOLD: Duration = Duration::from_millis(1600);
/// GPUI reports a wheel notch as three lines; a touchpad's pixels make a step every this many.
const NOTCH_LINES: f32 = 3.;
const SWIPE_PX: f32 = 120.;
/// A pinch takes a step every time it has opened or closed by this much.
const PINCH_STEP: f32 = 0.15;

#[derive(Default)]
pub struct Zoom {
    /// The scale the listener picked; a screen too small for it draws a smaller one ([`effective`]).
    chosen: f32,
    /// When the keys, the wheel or a pinch last changed it, for the bubble.
    poked: Option<Instant>,
    /// The last step asked for more than the screen fits.
    at_limit: bool,
    /// The wheel and the pinch, adding up to a step.
    wheel: f32,
    pinch: f32,
}

impl Global for Zoom {}

pub fn init(cx: &mut App) {
    let stored = nav::state(cx).db.get_setting(KEY).and_then(|v| v.parse::<f32>().ok());
    cx.set_global(Zoom { chosen: stored.map_or(1., nearest_level), ..Default::default() });
}

/// The size the listener picked.
pub fn chosen(cx: &App) -> f32 {
    cx.try_global::<Zoom>().map_or(1., |z| z.chosen)
}

/// The level in [`LEVELS`] nearest `v`, so a stored value always lands on a step.
fn nearest_level(v: f32) -> f32 {
    LEVELS[nearest(v)]
}

fn nearest(v: f32) -> usize {
    (0..LEVELS.len())
        .min_by(|&a, &b| (LEVELS[a] - v).abs().total_cmp(&(LEVELS[b] - v).abs()))
        .unwrap_or(5)
}

/// Whether `level` leaves [`ROOM`] on `screen` (less its panels). Every size up to 100% does.
fn fits(level: f32, screen: Option<Size<Pixels>>) -> bool {
    level <= 1.
        || screen.is_none_or(|s| ROOM.width * level <= s.width && ROOM.height * level <= s.height)
}

/// Whether the size after `level` is one `screen` has no room for. Not past the last of [`LEVELS`]:
/// a bigger screen has nothing larger to give.
fn held(level: f32, screen: Option<Size<Pixels>>) -> bool {
    LEVELS.get(nearest(level) + 1).is_some_and(|&l| !fits(l, screen))
}

/// The size drawn: the one chosen, or the largest under it that fits the screen.
fn effective(chosen: f32, screen: Option<Size<Pixels>>) -> f32 {
    LEVELS.iter().rev().copied().find(|&l| l <= chosen && fits(l, screen)).unwrap_or(chosen)
}

/// The screen `window` is on, less its panels.
fn screen(window: &Window, cx: &App) -> Option<Size<Pixels>> {
    window.display(cx).map(|d| d.visible_bounds().size)
}

/// Whether the next size up fits the screen `window` is on.
pub fn can_grow(window: &Window, cx: &App) -> bool {
    let next = nearest(drawn(window, cx)) + 1;
    LEVELS.get(next).is_some_and(|&l| fits(l, screen(window, cx)))
}

/// Whether it is the screen that stops the next size up ([`held`]).
pub fn held_by_screen(window: &Window, cx: &App) -> bool {
    held(drawn(window, cx), screen(window, cx))
}

/// Whether the zoom is at its smallest.
pub fn at_smallest(window: &Window, cx: &App) -> bool {
    nearest(drawn(window, cx)) == 0
}

/// The size `window` is drawn at.
pub fn drawn(window: &Window, cx: &App) -> f32 {
    effective(chosen(cx), screen(window, cx))
}

/// The main window's first size: the web's 1200 by 800, grown by the zoom, inside the screen.
pub fn first_size(cx: &App) -> Size<Pixels> {
    let room = cx.primary_display().map(|d| d.visible_bounds().size);
    let z = effective(chosen(cx), room);
    let want = size(px(1200.) * z, px(800.) * z);
    room.map_or(want, |r| want.min(&r))
}

/// Draw `window` at the size the screen it is on allows. The mini player keeps its card's size,
/// so it grows on screen with the zoom instead of losing room inside.
pub fn apply(window: &mut Window, cx: &mut App) {
    let z = drawn(window, cx);
    if z == window.zoom() {
        return;
    }
    window.set_zoom(z, cx);
    if super::mini::is(window, cx) {
        window.resize(super::mini::card_size(cx));
    }
}

/// Pick `level` (from [`LEVELS`]), keep it, and draw every window at it. Deferred, like every
/// change here: a new zoom tells the window's views their size changed, and a view the caller is
/// inside the update of (the shell, from a key) cannot take that.
pub fn set(level: f32, window: &mut Window, cx: &mut App) {
    window.defer(cx, move |window, cx| set_now(level, window, cx));
}

/// The window moved or changed size: on another screen it draws at the largest size that one fits,
/// up to the one chosen. Deferred for the same reason as [`set`].
pub fn follow_screen(window: &mut Window, cx: &mut App) {
    window.defer(cx, apply);
}

fn set_now(level: f32, window: &mut Window, cx: &mut App) {
    let level = nearest_level(level);
    nav::state(cx).db.set_setting(KEY, &level.to_string());
    cx.global_mut::<Zoom>().chosen = level;
    apply(window, cx);
    let this = window.window_handle();
    for other in cx.windows().into_iter().filter(|w| *w != this) {
        let _ = other.update(cx, |_, window, cx| apply(window, cx));
    }
}

/// One scale step, with feedback in the zoom bubble.
pub fn step(by: i32, window: &mut Window, cx: &mut App) {
    window.defer(cx, move |window, cx| {
        let limit = change_now(by, window, cx);
        poke(limit, cx);
    });
}

/// [`step`] without the bubble (Settings shows the size itself).
pub fn change(by: i32, window: &mut Window, cx: &mut App) {
    window.defer(cx, move |window, cx| {
        change_now(by, window, cx);
    });
}

/// Whether the screen has no room for the step.
fn change_now(by: i32, window: &mut Window, cx: &mut App) -> bool {
    let now = nearest(drawn(window, cx));
    let to = (now as i32 + by).clamp(0, LEVELS.len() as i32 - 1) as usize;
    let limit = by > 0 && held_by_screen(window, cx);
    if to != now && !limit {
        set_now(LEVELS[to], window, cx);
    }
    limit
}

/// Back to 100%, and the bubble shows it.
pub fn reset(window: &mut Window, cx: &mut App) {
    window.defer(cx, |window, cx| {
        set_now(1., window, cx);
        poke(false, cx);
    });
}

fn poke(at_limit: bool, cx: &mut App) {
    let z = cx.global_mut::<Zoom>();
    z.poked = Some(Instant::now());
    z.at_limit = at_limit;
}

/// `0.67` as "67%".
pub fn percent(level: f32) -> String {
    format!("{}%", (level * 100.).round())
}

/// The wheel with Ctrl (⌘ on a Mac) and a touchpad's pinch, for the whole window: they zoom
/// instead of scrolling. Ahead of the smooth wheel (`motion::smooth_wheel`), which it keeps the
/// event from. A Windows touchpad's pinch arrives as the wheel with Ctrl, as browsers take it.
pub fn gestures() -> impl IntoElement {
    canvas(
        |_, _, _| {},
        |_, _, window, _| {
            window.on_mouse_event(|ev: &ScrollEvent, phase, window, cx| {
                let held = if cfg!(target_os = "macos") {
                    ev.modifiers.platform
                } else {
                    ev.modifiers.control
                };
                if phase != DispatchPhase::Capture || !held {
                    return;
                }
                cx.stop_propagation();
                let travel = match ev.delta {
                    ScrollDelta::Lines(l) => l.y / NOTCH_LINES,
                    ScrollDelta::Pixels(p) => f32::from(p.y) * window.zoom() / SWIPE_PX,
                };
                let z = cx.global_mut::<Zoom>();
                // A turn the other way starts over.
                if z.wheel.signum() != travel.signum() {
                    z.wheel = 0.;
                }
                z.wheel += travel;
                let steps = z.wheel.trunc();
                z.wheel -= steps;
                if steps != 0. {
                    step(steps.signum() as i32, window, cx);
                }
            });
            window.on_mouse_event(|ev: &PinchEvent, phase, window, cx| {
                if phase != DispatchPhase::Capture {
                    return;
                }
                cx.stop_propagation();
                let z = cx.global_mut::<Zoom>();
                if z.pinch.signum() != ev.delta.signum() {
                    z.pinch = 0.;
                }
                z.pinch += ev.delta;
                if z.pinch.abs() >= PINCH_STEP {
                    let by = z.pinch.signum() as i32;
                    z.pinch = 0.;
                    step(by, window, cx);
                }
            });
        },
    )
    .absolute()
    .size_0()
}

/// The bubble a change from the keys, the wheel or a pinch brings up under the titlebar: the size,
/// a step either way and the reset, as a browser's. It goes a moment after the last change, and
/// stays while the pointer is on it.
pub struct Bubble {
    hovered: bool,
    seen: Option<Instant>,
    hide: Option<Task<()>>,
}

impl Bubble {
    pub fn new(cx: &mut Context<Self>) -> Self {
        cx.observe_global::<Zoom>(|this, cx| {
            let poked = cx.global::<Zoom>().poked;
            if poked != this.seen {
                this.seen = poked;
                this.hide_later(cx);
            }
            cx.notify();
        })
        .detach();
        Self { hovered: false, seen: None, hide: None }
    }

    /// Draw again once the hold is over, so it can go.
    fn hide_later(&mut self, cx: &mut Context<Self>) {
        self.hide = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(HOLD).await;
            let _ = this.update(cx, |_, cx| cx.notify());
        }));
    }
}

/// The bubble's top: under the 36 px titlebar, with air.
const BUBBLE_TOP: f32 = 46.;

impl Render for Bubble {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let z = cx.global::<Zoom>();
        let at_limit = z.at_limit;
        let fresh = z.poked.is_some_and(|at| at.elapsed() < HOLD);
        let shown = motion::follow(
            "zoom-bubble",
            fresh || self.hovered,
            motion::fast(cx),
            motion::enter(cx),
            false,
            window,
            cx,
        );
        let row = div().absolute().top(px(BUBBLE_TOP)).left_0().right_0();
        if shown <= 0. {
            return row;
        }
        let level = drawn(window, cx);
        let (grow, shrink) = (can_grow(window, cx), !at_smallest(window, cx));
        let theme = cx.theme();
        let (fg, muted) = (theme.foreground, theme.muted_foreground);
        let rise = if motion::still(cx) { 0. } else { -8. * (1. - shown) };
        let step_button =
            |id: &'static str, icon: &'static str, label: String, by: i32, on: bool| {
                widgets::icon_button(id, icon, 14., label, fg, cx, move |_, window, cx| {
                    step(by, window, cx)
                })
                .disabled(!on)
                .when(!on, |b| b.cursor_default())
            };
        row.flex().justify_center().child(
            div()
                .id("zoom-bubble")
                .occlude()
                .relative()
                .top(px(rise))
                .opacity(shown)
                .flex()
                .flex_col()
                .items_center()
                .gap_1()
                .p_1()
                .rounded(crate::theme::radius_lg())
                .border_1()
                .border_color(theme.border)
                // Opaque: it floats over covers (D47).
                .bg(Hsla { a: 1., ..theme.popover })
                .shadow_lg()
                .on_hover(cx.listener(|this, on: &bool, _, cx| {
                    this.hovered = *on;
                    if !on {
                        // A moment more once the pointer leaves, as after a change.
                        cx.global_mut::<Zoom>().poked = Some(Instant::now());
                    }
                    cx.notify();
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(step_button(
                            "zoom-bubble-out",
                            "MinusSignIcon",
                            t("dialogs.shortcuts.zoom_out"),
                            -1,
                            shrink,
                        ))
                        .child(
                            div()
                                .w(px(52.))
                                .flex()
                                .justify_center()
                                .text_sm()
                                .font_weight(FontWeight::MEDIUM)
                                .child(percent(level)),
                        )
                        .child(step_button(
                            "zoom-bubble-in",
                            "PlusSignIcon",
                            t("dialogs.shortcuts.zoom_in"),
                            1,
                            grow,
                        ))
                        .child(div().w(px(1.)).h(px(20.)).mx_1().bg(theme.border))
                        .child(
                            widgets::button("zoom-bubble-reset")
                                .custom(widgets::ghost(fg, cx))
                                .label(t("common.reset"))
                                .h(px(32.))
                                .px_3()
                                .flex_none()
                                .disabled(chosen(cx) == 1.)
                                .when(chosen(cx) == 1., |b| b.cursor_default())
                                .on_click(|_, window, cx| reset(window, cx)),
                        ),
                )
                .when(at_limit, |d| {
                    d.child(
                        div()
                            .px_2()
                            .pb_1()
                            .text_xs()
                            .text_color(muted)
                            .child(t("settings.themes.zoom_screen_limit")),
                    )
                }),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_size_counts_only_where_the_window_stays_usable() {
        let largest = |w, h| effective(3., Some(size(px(w), px(h))));
        // 1080p at 125% with and without its taskbar, 1080p at 100%, and a small laptop.
        assert_eq!((largest(1536., 864.), largest(1536., 816.)), (2., 2.));
        assert_eq!((largest(1920., 1080.), largest(1920., 1032.)), (2.5, 2.5));
        assert_eq!(largest(1366., 728.), 1.75);
        assert_eq!(largest(3840., 2100.), 3.);
        // A size that fits is kept, one up to 100% always is, and so is any with no screen known.
        let small = Some(size(px(800.), px(600.)));
        assert_eq!((effective(1.1, small), effective(1.5, small)), (1.1, 1.1));
        assert_eq!((effective(1., small), effective(3., None)), (1., 3.));
    }

    #[test]
    fn only_a_size_the_screen_has_no_room_for_blames_the_screen() {
        let (laptop, large) = (Some(size(px(1536.), px(816.))), Some(size(px(3840.), px(2100.))));
        assert!(!held(1.75, laptop) && held(2., laptop));
        // 300% is the last there is: no bigger screen would give more.
        assert!(!held(2.5, large) && !held(3., large) && !held(3., None));
    }

    #[test]
    fn a_stored_size_lands_on_a_step() {
        assert_eq!(nearest_level(1.0), 1.);
        assert_eq!(nearest_level(1.3), 1.25);
        assert_eq!(nearest_level(9.), 3.);
        assert_eq!(percent(0.67), "67%");
    }
}
