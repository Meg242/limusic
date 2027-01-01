//! How a word moves as it is sung (the display panel's Word animation, D151), and when a run of
//! words has to be drawn again. All of it is a function of the song's clock, so a seek or a pause
//! finds every word where it should be.

use std::cell::Cell;
use std::f32::consts::PI;
use std::rc::Rc;
use std::time::{Duration, Instant};

use gpui::{Context, EntityId, Task, Window};
use limusic_core::lyrics::LyricWord;

/// Minimum target rate for paced lyric redraws (~60 fps). We pick the largest integer vsync
/// divisor that keeps the cadence at or above this floor: 60 Hz -> 60 fps (/1), 120 Hz -> 60 fps
/// (/2), 144 Hz -> 72 fps (/2), 180 Hz -> 60 fps (/3), 240 Hz -> 60 fps (/4).
const SWEEP_TARGET_HZ: f64 = 60.0;
/// Fallback gap when the platform does not report a display refresh interval.
const FALLBACK_SWEEP_GAP: Duration = Duration::from_millis(15);

/// Minimum elapsed time before the next paced lyric redraw for a display with `refresh` interval.
fn sweep_gap(refresh: Option<Duration>) -> Duration {
    let Some(dt) = refresh.filter(|d| *d >= Duration::from_micros(500)) else {
        return FALLBACK_SWEEP_GAP;
    };
    let hz = 1.0 / dt.as_secs_f64();
    // 0.5 Hz tolerance handles fractional modes such as 59.94, 119.88, 143.98, and 239.76 Hz.
    let steps = ((hz + 0.5) / SWEEP_TARGET_HZ).floor().max(1.0) as u32;
    if steps <= 1 {
        return Duration::ZERO;
    }
    // Aim 0.6 vsyncs before the target vsync so normal render time (~1-2 ms) and minor jitter
    // stay on `steps` without firing early on `steps - 1`.
    Duration::from_secs_f64(dt.as_secs_f64() * (f64::from(steps) - 0.6))
}

/// Float's way up and back down.
const RISE_MS: f64 = 180.;
const SETTLE_MS: f64 = 320.;
/// One letter's part in the Wave.
const RIPPLE_MS: f64 = 300.;

/// The Tauri app's word animations (`LYRICS_ANIMS`), told apart by more than a few pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Anim {
    #[default]
    None,
    /// A hop with two smaller ones after it.
    Bounce,
    /// Up as it is reached, there while it is sung, and back down.
    Float,
    /// The letters lift one after another, a wave running through the word.
    Wave,
    /// The word swells for a moment.
    Pop,
    /// The word leans forward, the way it reads, and settles back.
    Slide,
}

/// How far a letter is from its place: along the way it reads and up, in em, and how much larger.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Place {
    pub along: f32,
    pub up: f32,
    pub grow: f32,
}

impl Anim {
    pub const ALL: [Anim; 6] =
        [Anim::None, Anim::Bounce, Anim::Float, Anim::Wave, Anim::Pop, Anim::Slide];

    /// Its name in the settings, the Tauri app's own.
    pub fn key(self) -> &'static str {
        match self {
            Anim::None => "none",
            Anim::Bounce => "bounce",
            Anim::Float => "float",
            Anim::Wave => "wave",
            Anim::Pop => "pop",
            Anim::Slide => "slide",
        }
    }

    pub fn of(key: &str) -> Option<Self> {
        Anim::ALL.into_iter().find(|a| a.key() == key)
    }

    pub fn label(self) -> &'static str {
        match self {
            Anim::None => "settings.themes.lyrics_anim_none",
            Anim::Bounce => "settings.themes.lyrics_anim_bounce",
            Anim::Float => "settings.themes.lyrics_anim_float",
            Anim::Wave => "settings.themes.lyrics_anim_wave",
            Anim::Pop => "settings.themes.lyrics_anim_pop",
            Anim::Slide => "settings.themes.lyrics_anim_slide",
        }
    }

    /// How long a word sung for `sung` ms moves, from when it is reached.
    pub fn lasts(self, sung: f64) -> f64 {
        match self {
            Anim::None => 0.,
            Anim::Bounce => 560.,
            Anim::Float => sung.max(RISE_MS) + SETTLE_MS,
            Anim::Wave => run_through(sung) + RIPPLE_MS,
            Anim::Pop => 340.,
            Anim::Slide => 380.,
        }
    }

    /// Where a letter is `e` ms after its word was reached. `at`: how far into the word it reads,
    /// 0 to 1, which only the wave asks.
    pub fn place(self, e: f64, sung: f64, at: f32) -> Place {
        if !(0. ..self.lasts(sung)).contains(&e) {
            return Place::default();
        }
        // How far through a stretch of the move.
        let t = |from: f64, to: f64| ((e - from) / (to - from)) as f32;
        // Out quickly, back slowly: 0 at both ends, 1 at `peak`.
        let swell = |peak: f64, end: f64| match e < peak {
            true => (t(0., peak) * PI / 2.).sin(),
            false => 0.5 + 0.5 * (t(peak, end) * PI).cos(),
        };
        let up = |up: f32| Place { up, ..Default::default() };
        match self {
            Anim::None => Place::default(),
            Anim::Bounce => up(match e {
                e if e < 140. => 0.24 * (t(0., 140.) * PI / 2.).sin(),
                e if e < 280. => 0.24 * (1. - t(140., 280.).powi(2)),
                e if e < 430. => 0.10 * (t(280., 430.) * PI).sin(),
                _ => 0.035 * (t(430., 560.) * PI).sin(),
            }),
            Anim::Float => {
                let down = sung.max(RISE_MS);
                up(0.15
                    * match e {
                        e if e < RISE_MS => (t(0., RISE_MS) * PI / 2.).sin(),
                        e if e < down => 1.,
                        _ => 0.5 + 0.5 * (t(down, down + SETTLE_MS) * PI).cos(),
                    })
            }
            Anim::Wave => {
                let from = at as f64 * run_through(sung);
                let k = (t(from, from + RIPPLE_MS).clamp(0., 1.) * PI).sin();
                up(0.2 * k * k)
            }
            Anim::Pop => {
                let k = swell(120., 340.);
                Place { grow: 0.14 * k, up: 0.03 * k, along: 0. }
            }
            Anim::Slide => {
                let k = swell(110., 380.);
                Place { along: 0.13 * k, up: 0.05 * k, grow: 0. }
            }
        }
    }
}

/// How long the wave takes from a word's first letter to its last.
fn run_through(sung: f64) -> f64 {
    (sung * 0.7).clamp(140., 600.)
}

/// Paces continuous lyric redraws (60 fps on 60/120/240 Hz, 72 fps on 144 Hz) by riding GPUI's
/// `on_next_frame` callbacks without dirtying the view until [`sweep_gap`] has elapsed. Skipped
/// vsyncs leave `should_draw` false, so no GPU draw/present work runs on them.
#[derive(Default)]
pub(super) struct Pace {
    gen: Rc<Cell<u64>>,
}

impl Pace {
    /// Cancels any pending `on_next_frame` chain so paused, sleeping, or re-rendered views never
    /// stack duplicate callbacks.
    pub(super) fn cancel(&mut self) {
        self.gen.set(self.gen.get().wrapping_add(1));
    }

    /// Schedules a redraw of the owning view on the first vsync at or after [`sweep_gap`].
    pub(super) fn request<V: 'static>(&mut self, window: &mut Window, cx: &mut Context<V>) {
        self.cancel();
        let expected = self.gen.get();
        let deadline = Instant::now() + sweep_gap(window.refresh_interval(cx));
        wait_frame(window, cx.entity_id(), self.gen.clone(), expected, deadline);
    }
}

impl Drop for Pace {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Notifies `view` by its id, as `request_animation_frame` does, and never through `update`: an
/// updated entity counts as changed for every view that read it, so each frame of a [`super::Run`]
/// built the whole lyric again.
fn wait_frame(
    window: &mut Window,
    view: EntityId,
    gen: Rc<Cell<u64>>,
    expected: u64,
    deadline: Instant,
) {
    window.on_next_frame(move |window, cx| {
        if gen.get() != expected {
            return;
        }
        if Instant::now() >= deadline {
            cx.notify(view);
        } else {
            wait_frame(window, view, gen, expected, deadline);
        }
    });
}

/// When a run of words has to be drawn: at a paced cadence while one of them changes, and nothing
/// between two of them or once the last has settled. The position ticks draw nothing by themselves
/// (D95), so it wakes its view itself.
#[derive(Default)]
pub struct Clock {
    /// When each word starts to change and when it stands still again, in song ms.
    spans: Vec<(f64, f64)>,
    /// The song ms last drawn, and what was next from there.
    drawn: f64,
    next: Option<f64>,
    wake: Option<Task<()>>,
    pace: Pace,
}

impl Clock {
    /// `words` were drawn at `ms`: ask for the next paced frame, or sleep until there is something
    /// new to draw. `speed` is None while the song is paused. `lasts`: how long a word changes for.
    pub fn follow<'a, V: 'static>(
        &mut self,
        words: impl IntoIterator<Item = &'a LyricWord>,
        lasts: impl Fn(&LyricWord) -> f64,
        ms: f64,
        speed: Option<f64>,
        window: &mut Window,
        cx: &mut Context<V>,
    ) {
        self.pace.cancel();
        self.spans.clear();
        self.spans.extend(words.into_iter().map(|w| {
            let from = w.start_ms as f64;
            (from - 50., from + lasts(w))
        }));
        self.drawn = ms;
        self.next = next_in(&self.spans, ms);
        self.wake = None;
        let (Some(next), Some(speed)) = (self.next, speed) else { return };
        if next <= ms {
            self.pace.request(window, cx);
            return;
        }
        let wait = Duration::from_secs_f64(((next - ms) / speed.max(0.01) + 1.) / 1000.);
        self.wake = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(wait).await;
            let _ = this.update(cx, |_, cx| cx.notify());
        }));
    }

    /// Ask for a paced frame (~60 fps) when no words are sweeping (e.g. a pulsing break note).
    pub(super) fn pace<V: 'static>(&mut self, window: &mut Window, cx: &mut Context<V>) {
        self.pace.request(window, cx);
    }

    /// The words drawn are not what they are at `ms`: a seek past a word or back before one, or,
    /// while paused, to another place in it or out of it.
    pub fn stale(&self, ms: f64) -> bool {
        let last = ms.max(self.drawn);
        next_in(&self.spans, ms) != self.next || self.next.is_some_and(|next| next <= last)
    }
}

/// When the first word not done by `ms` starts to change: now, if that is past.
fn next_in(spans: &[(f64, f64)], ms: f64) -> Option<f64> {
    spans.iter().filter(|(_, to)| ms <= *to).map(|(from, _)| *from).reduce(f64::min)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every animation starts and ends at rest and never jumps: a word is part of the text before
    /// and after, so a step there would show.
    #[test]
    fn a_word_leaves_its_place_and_comes_back_to_it() {
        for anim in Anim::ALL {
            for sung in [60., 400., 2500.] {
                for at in [0., 0.5, 1.] {
                    let end = anim.lasts(sung);
                    assert_eq!(anim.place(-1., sung, at), Place::default());
                    assert_eq!(anim.place(end + 1., sung, at), Place::default());
                    let mut was = Place::default();
                    for e in 0..=(end as usize + 1) {
                        let p = anim.place(e as f64, sung, at);
                        let step = (p.up - was.up).abs().max((p.along - was.along).abs());
                        assert!(step.max((p.grow - was.grow).abs()) < 0.02, "{anim:?} {sung} {e}");
                        was = p;
                    }
                }
            }
            assert_eq!(Anim::of(anim.key()), Some(anim));
        }
        let wave = |at| Anim::Wave.place(150., 500., at).up;
        assert!(wave(0.) > 0.19 && wave(1.) == 0., "the last letter waits for the wave");
    }

    #[test]
    fn a_run_sleeps_between_its_words() {
        let spans = [(950., 1450.), (1950., 2450.)];
        assert_eq!(next_in(&spans, 0.), Some(950.), "wakes for the first word");
        assert_eq!(next_in(&spans, 1200.), Some(950.), "due already: draw every frame");
        assert_eq!(next_in(&spans, 1500.), Some(1950.), "nothing to draw until the second");
        assert_eq!(next_in(&spans, 2500.), None, "all done");
        let at = |drawn, next| Clock {
            spans: spans.to_vec(),
            drawn,
            next: Some(next),
            wake: None,
            pace: Pace::default(),
        };
        let clock = at(1500., 1950.);
        assert!(!clock.stale(1700.) && clock.stale(1200.) && clock.stale(2500.));
        assert!(clock.stale(2000.), "inside a word, where a paused seek still moves the sweep");
        assert!(at(1200., 950.).stale(900.), "a paused seek back out of the word drawn half sung");
        assert!(!at(900., 950.).stale(920.), "at rest before it");
    }

    #[test]
    fn pace_cancel_and_drop_advance_generation() {
        let mut pace = Pace::default();
        let gen = pace.gen.clone();
        assert_eq!(gen.get(), 0);
        pace.cancel();
        assert_eq!(gen.get(), 1);
        gen.set(u64::MAX);
        pace.cancel();
        assert_eq!(gen.get(), 0, "generation wraps cleanly on overflow");
        let before_drop = gen.get();
        drop(pace);
        assert_eq!(
            gen.get(),
            before_drop.wrapping_add(1),
            "dropping Pace cancels any pending frame chain"
        );
    }

    #[test]
    fn sweep_gap_cadence_across_refresh_rates() {
        assert_eq!(sweep_gap(None), FALLBACK_SWEEP_GAP);
        assert_eq!(sweep_gap(Some(Duration::ZERO)), FALLBACK_SWEEP_GAP);

        let vsyncs_for = |hz: f64| {
            let dt = Duration::from_secs_f64(1.0 / hz);
            let gap_ms = sweep_gap(Some(dt)).as_secs_f64() * 1000.;
            if gap_ms == 0. {
                1
            } else {
                (gap_ms / (1000. / hz)).ceil() as u32
            }
        };
        assert_eq!(vsyncs_for(59.94), 1, "59.94 Hz: 1 vsync = ~60 fps");
        assert_eq!(vsyncs_for(60.), 1, "60 Hz: 1 vsync = 60 fps");
        assert_eq!(vsyncs_for(75.), 1, "75 Hz: 1 vsync = 75 fps");
        assert_eq!(vsyncs_for(119.88), 2, "119.88 Hz: 2 vsyncs = ~60 fps");
        assert_eq!(vsyncs_for(120.), 2, "120 Hz: 2 vsyncs = 60 fps");
        assert_eq!(vsyncs_for(143.98), 2, "143.98 Hz: 2 vsyncs = ~72 fps");
        assert_eq!(vsyncs_for(144.), 2, "144 Hz: 2 vsyncs = 72 fps");
        assert_eq!(vsyncs_for(165.), 2, "165 Hz: 2 vsyncs = 82.5 fps");
        assert_eq!(vsyncs_for(180.), 3, "180 Hz: 3 vsyncs = 60 fps");
        assert_eq!(vsyncs_for(239.76), 4, "239.76 Hz: 4 vsyncs = ~60 fps");
        assert_eq!(vsyncs_for(240.), 4, "240 Hz: 4 vsyncs = 60 fps");
        assert_eq!(vsyncs_for(360.), 6, "360 Hz: 6 vsyncs = 60 fps");

        // Verify both pre-target (no early wake) and post-target (render/jitter) margins.
        for (hz, expected_steps) in [(120., 2u32), (144., 2), (240., 4)] {
            let dt_ms = 1000. / hz;
            let gap_ms = sweep_gap(Some(Duration::from_secs_f64(1.0 / hz))).as_secs_f64() * 1000.;
            let early_margin = gap_ms - f64::from(expected_steps - 1) * dt_ms;
            let late_margin = f64::from(expected_steps) * dt_ms - gap_ms;
            assert!(early_margin > 1.5, "{hz} Hz early margin too tight: {early_margin:.2} ms");
            assert!(late_margin > 2.0, "{hz} Hz late margin too tight: {late_margin:.2} ms");
        }
    }
}
