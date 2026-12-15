use crate::dsp::{Echo, Eq, Limiter};
use crate::plan::{map_eval, Plan, LANE_ECHO, LANE_GAIN, LANE_HIGH, LANE_HP, LANE_LOW, LANE_LP, LANE_MID};
use crate::stretch::{DeckControl, Pcm, SpectralDeck};

pub const MAX_BLOCK: usize = 128;
pub const STATUS_LEN: usize = 16;

pub const MODE_IDLE: u32 = 0;
pub const MODE_ENGAGING: u32 = 1;
pub const MODE_ACTIVE: u32 = 2;
pub const MODE_HANDOFF: u32 = 3;
pub const MODE_RELEASING: u32 = 4;

pub const EV_ENGAGED: u32 = 1;
pub const EV_ENGAGE_FAILED: u32 = 1 << 1;
pub const EV_HANDOVER_DUE: u32 = 1 << 2;
pub const EV_HANDOFF_READY: u32 = 1 << 3;
pub const EV_HANDOFF_DONE: u32 = 1 << 4;
pub const EV_HANDOFF_FAILED: u32 = 1 << 5;
pub const EV_ABORTED: u32 = 1 << 6;
pub const EV_STARVED: u32 = 1 << 7;
pub const EV_FORCED_SPLICE: u32 = 1 << 8;
pub const EV_IDLE: u32 = 1 << 9;

const ENGAGE_VERIFY_SECONDS: f32 = 0.25;
const HANDOFF_VERIFY_SECONDS: f32 = 0.15;
const ENGAGE_MAX_RESIDUAL_DB: f32 = -15.0;
const HANDOFF_MAX_RESIDUAL_DB: f32 = -15.0;
const ENGAGE_FADE: f32 = 0.025;
const HANDOFF_FADE: f32 = 0.04;
const ABORT_FADE: f32 = 0.015;
const PAUSE_FADE: f32 = 0.012;
const GAIN_SMOOTH: f32 = 0.02;
const MAX_DELAY_SECONDS: f32 = 0.6;
const CAPTURE_SECONDS: f32 = 8.0;
const RAW_RING: usize = 2048;
pub const LIMIT_CEILING: f32 = 0.995;

struct DeckCtl<'a> {
    plan: &'a Plan,
    deck: usize,
    sr: f64,
    a0: i64,
}

impl DeckControl for DeckCtl<'_> {
    fn position(&self, out_sample: f64) -> f64 {
        if self.deck == 0 {
            self.a0 as f64 + out_sample
        } else {
            map_eval(&self.plan.mapping, out_sample / self.sr) * self.sr
        }
    }

    fn eq(&self, out_sample: f64) -> Eq {
        let t = (out_sample / self.sr) as f32;
        let l = &self.plan.decks[self.deck];
        Eq {
            low: l.value(LANE_LOW, t),
            mid: l.value(LANE_MID, t),
            high: l.value(LANE_HIGH, t),
            hp: l.value(LANE_HP, t),
            lp: l.value(LANE_LP, t),
        }
    }
}

struct Deck {
    pcm: Pcm,
    spectral: SpectralDeck,
    echo: Echo,
    gain: f32,
    gain_target: f32,
    raw: Vec<f32>,
    active: bool,
}

impl Deck {
    fn new(sr: f32) -> Self {
        Deck {
            pcm: Pcm::new(),
            spectral: SpectralDeck::new(sr),
            echo: Echo::new(sr, 2.0),
            gain: 1.0,
            gain_target: 1.0,
            raw: vec![0.0; RAW_RING],
            active: false,
        }
    }
}

pub struct Engine {
    pub sr: f32,
    pub io: [Vec<f32>; 4],
    pub status: [f64; STATUS_LEN],
    decks: [Deck; 2],
    plan: Option<Plan>,
    limiter: Limiter,
    lat: i64,
    scratch: [Vec<f32>; 6],
    delay: [Vec<f32>; 2],
    delay_mask: usize,
    delay_w: usize,
    delay_d: usize,
    capture: Vec<f32>,
    capture_mask: usize,
    capture_end: i64,
    pass_gain: f32,
    pass_target: f32,
    gain_coef: f32,
    mode: u32,
    mix: f32,
    mix_target: f32,
    mix_step: f32,
    pause_gain: f32,
    paused: bool,
    frozen: bool,
    t: i64,
    a0: i64,
    events: u32,
    verify_left: i64,
    verify_e: f64,
    verify_r: f64,
    last_residual: f32,
    handover_sent: bool,
    handoff_sent: bool,
    identity_from: i64,
    handover_at: i64,
    a_end: i64,
    pending_delay: usize,
    frame: i64,
}

impl Engine {
    pub fn new(sr: f32) -> Self {
        let delay_len = ((sr * MAX_DELAY_SECONDS) as usize + MAX_BLOCK * 2).next_power_of_two();
        let cap_len = ((sr * CAPTURE_SECONDS) as usize).next_power_of_two();
        let limiter = Limiter::new(sr, LIMIT_CEILING);
        let lat = limiter.latency() as i64;
        Engine {
            sr,
            io: std::array::from_fn(|_| vec![0.0; MAX_BLOCK]),
            status: [0.0; STATUS_LEN],
            decks: [Deck::new(sr), Deck::new(sr)],
            plan: None,
            limiter,
            lat,
            scratch: std::array::from_fn(|_| vec![0.0; MAX_BLOCK * 2]),
            delay: [vec![0.0; delay_len], vec![0.0; delay_len]],
            delay_mask: delay_len - 1,
            delay_w: 0,
            delay_d: 0,
            capture: vec![0.0; cap_len],
            capture_mask: cap_len - 1,
            capture_end: 0,
            pass_gain: 1.0,
            pass_target: 1.0,
            gain_coef: 1.0 - (-1.0 / (sr * GAIN_SMOOTH)).exp(),
            mode: MODE_IDLE,
            mix: 0.0,
            mix_target: 0.0,
            mix_step: 0.0,
            pause_gain: 1.0,
            paused: false,
            frozen: false,
            t: 0,
            a0: 0,
            events: 0,
            verify_left: 0,
            verify_e: 0.0,
            verify_r: 0.0,
            last_residual: 0.0,
            handover_sent: false,
            handoff_sent: false,
            identity_from: i64::MAX,
            handover_at: i64::MAX,
            a_end: i64::MAX,
            pending_delay: 0,
            frame: 0,
        }
    }

    pub fn mode(&self) -> u32 {
        self.mode
    }

    pub fn clock(&self) -> i64 {
        self.t
    }

    pub fn plan(&self) -> Option<&Plan> {
        self.plan.as_ref()
    }

    pub fn delay(&self) -> usize {
        self.delay_d
    }

    pub fn take_events(&mut self) -> u32 {
        std::mem::take(&mut self.events)
    }

    pub fn set_passthrough_gain(&mut self, g: f32) {
        self.pass_target = g.clamp(0.0, 8.0);
    }

    pub fn set_deck_gain(&mut self, deck: usize, g: f32) {
        if let Some(d) = self.decks.get_mut(deck) {
            d.gain_target = g.clamp(0.0, 8.0);
            if self.mode == MODE_IDLE {
                d.gain = d.gain_target;
            }
        }
    }

    pub fn load_plan(&mut self, plan: Plan) -> bool {
        if self.mode != MODE_IDLE {
            return false;
        }
        let sr = self.sr as f64;
        self.a0 = (plan.a_start * sr).round() as i64;
        self.identity_from = (plan.identity_time() * sr).ceil() as i64;
        self.handover_at = (plan.handover * sr).round() as i64;
        self.a_end = ((plan.a_end - plan.a_start) * sr).ceil() as i64;
        let ed = (plan.echo_delay * sr) as f32;
        for d in self.decks.iter_mut() {
            d.echo.configure(ed.max(1.0), plan.echo_feedback);
            d.echo.reset();
        }
        self.plan = Some(plan);
        true
    }

    pub fn clear_plan(&mut self) {
        if self.mode == MODE_IDLE {
            self.plan = None;
            for d in self.decks.iter_mut() {
                d.pcm.release();
                d.spectral.reset();
            }
        }
    }

    pub fn deck_reserve(&mut self, deck: usize, start: i64, frames: usize, channels: usize) -> bool {
        if self.mode != MODE_IDLE || deck > 1 {
            return false;
        }
        self.decks[deck].pcm.reserve(start, frames, channels);
        true
    }

    pub fn deck_write(&mut self, deck: usize, offset: usize, chans: &[&[f32]]) {
        if let Some(d) = self.decks.get_mut(deck) {
            d.pcm.write(offset, chans);
        }
    }

    pub fn deck_pcm(&self, deck: usize) -> &Pcm {
        &self.decks[deck].pcm
    }

    pub fn ready(&self) -> bool {
        self.plan.is_some() && self.decks[0].pcm.ready() && self.decks[1].pcm.ready()
    }

    pub fn capture(&self, from_frame: i64, out: &mut [f32]) -> usize {
        let cap = self.capture.len() as i64;
        let oldest = self.capture_end - cap + MAX_BLOCK as i64;
        if from_frame < oldest || from_frame >= self.capture_end {
            return 0;
        }
        let n = (out.len() as i64).min(self.capture_end - from_frame) as usize;
        for (i, o) in out.iter_mut().take(n).enumerate() {
            *o = self.capture[((from_frame + i as i64) as usize) & self.capture_mask];
        }
        n
    }

    pub fn capture_end(&self) -> i64 {
        self.capture_end
    }

    pub fn engage(&mut self, live_frame: i64, a_sample: f64) -> bool {
        if self.mode != MODE_IDLE || !self.ready() || self.paused {
            return false;
        }
        let a_sample = a_sample.round() as i64;
        self.t = self.capture_end - self.delay_d as i64 - live_frame + a_sample - self.a0;
        let a = &self.decks[0].pcm;
        let lead = self.t + self.a0;
        if lead < a.start || lead + (self.sr as i64) > a.end() {
            return false;
        }
        for d in self.decks.iter_mut() {
            d.spectral.reset();
            d.echo.reset();
            d.active = false;
            d.gain = d.gain_target;
            d.raw.iter_mut().for_each(|v| *v = 0.0);
        }
        self.limiter.reset();
        self.prime_decks();
        self.mode = MODE_ENGAGING;
        self.mix = 0.0;
        self.mix_target = 0.0;
        self.verify_left = (ENGAGE_VERIFY_SECONDS * self.sr) as i64;
        self.verify_e = 0.0;
        self.verify_r = 0.0;
        self.handover_sent = false;
        self.handoff_sent = false;
        self.frozen = false;
        self.pause_gain = 1.0;
        true
    }

    pub fn handoff(&mut self, delay: usize) -> bool {
        if self.mode != MODE_ACTIVE || !self.decks[1].spectral.settled() {
            return false;
        }
        let max = (self.sr * MAX_DELAY_SECONDS) as usize;
        if delay > max {
            return false;
        }
        self.pending_delay = self.delay_d;
        self.delay_d = delay;
        self.mode = MODE_HANDOFF;
        self.verify_left = (HANDOFF_VERIFY_SECONDS * self.sr) as i64;
        self.verify_e = 0.0;
        self.verify_r = 0.0;
        true
    }

    pub fn abort(&mut self) {
        if self.frozen && self.mode != MODE_IDLE {
            self.finish_idle(EV_ABORTED);
            return;
        }
        match self.mode {
            MODE_IDLE => {}
            MODE_ENGAGING => {
                self.finish_idle(EV_ABORTED);
            }
            _ => {
                if self.mode == MODE_HANDOFF {
                    self.delay_d = self.pending_delay;
                }
                self.release(ABORT_FADE, EV_ABORTED);
            }
        }
    }

    pub fn force_splice(&mut self, delay: usize) {
        if self.mode == MODE_ACTIVE || self.mode == MODE_HANDOFF {
            self.delay_d = delay.min((self.sr * MAX_DELAY_SECONDS) as usize);
            self.release(HANDOFF_FADE, EV_FORCED_SPLICE);
        }
    }

    pub fn flush_delay(&mut self) {
        if self.mode == MODE_IDLE {
            self.delay_d = 0;
        }
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        if !paused {
            self.frozen = false;
        }
    }

    fn release(&mut self, fade: f32, ev: u32) {
        self.mode = MODE_RELEASING;
        self.mix_target = 0.0;
        self.mix_step = 1.0 / (fade * self.sr);
        self.events |= ev;
    }

    fn finish_idle(&mut self, ev: u32) {
        self.mode = MODE_IDLE;
        self.mix = 0.0;
        self.mix_target = 0.0;
        self.frozen = false;
        self.pause_gain = 1.0;
        for d in self.decks.iter_mut() {
            d.spectral.reset();
            d.echo.reset();
            d.active = false;
        }
        self.events |= ev | EV_IDLE;
    }

    fn prime_decks(&mut self) {
        let lat = self.lat as usize;
        let start = self.t;
        let mut done = 0usize;
        while done < lat {
            let n = (lat - done).min(MAX_BLOCK);
            self.render_decks(start + done as i64, n);
            for i in 0..n {
                let _ = self.limiter.process(self.scratch[4][i], self.scratch[5][i]);
            }
            done += n;
        }
    }

    fn render_decks(&mut self, start: i64, n: usize) {
        let sr = self.sr as f64;
        let Some(plan) = self.plan.as_ref() else {
            return;
        };
        let [s0, s1, s2, s3, mix_l, mix_r] = &mut self.scratch;
        mix_l[..n].iter_mut().for_each(|v| *v = 0.0);
        mix_r[..n].iter_mut().for_each(|v| *v = 0.0);
        let t_b = ((plan.t_b * sr).floor() as i64) - (self.decks[1].spectral.n as i64);
        for di in 0..2 {
            let deck = &mut self.decks[di];
            let lanes = &plan.decks[di];
            let wanted = if di == 0 { start < self.a_end + (sr * 0.05) as i64 } else { start + n as i64 >= t_b };
            if !wanted {
                if deck.active {
                    deck.active = false;
                    deck.spectral.reset();
                }
                if deck.echo.is_silent() {
                    continue;
                }
                for i in 0..n {
                    let (el, er) = deck.echo.process(0.0, 0.0);
                    mix_l[i] += el;
                    mix_r[i] += er;
                }
                continue;
            }
            deck.active = true;
            if di == 1 && start >= self.identity_from && !deck.spectral.identity {
                deck.spectral.want_identity = true;
            }
            let ctl = DeckCtl { plan, deck: di, sr, a0: self.a0 };
            let (dl, dr) = if di == 0 { (&mut *s0, &mut *s1) } else { (&mut *s2, &mut *s3) };
            deck.spectral.render(&deck.pcm, &ctl, [&mut dl[..n], &mut dr[..n]], start);
            let coef = self.gain_coef;
            for i in 0..n {
                let ts = start + i as i64;
                deck.raw[(ts as usize) & (RAW_RING - 1)] = 0.5 * (dl[i] + dr[i]);
                let tt = (ts as f64 / sr) as f32;
                deck.gain += (deck.gain_target - deck.gain) * coef;
                let g = lanes.value(LANE_GAIN, tt) * deck.gain;
                let send = lanes.value(LANE_ECHO, tt);
                let (l, r) = (dl[i] * g, dr[i] * g);
                let (el, er) = deck.echo.process(l * send, r * send);
                mix_l[i] += l + el;
                mix_r[i] += r + er;
            }
        }
    }

    fn starved(&self) -> bool {
        let Some(plan) = self.plan.as_ref() else {
            return true;
        };
        let sr = self.sr as f64;
        let ahead = self.t + self.lat + MAX_BLOCK as i64 + self.decks[1].spectral.n as i64;
        if self.decks[0].active {
            let pa = self.a0 + ahead;
            if pa >= self.decks[0].pcm.end() && ahead < self.a_end {
                return true;
            }
        }
        let pb = (map_eval(&plan.mapping, ahead as f64 / sr) * sr) as i64;
        self.decks[1].active && pb >= self.decks[1].pcm.end()
    }

    pub fn process(&mut self, frames: usize, frame_index: i64) {
        let n = frames.min(MAX_BLOCK);
        self.frame = frame_index;
        let [in_l, in_r, out_l, out_r] = &mut self.io;
        for i in 0..n {
            let w = (self.delay_w + i) & self.delay_mask;
            self.delay[0][w] = in_l[i];
            self.delay[1][w] = in_r[i];
            self.capture[((frame_index + i as i64) as usize) & self.capture_mask] = 0.5 * (in_l[i] + in_r[i]);
        }
        self.capture_end = frame_index + n as i64;
        let coef = self.gain_coef;
        for i in 0..n {
            let r = (self.delay_w + i + self.delay_mask + 1 - self.delay_d) & self.delay_mask;
            self.pass_gain += (self.pass_target - self.pass_gain) * coef;
            out_l[i] = self.delay[0][r] * self.pass_gain;
            out_r[i] = self.delay[1][r] * self.pass_gain;
        }
        self.delay_w = (self.delay_w + n) & self.delay_mask;
        if self.mode == MODE_IDLE {
            self.write_status();
            return;
        }
        if self.frozen {
            for i in 0..n {
                let m = self.mix;
                out_l[i] *= 1.0 - m;
                out_r[i] *= 1.0 - m;
            }
            self.write_status();
            return;
        }
        if self.starved() {
            if self.mode == MODE_ENGAGING {
                self.finish_idle(EV_STARVED);
                self.write_status();
                return;
            }
            if self.mode != MODE_RELEASING {
                self.release(ABORT_FADE, EV_STARVED);
            }
        }
        let t0 = self.t;
        self.render_decks(t0 + self.lat, n);
        let [_, _, out_l, out_r] = &mut self.io;
        let pause_step = 1.0 / (PAUSE_FADE * self.sr);
        let mut verify_live = 0.0f64;
        let mut verify_res = 0.0f64;
        for i in 0..n {
            let (yl, yr) = self.limiter.process(self.scratch[4][i], self.scratch[5][i]);
            if self.paused {
                self.pause_gain = (self.pause_gain - pause_step).max(0.0);
            } else {
                self.pause_gain = (self.pause_gain + pause_step).min(1.0);
            }
            if self.mix != self.mix_target {
                if self.mix < self.mix_target {
                    self.mix = (self.mix + self.mix_step).min(self.mix_target);
                } else {
                    self.mix = (self.mix - self.mix_step).max(self.mix_target);
                }
            }
            let m = self.mix;
            let ts = t0 + i as i64;
            if self.mode == MODE_ENGAGING || self.mode == MODE_HANDOFF {
                let r = (self.delay_w + self.delay_mask + 1 + i - n - self.delay_d) & self.delay_mask;
                let live = 0.5 * (self.delay[0][r] + self.delay[1][r]);
                let di = if self.mode == MODE_ENGAGING { 0 } else { 1 };
                let deck = self.decks[di].raw[(ts as usize) & (RAW_RING - 1)];
                verify_live += (live * live) as f64;
                verify_res += ((live - deck) * (live - deck)) as f64;
            }
            let pg = self.pause_gain;
            out_l[i] = out_l[i] * (1.0 - m) + yl * m * pg;
            out_r[i] = out_r[i] * (1.0 - m) + yr * m * pg;
        }
        self.t += n as i64;
        if self.paused && self.pause_gain <= 0.0 {
            self.frozen = true;
        }
        self.after_block(n, verify_live, verify_res);
        self.write_status();
    }

    fn after_block(&mut self, n: usize, live_e: f64, res_e: f64) {
        match self.mode {
            MODE_ENGAGING => {
                self.verify_e += live_e;
                self.verify_r += res_e;
                self.verify_left -= n as i64;
                if self.verify_left <= 0 {
                    let db = residual(self.verify_e, self.verify_r);
                    self.last_residual = db;
                    if db <= ENGAGE_MAX_RESIDUAL_DB {
                        self.mode = MODE_ACTIVE;
                        self.mix_target = 1.0;
                        self.mix_step = 1.0 / (ENGAGE_FADE * self.sr);
                        self.events |= EV_ENGAGED;
                    } else {
                        self.finish_idle(EV_ENGAGE_FAILED);
                    }
                }
            }
            MODE_HANDOFF => {
                self.verify_e += live_e;
                self.verify_r += res_e;
                self.verify_left -= n as i64;
                if self.verify_left <= 0 {
                    let db = residual(self.verify_e, self.verify_r);
                    self.last_residual = db;
                    if db <= HANDOFF_MAX_RESIDUAL_DB {
                        self.release(HANDOFF_FADE, EV_HANDOFF_DONE);
                    } else {
                        self.delay_d = self.pending_delay;
                        self.mode = MODE_ACTIVE;
                        self.events |= EV_HANDOFF_FAILED;
                    }
                }
            }
            MODE_ACTIVE => {
                if !self.handover_sent && self.t >= self.handover_at {
                    self.handover_sent = true;
                    self.events |= EV_HANDOVER_DUE;
                }
                if !self.handoff_sent && self.handover_sent && self.decks[1].spectral.settled() && self.t >= self.identity_from {
                    let lanes_flat = self.plan.as_ref().map(|p| {
                        let tt = (self.t as f64 / self.sr as f64) as f32;
                        let d = &p.decks[1];
                        (d.value(LANE_GAIN, tt) - 1.0).abs() < 1e-4
                            && Eq {
                                low: d.value(LANE_LOW, tt),
                                mid: d.value(LANE_MID, tt),
                                high: d.value(LANE_HIGH, tt),
                                hp: d.value(LANE_HP, tt),
                                lp: d.value(LANE_LP, tt),
                            }
                            .is_flat()
                    });
                    if lanes_flat == Some(true) && !self.decks[0].active && self.decks[0].echo.is_silent() {
                        self.handoff_sent = true;
                        self.events |= EV_HANDOFF_READY;
                    }
                }
            }
            MODE_RELEASING => {
                if self.mix <= 0.0 {
                    self.finish_idle(0);
                }
            }
            _ => {}
        }
    }

    pub fn b_offset(&self) -> i64 {
        self.decks[1].spectral.offset
    }

    pub fn b_identity(&self) -> bool {
        self.decks[1].spectral.identity
    }

    fn write_status(&mut self) {
        let s = &mut self.status;
        s[0] = self.mode as f64;
        s[1] = self.mix as f64;
        s[2] = self.t as f64;
        s[3] = self.frame as f64;
        s[4] = self.last_residual as f64;
        s[5] = self.decks[1].spectral.offset as f64;
        s[6] = self.decks[1].spectral.identity as u8 as f64;
        s[7] = self.delay_d as f64;
        s[8] = self.limiter.reduction as f64;
        s[9] = self.paused as u8 as f64;
        s[10] = self.frozen as u8 as f64;
        s[11] = self.decks[1].spectral.last_rate;
        s[12] = self.decks[0].active as u8 as f64;
        s[13] = self.decks[1].active as u8 as f64;
        s[14] = self.capture_end as f64;
        s[15] = self.decks[1].spectral.transients as f64;
    }
}

fn residual(e: f64, r: f64) -> f32 {
    if e < 1e-9 {
        if r < 1e-9 {
            return -120.0;
        }
        return 0.0;
    }
    (10.0 * (r / e).max(1e-12).log10()) as f32
}
