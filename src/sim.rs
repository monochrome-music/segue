use crate::align::align;
use crate::plan::Plan;
use crate::render::*;

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub pre_roll: f64,
    pub engage_lead: f64,
    pub handover_lead: f64,
    pub start_jitter: f64,
    pub estimate_error: f64,
    pub post_roll: f64,
    pub pause_at: Option<(f64, f64)>,
    pub abort_at: Option<f64>,
    pub a_gain: f32,
    pub b_gain: f32,
}

impl Default for SimConfig {
    fn default() -> Self {
        SimConfig {
            pre_roll: 3.0,
            engage_lead: 8.0,
            handover_lead: 0.12,
            start_jitter: 0.023,
            estimate_error: 0.035,
            post_roll: 4.0,
            pause_at: None,
            abort_at: None,
            a_gain: 1.0,
            b_gain: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Live {
    Silent,
    A(i64),
    B(i64),
}

#[derive(Default, Debug)]
pub struct SimResult {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub live: Vec<(i64, Live)>,
    pub events: Vec<(i64, u32)>,
    pub engage_frame: Option<i64>,
    pub engaged_frame: Option<i64>,
    pub handover_frame: Option<i64>,
    pub handoff_frame: Option<i64>,
    pub idle_frame: Option<i64>,
    pub delay: usize,
    pub residuals: Vec<f32>,
    pub max_peak: f32,
    pub handoff_attempts: u32,
    pub b_positions: Vec<(i64, f64, f64)>,
}

impl SimResult {
    pub fn live_at(&self, frame: i64) -> Live {
        let mut cur = Live::Silent;
        for &(f, l) in &self.live {
            if f <= frame {
                cur = l;
            } else {
                break;
            }
        }
        cur
    }
}

fn track_sample(ch: &[f32], i: i64) -> f32 {
    if i < 0 || i as usize >= ch.len() {
        0.0
    } else {
        ch[i as usize]
    }
}

fn mono_slice(t: &[&[f32]; 2], start: i64, len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.5 * (track_sample(t[0], start + i as i64) + track_sample(t[1], start + i as i64))).collect()
}

fn load_deck(engine: &mut Engine, deck: usize, t: &[&[f32]; 2], need: (f64, f64), sr: f64) {
    let start = ((need.0 * sr).floor() as i64).max(0);
    let end = ((need.1 * sr).ceil() as i64).min(t[0].len() as i64).max(start);
    let frames = (end - start) as usize;
    engine.deck_reserve(deck, start, frames, 2);
    let chunk = sr as usize;
    let mut off = 0usize;
    while off < frames {
        let n = chunk.min(frames - off);
        let s = start as usize + off;
        engine.deck_write(deck, off, &[&t[0][s..s + n], &t[1][s..s + n]]);
        off += n;
    }
}

pub fn simulate(a: [&[f32]; 2], b: [&[f32]; 2], sr: f32, plan: &Plan, cfg: &SimConfig) -> SimResult {
    let srf = sr as f64;
    let mut eng = Engine::new(sr);
    let mut res = SimResult::default();
    eng.load_plan(plan.clone());
    load_deck(&mut eng, 0, &a, plan.a_need, srf);
    load_deck(&mut eng, 1, &b, plan.b_need, srf);
    eng.set_passthrough_gain(cfg.a_gain);
    eng.set_deck_gain(0, cfg.a_gain);
    eng.set_deck_gain(1, cfg.b_gain);
    let a_off = ((plan.a_start - cfg.engage_lead - cfg.pre_roll) * srf).round() as i64;
    let mut live = Live::A(a_off);
    res.live.push((0, live));
    let engage_at = (cfg.pre_roll * srf) as i64;
    let mut frame: i64 = 0;
    let mut engaged_once = false;
    let mut engage_tries = 0;
    let mut handoff_retry_at: Option<i64> = None;
    let mut done_at: Option<i64> = None;
    let mut paused_until: Option<i64> = None;
    let mut pause_done = false;
    let mut abort_done = false;
    let mut rng = 0x1234_5678u32;
    let mut rand = move || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng as f64 / u32::MAX as f64
    };
    let max_frames = ((plan.duration + cfg.engage_lead + cfg.pre_roll + cfg.post_roll + 30.0) * srf) as i64;
    let tracks = |l: Live| -> Option<(&[&[f32]; 2], i64)> {
        match l {
            Live::A(o) => Some((&a, o)),
            Live::B(o) => Some((&b, o)),
            Live::Silent => None,
        }
    };
    while frame < max_frames {
        let n = MAX_BLOCK;
        let is_paused = paused_until.is_some();
        for i in 0..n {
            let (l, r) = match (tracks(live), is_paused) {
                (Some((t, o)), false) => (track_sample(t[0], o + frame + i as i64), track_sample(t[1], o + frame + i as i64)),
                _ => (0.0, 0.0),
            };
            eng.io[0][i] = l;
            eng.io[1][i] = r;
        }
        eng.process(n, frame);
        for i in 0..n {
            let (l, r) = (eng.io[2][i], eng.io[3][i]);
            res.max_peak = res.max_peak.max(l.abs()).max(r.abs());
            res.left.push(l);
            res.right.push(r);
        }
        frame += n as i64;
        if is_paused {
            if let Some(o) = match live {
                Live::A(o) => Some(o),
                Live::B(o) => Some(o),
                Live::Silent => None,
            } {
                let no = o - n as i64;
                live = match live {
                    Live::A(_) => Live::A(no),
                    Live::B(_) => Live::B(no),
                    Live::Silent => Live::Silent,
                };
                res.live.push((frame, live));
            }
        }
        if eng.mode() != MODE_IDLE && eng.mode() != MODE_ENGAGING {
            if let Some(p) = eng.plan() {
                let t = eng.clock() as f64 / srf;
                if res.b_positions.len() < 100_000 && (frame / n as i64) % 16 == 0 {
                    res.b_positions.push((frame, t, p.b_position(t)));
                }
            }
        }
        let ev = eng.take_events();
        if ev != 0 {
            res.events.push((frame, ev));
        }
        if ev & EV_ENGAGED != 0 {
            res.engaged_frame = Some(frame);
            res.residuals.push(eng.status[4] as f32);
        }
        if ev & EV_ENGAGE_FAILED != 0 {
            res.residuals.push(eng.status[4] as f32);
        }
        if ev & EV_HANDOVER_DUE != 0 {
            let t = eng.clock() as f64 / srf;
            let jitter = ((rand() * 2.0 - 1.0) * cfg.start_jitter * srf) as i64;
            let start = (plan.live_b_position(t) * srf).round() as i64 + (cfg.handover_lead * srf) as i64 + jitter;
            live = Live::B(start - frame);
            res.live.push((frame, live));
            res.handover_frame = Some(frame);
            eng.set_passthrough_gain(cfg.b_gain);
        }
        if ev & EV_HANDOFF_READY != 0 || handoff_retry_at.is_some_and(|f| frame >= f) {
            handoff_retry_at = None;
            if let Live::B(o) = live {
                res.handoff_attempts += 1;
                let len = (0.5 * srf) as usize;
                let from = eng.capture_end() - len as i64;
                let mut cap = vec![0f32; len];
                let got = eng.capture(from, &mut cap);
                let truth = o + from;
                let est = truth as f64 + (rand() * 2.0 - 1.0) * cfg.estimate_error * srf;
                let radius = (0.12 * srf) as usize;
                let ref_start = (est as i64 - radius as i64).max(0);
                let reference = mono_slice(&b, ref_start, len + 2 * radius + 1);
                let found = if got == len { align(&cap, &reference, est - ref_start as f64, radius) } else { None };
                match found {
                    Some(al) if al.correlation > 0.9 => {
                        let m_l = ref_start + al.offset.round() as i64;
                        let k = eng.clock() - eng.capture_end();
                        let d = m_l - from - k - eng.b_offset();
                        let max = (0.25 * srf) as i64;
                        if (0..=max).contains(&d) && eng.handoff(d as usize) {
                            res.handoff_frame = Some(frame);
                        } else {
                            let target = (cfg.handover_lead * srf) as i64;
                            live = Live::B(o + target - d);
                            res.live.push((frame, live));
                            handoff_retry_at = Some(frame + (0.6 * srf) as i64);
                        }
                    }
                    _ => {
                        handoff_retry_at = Some(frame + (0.4 * srf) as i64);
                    }
                }
            }
        }
        if ev & EV_HANDOFF_FAILED != 0 {
            res.residuals.push(eng.status[4] as f32);
            handoff_retry_at = Some(frame + (0.3 * srf) as i64);
        }
        if ev & EV_HANDOFF_DONE != 0 {
            res.residuals.push(eng.status[4] as f32);
            res.delay = eng.delay();
        }
        if ev & EV_IDLE != 0 && engaged_once {
            res.idle_frame = Some(frame);
            done_at = Some(frame + (cfg.post_roll * srf) as i64);
        }
        if !engaged_once && eng.mode() == MODE_IDLE && frame >= engage_at && engage_tries < 3 {
            if let Live::A(o) = live {
                let len = (0.75 * srf) as usize;
                let from = eng.capture_end() - len as i64;
                let mut cap = vec![0f32; len];
                if eng.capture(from, &mut cap) == len {
                    let truth = o + from;
                    let est = truth as f64 + (rand() * 2.0 - 1.0) * cfg.estimate_error * srf;
                    let radius = (0.15 * srf) as usize;
                    let ref_start = (est as i64 - radius as i64).max(0);
                    let reference = mono_slice(&a, ref_start, len + 2 * radius + 1);
                    if let Some(al) = align(&cap, &reference, est - ref_start as f64, radius) {
                        engage_tries += 1;
                        if al.correlation > 0.9 && eng.engage(from, ref_start as f64 + al.offset) {
                            engaged_once = true;
                            res.engage_frame = Some(frame);
                        }
                    }
                }
            }
        }
        if let Some((at, dur)) = cfg.pause_at {
            if !pause_done && engaged_once && eng.clock() as f64 / srf >= at && paused_until.is_none() {
                eng.set_paused(true);
                paused_until = Some(frame + (dur * srf) as i64);
                pause_done = true;
            }
        }
        if let Some(until) = paused_until {
            if frame >= until {
                paused_until = None;
                eng.set_paused(false);
                let resume_jitter = ((rand() * 2.0 - 1.0) * cfg.start_jitter * srf) as i64;
                live = match live {
                    Live::A(o) => Live::A(o + resume_jitter),
                    Live::B(o) => Live::B(o + resume_jitter),
                    Live::Silent => Live::Silent,
                };
                res.live.push((frame, live));
            }
        }
        if let Some(at) = cfg.abort_at {
            if !abort_done && engaged_once && eng.clock() as f64 / srf >= at {
                abort_done = true;
                eng.abort();
            }
        }
        if done_at.is_some_and(|d| frame >= d) {
            break;
        }
        if !engaged_once && engage_tries >= 3 && frame > engage_at + (2.0 * srf) as i64 {
            break;
        }
    }
    res
}
