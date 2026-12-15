use crate::analysis::Analysis;
use crate::key;
use crate::serial::{Reader, Writer};

pub const PLAN_VERSION: u16 = 1;
const MAGIC: &[u8; 4] = b"SGUP";
pub const MAX_STRETCH: f64 = 0.08;
const STRETCH_GUARD: f64 = 0.004;

pub const LANE_GAIN: usize = 0;
pub const LANE_LOW: usize = 1;
pub const LANE_MID: usize = 2;
pub const LANE_HIGH: usize = 3;
pub const LANE_HP: usize = 4;
pub const LANE_LP: usize = 5;
pub const LANE_ECHO: usize = 6;
pub const LANES: usize = 7;
pub const LANE_DEFAULTS: [f32; LANES] = [1.0, 1.0, 1.0, 1.0, 20.0, 20000.0, 0.0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Technique {
    BassSwapBlend = 0,
    FilterSweep = 1,
    EchoOut = 2,
    DownbeatCut = 3,
    ShortBlend = 4,
    Crossfade = 5,
}

impl Technique {
    pub const ALL: [Technique; 6] = [
        Technique::BassSwapBlend,
        Technique::FilterSweep,
        Technique::EchoOut,
        Technique::DownbeatCut,
        Technique::ShortBlend,
        Technique::Crossfade,
    ];

    pub fn name(&self) -> &'static str {
        match self {
            Technique::BassSwapBlend => "bass-swap-blend",
            Technique::FilterSweep => "filter-sweep",
            Technique::EchoOut => "echo-out",
            Technique::DownbeatCut => "downbeat-cut",
            Technique::ShortBlend => "short-blend",
            Technique::Crossfade => "crossfade",
        }
    }

    pub fn from_u8(v: u8) -> Option<Technique> {
        Technique::ALL.get(v as usize).copied()
    }

    pub fn from_name(s: &str) -> Option<Technique> {
        match s {
            "bass-swap" => Some(Technique::BassSwapBlend),
            _ => Technique::ALL.iter().copied().find(|t| t.name() == s),
        }
    }

    pub fn bit(&self) -> u8 {
        1 << (*self as u8)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Lane {
    pub points: Vec<(f32, f32)>,
}

impl Lane {
    pub fn constant(v: f32) -> Lane {
        Lane { points: vec![(0.0, v)] }
    }

    pub fn push(&mut self, t: f64, v: f32) {
        let t = t.max(0.0) as f32;
        if let Some(last) = self.points.last_mut() {
            if t < last.0 {
                return;
            }
            if (t - last.0).abs() < 1e-6 {
                last.1 = v;
                return;
            }
        }
        self.points.push((t, v));
    }

    pub fn curve(&mut self, t0: f64, t1: f64, v0: f32, v1: f32, shape: Shape) {
        let steps = match shape {
            Shape::Linear => 1,
            _ => 12,
        };
        for i in 0..=steps {
            let x = i as f64 / steps as f64;
            let y = shape.eval(x) as f32;
            self.push(t0 + (t1 - t0) * x, v0 + (v1 - v0) * y);
        }
    }

    pub fn exp_curve(&mut self, t0: f64, t1: f64, f0: f32, f1: f32) {
        let steps = 16;
        let l0 = f0.max(1.0).ln();
        let l1 = f1.max(1.0).ln();
        for i in 0..=steps {
            let x = i as f32 / steps as f32;
            self.push(t0 + (t1 - t0) * x as f64, (l0 + (l1 - l0) * x).exp());
        }
    }

    pub fn value_at(&self, t: f32, default: f32) -> f32 {
        let p = &self.points;
        if p.is_empty() {
            return default;
        }
        if t <= p[0].0 {
            return p[0].1;
        }
        let last = p[p.len() - 1];
        if t >= last.0 {
            return last.1;
        }
        let i = p.partition_point(|q| q.0 <= t);
        let (t0, v0) = p[i - 1];
        let (t1, v1) = p[i];
        if t1 <= t0 {
            return v1;
        }
        v0 + (v1 - v0) * (t - t0) / (t1 - t0)
    }

    pub fn scale_by(&mut self, f: impl Fn(f32) -> f32, extra_times: &[f32]) {
        let mut ts: Vec<f32> = self.points.iter().map(|p| p.0).collect();
        ts.extend_from_slice(extra_times);
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
        let pts: Vec<(f32, f32)> = ts.iter().map(|&t| (t, self.value_at(t, 1.0) * f(t))).collect();
        self.points = pts;
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Linear,
    EqualPowerIn,
    EqualPowerOut,
    Smooth,
}

impl Shape {
    fn eval(&self, x: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Shape::Linear => x,
            Shape::EqualPowerIn => (x * std::f64::consts::FRAC_PI_2).sin(),
            Shape::EqualPowerOut => 1.0 - (x * std::f64::consts::FRAC_PI_2).cos(),
            Shape::Smooth => x * x * (3.0 - 2.0 * x),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeckLanes {
    pub lanes: [Lane; LANES],
}

impl Default for DeckLanes {
    fn default() -> Self {
        DeckLanes { lanes: std::array::from_fn(|i| Lane::constant(LANE_DEFAULTS[i])) }
    }
}

impl DeckLanes {
    fn empty() -> Self {
        DeckLanes { lanes: std::array::from_fn(|_| Lane::default()) }
    }

    fn finalize(&mut self) {
        for (i, l) in self.lanes.iter_mut().enumerate() {
            if l.points.is_empty() {
                l.points.push((0.0, LANE_DEFAULTS[i]));
            }
        }
    }

    pub fn value(&self, lane: usize, t: f32) -> f32 {
        self.lanes[lane].value_at(t, LANE_DEFAULTS[lane])
    }
}

#[derive(Clone, Debug)]
pub struct PlanOptions {
    pub a_earliest: f64,
    pub max_stretch: f64,
    pub crossfade_seconds: f64,
    pub a_gain_db: f32,
    pub b_gain_db: f32,
    pub max_b_skip: f64,
    pub max_blend_seconds: f64,
    pub allow: u8,
}

impl Default for PlanOptions {
    fn default() -> Self {
        PlanOptions {
            a_earliest: 0.0,
            max_stretch: MAX_STRETCH,
            crossfade_seconds: 6.0,
            a_gain_db: 0.0,
            b_gain_db: 0.0,
            max_b_skip: 45.0,
            max_blend_seconds: 72.0,
            allow: 0x3f,
        }
    }
}

impl PlanOptions {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.f64(self.a_earliest);
        w.f64(self.max_stretch);
        w.f64(self.crossfade_seconds);
        w.f32(self.a_gain_db);
        w.f32(self.b_gain_db);
        w.f64(self.max_b_skip);
        w.f64(self.max_blend_seconds);
        w.u8(self.allow);
        w.finish()
    }

    pub fn from_bytes(data: &[u8]) -> Option<PlanOptions> {
        let mut r = Reader::new(data);
        Some(PlanOptions {
            a_earliest: r.f64()?,
            max_stretch: r.f64()?.clamp(0.0, MAX_STRETCH),
            crossfade_seconds: r.f64()?.clamp(0.5, 30.0),
            a_gain_db: r.f32()?,
            b_gain_db: r.f32()?,
            max_b_skip: r.f64()?.max(0.0),
            max_blend_seconds: r.f64()?.max(2.0),
            allow: r.u8()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScoreParts {
    pub phrase: f32,
    pub energy: f32,
    pub vocal_clash: f32,
    pub key: f32,
    pub tempo: f32,
    pub grid: f32,
    pub a_skip: f32,
    pub b_skip: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub version: u16,
    pub technique: Technique,
    pub score: f32,
    pub parts: ScoreParts,
    pub beatmatched: bool,
    pub bars: u16,
    pub a_start: f64,
    pub a_end: f64,
    pub b_start: f64,
    pub t_b: f64,
    pub tempo_ratio: f64,
    pub beat_multiplier: f32,
    pub ramp_start: f64,
    pub ramp_end: f64,
    pub handover: f64,
    pub duration: f64,
    pub echo_delay: f64,
    pub echo_feedback: f32,
    pub b_match_db: f32,
    pub key_compat: f32,
    pub mapping: Vec<(f64, f64)>,
    pub decks: [DeckLanes; 2],
    pub a_need: (f64, f64),
    pub b_need: (f64, f64),
}

impl Plan {
    pub fn b_position(&self, t: f64) -> f64 {
        map_eval(&self.mapping, t)
    }

    pub fn b_rate(&self, t: f64) -> f64 {
        map_rate(&self.mapping, t)
    }

    pub fn a_position(&self, t: f64) -> f64 {
        self.a_start + t
    }

    pub fn identity_time(&self) -> f64 {
        self.mapping.last().map(|m| m.0).unwrap_or(0.0).max(self.ramp_end)
    }

    pub fn live_b_position(&self, t: f64) -> f64 {
        let ti = self.identity_time().max(t);
        self.b_position(ti) - (ti - t)
    }

    pub fn handover_b_position(&self) -> f64 {
        self.b_position(self.handover)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(MAGIC);
        w.u16(PLAN_VERSION);
        w.u8(self.technique as u8);
        w.f32(self.score);
        for v in [
            self.parts.phrase,
            self.parts.energy,
            self.parts.vocal_clash,
            self.parts.key,
            self.parts.tempo,
            self.parts.grid,
            self.parts.a_skip,
            self.parts.b_skip,
        ] {
            w.f32(v);
        }
        w.u8(self.beatmatched as u8);
        w.u16(self.bars);
        for v in [
            self.a_start,
            self.a_end,
            self.b_start,
            self.t_b,
            self.tempo_ratio,
            self.ramp_start,
            self.ramp_end,
            self.handover,
            self.duration,
            self.echo_delay,
            self.a_need.0,
            self.a_need.1,
            self.b_need.0,
            self.b_need.1,
        ] {
            w.f64(v);
        }
        w.f32(self.beat_multiplier);
        w.f32(self.echo_feedback);
        w.f32(self.b_match_db);
        w.f32(self.key_compat);
        w.u32(self.mapping.len() as u32);
        for &(t, p) in &self.mapping {
            w.f64(t);
            w.f64(p);
        }
        for d in &self.decks {
            for l in &d.lanes {
                w.u32(l.points.len() as u32);
                for &(t, v) in &l.points {
                    w.f32(t);
                    w.f32(v);
                }
            }
        }
        w.finish()
    }

    pub fn from_bytes(data: &[u8]) -> Option<Plan> {
        let mut r = Reader::new(data);
        if r.bytes(4)? != MAGIC {
            return None;
        }
        let version = r.u16()?;
        if version != PLAN_VERSION {
            return None;
        }
        let technique = Technique::from_u8(r.u8()?)?;
        let score = r.f32()?;
        let parts = ScoreParts {
            phrase: r.f32()?,
            energy: r.f32()?,
            vocal_clash: r.f32()?,
            key: r.f32()?,
            tempo: r.f32()?,
            grid: r.f32()?,
            a_skip: r.f32()?,
            b_skip: r.f32()?,
        };
        let beatmatched = r.u8()? != 0;
        let bars = r.u16()?;
        let mut f = [0f64; 14];
        for v in f.iter_mut() {
            *v = r.f64()?;
        }
        let beat_multiplier = r.f32()?;
        let echo_feedback = r.f32()?;
        let b_match_db = r.f32()?;
        let key_compat = r.f32()?;
        let n = r.u32()? as usize;
        if n > r.remaining() / 16 {
            return None;
        }
        let mut mapping = Vec::with_capacity(n);
        for _ in 0..n {
            mapping.push((r.f64()?, r.f64()?));
        }
        let mut decks = [DeckLanes::empty(), DeckLanes::empty()];
        for d in decks.iter_mut() {
            for l in d.lanes.iter_mut() {
                let n = r.u32()? as usize;
                if n > r.remaining() / 8 {
                    return None;
                }
                for _ in 0..n {
                    l.points.push((r.f32()?, r.f32()?));
                }
            }
            d.finalize();
        }
        Some(Plan {
            version,
            technique,
            score,
            parts,
            beatmatched,
            bars,
            a_start: f[0],
            a_end: f[1],
            b_start: f[2],
            t_b: f[3],
            tempo_ratio: f[4],
            ramp_start: f[5],
            ramp_end: f[6],
            handover: f[7],
            duration: f[8],
            echo_delay: f[9],
            a_need: (f[10], f[11]),
            b_need: (f[12], f[13]),
            beat_multiplier,
            echo_feedback,
            b_match_db,
            key_compat,
            mapping,
            decks,
        })
    }

    pub fn to_json(&self) -> String {
        let mut s = String::with_capacity(1024);
        s.push('{');
        s.push_str(&format!("\"version\":{},", self.version));
        s.push_str(&format!("\"technique\":\"{}\",", self.technique.name()));
        s.push_str(&format!("\"score\":{:.4},", self.score));
        s.push_str(&format!(
            "\"parts\":{{\"phrase\":{:.3},\"energy\":{:.3},\"vocalClash\":{:.3},\"key\":{:.3},\"tempo\":{:.3},\"grid\":{:.3},\"aSkip\":{:.3},\"bSkip\":{:.3}}},",
            self.parts.phrase,
            self.parts.energy,
            self.parts.vocal_clash,
            self.parts.key,
            self.parts.tempo,
            self.parts.grid,
            self.parts.a_skip,
            self.parts.b_skip
        ));
        s.push_str(&format!("\"beatmatched\":{},", self.beatmatched));
        s.push_str(&format!("\"bars\":{},", self.bars));
        s.push_str(&format!("\"aStart\":{:.4},", self.a_start));
        s.push_str(&format!("\"aEnd\":{:.4},", self.a_end));
        s.push_str(&format!("\"bStart\":{:.4},", self.b_start));
        s.push_str(&format!("\"tB\":{:.4},", self.t_b));
        s.push_str(&format!("\"tempoRatio\":{:.6},", self.tempo_ratio));
        s.push_str(&format!("\"beatMultiplier\":{},", self.beat_multiplier));
        s.push_str(&format!("\"rampStart\":{:.4},", self.ramp_start));
        s.push_str(&format!("\"rampEnd\":{:.4},", self.ramp_end));
        s.push_str(&format!("\"handover\":{:.4},", self.handover));
        s.push_str(&format!("\"handoverB\":{:.4},", self.handover_b_position()));
        s.push_str(&format!("\"duration\":{:.4},", self.duration));
        s.push_str(&format!("\"endB\":{:.4},", self.b_position(self.duration)));
        s.push_str(&format!("\"echoDelay\":{:.4},", self.echo_delay));
        s.push_str(&format!("\"echoFeedback\":{:.3},", self.echo_feedback));
        s.push_str(&format!("\"bMatchDb\":{:.2},", self.b_match_db));
        s.push_str(&format!("\"keyCompat\":{:.3},", self.key_compat));
        s.push_str(&format!("\"aNeed\":[{:.3},{:.3}],", self.a_need.0, self.a_need.1));
        s.push_str(&format!("\"bNeed\":[{:.3},{:.3}],", self.b_need.0, self.b_need.1));
        let h: Vec<String> = self.handover_rates().iter().map(|r| format!("{:.5}", r)).collect();
        s.push_str(&format!("\"rateProfile\":[{}]", h.join(",")));
        s.push('}');
        s
    }

    pub fn handover_rates(&self) -> Vec<f64> {
        let n = 16;
        (0..=n).map(|i| self.b_rate(self.duration * i as f64 / n as f64)).collect()
    }
}

pub fn map_eval(m: &[(f64, f64)], t: f64) -> f64 {
    match m.len() {
        0 => t,
        1 => m[0].1 + (t - m[0].0),
        n => {
            if t <= m[0].0 {
                let r = (m[1].1 - m[0].1) / (m[1].0 - m[0].0).max(1e-9);
                return m[0].1 + (t - m[0].0) * r;
            }
            if t >= m[n - 1].0 {
                return m[n - 1].1 + (t - m[n - 1].0);
            }
            let i = m.partition_point(|p| p.0 <= t);
            let (t0, p0) = m[i - 1];
            let (t1, p1) = m[i];
            p0 + (p1 - p0) * (t - t0) / (t1 - t0).max(1e-12)
        }
    }
}

pub fn map_rate(m: &[(f64, f64)], t: f64) -> f64 {
    let n = m.len();
    if n < 2 {
        return 1.0;
    }
    if t >= m[n - 1].0 {
        return 1.0;
    }
    let i = m.partition_point(|p| p.0 <= t).clamp(1, n - 1);
    (m[i].1 - m[i - 1].1) / (m[i].0 - m[i - 1].0).max(1e-12)
}

struct Track<'a> {
    an: &'a Analysis,
    body: f32,
    usable: bool,
}

impl<'a> Track<'a> {
    fn new(an: &'a Analysis) -> Self {
        let mut l: Vec<f32> = an.bar_loudness.iter().copied().filter(|v| *v > -60.0).collect();
        l.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let body = if l.is_empty() { an.lufs } else { l[(l.len() * 3) / 4] };
        let usable = an.beats.len() >= 16 && an.downbeats.len() >= 4 && an.beat_confidence >= 0.3;
        Track { an, body, usable }
    }

    fn bar_beat(&self, bar: i64) -> f64 {
        let d = &self.an.downbeats;
        if d.is_empty() {
            return bar as f64 * 4.0;
        }
        if bar < 0 {
            return d[0] as f64 + bar as f64 * 4.0;
        }
        let b = bar as usize;
        if b < d.len() {
            return d[b] as f64;
        }
        d[d.len() - 1] as f64 + (b - d.len() + 1) as f64 * 4.0
    }

    fn bar_time(&self, bar: i64) -> f64 {
        self.an.beat_time(self.bar_beat(bar))
    }

    fn beat_time(&self, idx: f64) -> f64 {
        self.an.beat_time(idx)
    }

    fn last_beat(&self) -> f64 {
        self.an.beats.last().copied().unwrap_or(0.0)
    }

    fn first_beat(&self) -> f64 {
        self.an.beats.first().copied().unwrap_or(0.0)
    }

    fn bar_value(arr: &[f32], bar: i64, default: f32) -> f32 {
        if bar < 0 {
            return default;
        }
        arr.get(bar as usize).copied().unwrap_or(default)
    }

    fn loud(&self, bar: i64) -> f32 {
        Self::bar_value(&self.an.bar_loudness, bar, -70.0).max(-70.0)
    }

    fn vocal(&self, bar: i64) -> f32 {
        Self::bar_value(&self.an.bar_vocal, bar, 0.0)
    }

    fn mean_loud(&self, from: i64, to: i64) -> f32 {
        if to <= from {
            return -70.0;
        }
        let mut p = 0.0f64;
        for b in from..to {
            p += 10f64.powf(self.loud(b) as f64 / 10.0);
        }
        (10.0 * (p / (to - from) as f64).max(1e-12).log10()) as f32
    }

    fn phrase(&self, bar: i64) -> f32 {
        if bar <= 0 {
            return 1.0;
        }
        let s = self.an.phrase_strength(bar as usize);
        if s > 0.0 {
            return (0.45 + 0.55 * s).min(1.0);
        }
        if bar % 16 == 0 {
            0.3
        } else if bar % 8 == 0 {
            0.22
        } else if bar % 4 == 0 {
            0.08
        } else {
            0.0
        }
    }

    fn importance(&self, bar: i64) -> f32 {
        let l = self.loud(bar);
        let base = ((l - (self.body - 9.0)) / 7.0).clamp(0.0, 1.0);
        base * (0.65 + 0.35 * self.vocal(bar).clamp(0.0, 1.0))
    }

    fn bars_total(&self) -> i64 {
        let n = self.an.downbeats.len() as i64;
        let mut b = n;
        while self.bar_time(b) < self.an.duration - 0.01 && b < n + 64 {
            b += 1;
        }
        b
    }
}

#[derive(Clone, Debug)]
struct Candidate {
    technique: Technique,
    score: f32,
    parts: ScoreParts,
    a0: i64,
    bars: i64,
    b0: i64,
    k: f64,
    ratio: f64,
    beatmatched: bool,
}

fn octave_choice(a: &Analysis, b: &Analysis, max_stretch: f64) -> Option<(f64, f64)> {
    if a.bpm <= 0.0 || b.bpm <= 0.0 {
        return None;
    }
    let mut best: Option<(f64, f64)> = None;
    for k in [1.0f64, 2.0, 0.5] {
        let r = a.bpm as f64 * k / b.bpm as f64;
        if (r - 1.0).abs() <= max_stretch - STRETCH_GUARD {
            match best {
                Some((_, br)) if (br - 1.0).abs() <= (r - 1.0).abs() => {}
                _ => best = Some((k, r)),
            }
        }
    }
    best
}

fn tempo_score(r: f64, max_stretch: f64) -> f32 {
    let x = ((r - 1.0).abs() / max_stretch.max(1e-3)) as f32;
    (1.0 - x * x).clamp(0.0, 1.0)
}

struct Ctx<'a> {
    a: Track<'a>,
    b: Track<'a>,
    opts: &'a PlanOptions,
    keyc: f32,
    grid: f32,
    match_db: f32,
    a_skips: Vec<f32>,
    b_skips: Vec<f32>,
}

impl<'a> Ctx<'a> {
    fn region_ratio(&self, a0: i64, bars: i64, b0: i64, k: f64) -> f64 {
        let ja0 = self.a.bar_beat(a0);
        let kb0 = self.b.bar_beat(b0);
        let n = (bars.max(1) * 4) as f64;
        let ta = self.a.beat_time(ja0 + n) - self.a.beat_time(ja0);
        let tb = self.b.beat_time(kb0 + n * k) - self.b.beat_time(kb0);
        if ta <= 0.0 {
            return 1.0;
        }
        tb / ta
    }

    fn b_skip(&self, b0: i64) -> f32 {
        if let Some(&v) = self.b_skips.get(b0.max(0) as usize) {
            return v;
        }
        self.b_skip_raw(b0)
    }

    fn b_skip_raw(&self, b0: i64) -> f32 {
        let mut c = 0.0;
        let start = self.b.an.audible_start;
        for bar in 0..b0 {
            if self.b.bar_time(bar + 1) <= start + 0.05 {
                continue;
            }
            c += self.b.importance(bar);
        }
        (c / 8.0).min(1.5)
    }

    fn a_skip(&self, a1: i64) -> f32 {
        if let Some(&v) = self.a_skips.get(a1.max(0) as usize) {
            return v;
        }
        self.a_skip_raw(a1)
    }

    fn a_skip_raw(&self, a1: i64) -> f32 {
        let mut c = 0.0;
        let end = self.a.an.audible_end;
        let mut bar = a1;
        while self.a.bar_time(bar) < end - 0.05 && bar < a1 + 400 {
            c += self.a.importance(bar);
            bar += 1;
        }
        (c / 16.0).min(1.5)
    }

    fn vocal_clash(&self, a0: i64, bars: i64, b0: i64, k: f64) -> f32 {
        if bars <= 0 {
            return 0.0;
        }
        let mut s = 0.0;
        let mut w = 0.0;
        for i in 0..bars {
            let x = (i as f32 + 0.5) / bars as f32;
            let weight = (x * std::f32::consts::PI).sin().max(0.3);
            let va = self.a.vocal(a0 + i);
            let vb = self.b.vocal(b0 + (i as f64 * k).floor() as i64);
            s += weight * va.min(vb) * (0.5 + 0.5 * va.max(vb));
            w += weight;
        }
        s / w
    }

    fn energy(&self, a0: i64, bars: i64, b0: i64, k: f64) -> f32 {
        let a_pre = self.a.mean_loud(a0 - 4, a0);
        let a_ov = self.a.mean_loud(a0, a0 + bars.max(1));
        let b_span = ((bars.max(1) as f64) * k).round() as i64;
        let b_ov = self.b.mean_loud(b0, b0 + b_span.max(1));
        let b1 = b0 + b_span;
        let b_post = self.b.mean_loud(b1, b1 + 4);
        let ea = (0.5 + (a_pre - a_ov) / 8.0).clamp(0.0, 1.0);
        let eb = (0.5 + (b_post - b_ov) / 8.0).clamp(0.0, 1.0);
        let flow = 1.0 - ((a_pre - (b_post + self.match_db)).abs() / 12.0).clamp(0.0, 1.0);
        0.4 * ea + 0.4 * eb + 0.2 * flow
    }

    fn evaluate(&self, t: Technique, a0: i64, bars: i64, b0: i64, k: f64, beatmatched: bool) -> Option<Candidate> {
        let a = &self.a;
        let b = &self.b;
        let a1 = a0 + bars;
        let a_start = a.bar_time(a0);
        let a_end = a.bar_time(a1);
        if a_start < self.opts.a_earliest || a_end > a.an.duration + 0.01 {
            return None;
        }
        if a_end - a_start > self.opts.max_blend_seconds {
            return None;
        }
        let b_start_t = b.bar_time(b0);
        if b_start_t < -0.5 || b_start_t - b.an.audible_start > self.opts.max_b_skip {
            return None;
        }
        let b_span = ((bars as f64) * k).round() as i64;
        if beatmatched && (bars as f64 * k - b_span as f64).abs() > 1e-6 {
            return None;
        }
        let ratio = if beatmatched { self.region_ratio(a0, bars.max(1), b0, k) } else { 1.0 };
        if beatmatched && (ratio - 1.0).abs() > self.opts.max_stretch - STRETCH_GUARD {
            return None;
        }
        if beatmatched {
            if a.last_beat() < a_end - a.an.beat_period_at(a_end) * 4.5 || a.first_beat() > a_start {
                return None;
            }
            if b.first_beat() > b_start_t + 0.05 || b.last_beat() < b.bar_time(b0 + b_span) {
                return None;
            }
        }
        let phrase = match t {
            Technique::EchoOut | Technique::DownbeatCut => 0.6 * a.phrase(a1) + 0.4 * b.phrase(b0),
            Technique::ShortBlend => 0.5 * a.phrase(a1) + 0.5 * b.phrase(b0),
            _ => 0.3 * a.phrase(a0) + 0.2 * a.phrase(a1) + 0.25 * b.phrase(b0) + 0.25 * b.phrase(b0 + b_span),
        };
        let energy = self.energy(a0, bars, b0, k);
        let vclash = self.vocal_clash(a0, bars, b0, k);
        let tempo = if beatmatched { tempo_score(ratio, self.opts.max_stretch) } else { 1.0 };
        let a_skip = self.a_skip(a1);
        let b_skip = self.b_skip(b0);
        let key_miss = 1.0 - self.keyc;
        let (base, wk, wv, len_bonus) = match t {
            Technique::BassSwapBlend => {
                let lb = match bars {
                    32 => 0.07,
                    16 => 0.09,
                    8 => 0.04,
                    _ => 0.0,
                };
                (0.12, 0.55 * (bars.min(16) as f32 / 16.0).max(0.5), 0.9, lb)
            }
            Technique::FilterSweep => (0.03, 0.36, 0.45, if bars >= 8 { 0.03 } else { 0.0 }),
            Technique::ShortBlend => (0.0, 0.12, 0.25, if bars >= 4 { 0.01 } else { -0.02 }),
            Technique::EchoOut => {
                let tail_quiet = (a.body - a.mean_loud(a1, a1 + 4)) / 10.0;
                (if beatmatched { -0.1 } else { -0.04 } + 0.04 * tail_quiet.clamp(0.0, 1.0), 0.05, 0.0, 0.0)
            }
            Technique::DownbeatCut => {
                let b_strong = ((b.mean_loud(b0, b0 + 2) - (b.body - 3.0)) / 3.0).clamp(0.0, 1.0);
                let a_strong = ((a.mean_loud(a1 - 2, a1) - (a.body - 3.0)) / 3.0).clamp(0.0, 1.0);
                (-0.1 + 0.12 * b_strong * a_strong, 0.1, 0.0, 0.0)
            }
            Technique::Crossfade => (0.0, 0.0, 0.0, 0.0),
        };
        let score = base + 0.22 * phrase + 0.12 * energy - wv * vclash - wk * key_miss - 0.14 * (1.0 - tempo) + 0.12 * self.grid
            - 0.22 * a_skip
            - 0.3 * b_skip
            + len_bonus;
        Some(Candidate {
            technique: t,
            score,
            parts: ScoreParts {
                phrase,
                energy,
                vocal_clash: vclash,
                key: self.keyc,
                tempo,
                grid: self.grid,
                a_skip,
                b_skip,
            },
            a0,
            bars,
            b0,
            k,
            ratio,
            beatmatched,
        })
    }
}

const CROSSFADE_FLOOR: f32 = 0.12;

pub fn plan(a: &Analysis, b: &Analysis, opts: &PlanOptions) -> Plan {
    let ta = Track::new(a);
    let tb = Track::new(b);
    let keyc = 0.65 * key::compatibility(&a.key_end, &b.key_start) + 0.35 * key::compatibility(&a.key, &b.key);
    let grid = (a.beat_confidence.min(b.beat_confidence) * a.downbeat_confidence.min(b.downbeat_confidence).sqrt()).clamp(0.0, 1.0);
    let a_eff = a.lufs + opts.a_gain_db;
    let b_eff = b.lufs + opts.b_gain_db;
    let match_db = if a.lufs > -60.0 && b.lufs > -60.0 { (a_eff - b_eff).clamp(-9.0, 6.0) } else { 0.0 };
    let mut ctx = Ctx { a: ta, b: tb, opts, keyc, grid, match_db, a_skips: Vec::new(), b_skips: Vec::new() };
    let a_total = ctx.a.bars_total();
    let b_total = ctx.b.bars_total().min(128);
    ctx.a_skips = (0..=a_total + 1).map(|x| ctx.a_skip_raw(x)).collect();
    ctx.b_skips = (0..=b_total + 1).map(|x| ctx.b_skip_raw(x)).collect();
    let mut best: Option<Candidate> = None;
    let consider = |c: Option<Candidate>, best: &mut Option<Candidate>| {
        if let Some(c) = c {
            if opts.allow & c.technique.bit() == 0 {
                return;
            }
            if best.as_ref().map(|b| c.score > b.score).unwrap_or(true) {
                *best = Some(c);
            }
        }
    };
    let a_ok = ctx.a.usable;
    let b_ok = ctx.b.usable;
    let octave = if a_ok && b_ok { octave_choice(a, b, opts.max_stretch) } else { None };
    let a_bars = ctx.a.bars_total();
    let b_bars = ctx.b.bars_total().min(96);
    if a_ok {
        let first_a = (0..a_bars).find(|&x| ctx.a.bar_time(x) >= opts.a_earliest).unwrap_or(a_bars);
        let b_entries: Vec<i64> = if b_ok { (0..b_bars).collect() } else { Vec::new() };
        if let Some((k, _)) = octave {
            for a0 in first_a..a_bars {
                for &b0 in &b_entries {
                    for &(t, lens) in &[
                        (Technique::BassSwapBlend, &[32i64, 16, 8][..]),
                        (Technique::FilterSweep, &[16i64, 8][..]),
                        (Technique::ShortBlend, &[4i64, 2][..]),
                    ] {
                        for &bars in lens {
                            if a0 + bars > a_bars || b0 as f64 + bars as f64 * k > b_bars as f64 + 0.5 {
                                continue;
                            }
                            consider(ctx.evaluate(t, a0, bars, b0, k, true), &mut best);
                        }
                    }
                    if b0 <= 32 && a0 >= 1 {
                        consider(ctx.evaluate(Technique::DownbeatCut, a0, 0, b0, k, true), &mut best);
                        consider(ctx.evaluate(Technique::EchoOut, a0, 0, b0, k, true), &mut best);
                    }
                }
            }
        } else {
            let b_starts: Vec<i64> = if b_ok { (0..b_bars.min(33)).collect() } else { vec![-1] };
            for a0 in first_a.max(1)..=a_bars {
                for &b0 in &b_starts {
                    consider(ctx.evaluate_echo_free(a0, b0), &mut best);
                }
            }
        }
    }
    match best {
        Some(c) if c.score > CROSSFADE_FLOOR || opts.allow & Technique::Crossfade.bit() == 0 => build(&ctx, &c),
        _ => build_crossfade(&ctx),
    }
}

impl<'a> Ctx<'a> {
    fn evaluate_echo_free(&self, a1: i64, b0: i64) -> Option<Candidate> {
        let a = &self.a;
        let a_end = a.bar_time(a1);
        if a_end < self.opts.a_earliest + a.an.beat_period_at(a_end) * 4.0 || a_end > a.an.duration + 0.01 {
            return None;
        }
        if a.last_beat() < a_end - a.an.beat_period_at(a_end) * 4.5 {
            return None;
        }
        if b0 >= 0 {
            let bt = self.b.bar_time(b0);
            if bt < -0.5 || bt - self.b.an.audible_start > self.opts.max_b_skip {
                return None;
            }
        }
        let phrase = 0.65 * a.phrase(a1) + 0.35 * if b0 >= 0 { self.b.phrase(b0) } else { 0.6 };
        let a_skip = self.a_skip(a1);
        let b_skip = if b0 >= 0 { self.b_skip(b0) } else { 0.0 };
        let tail_quiet = ((a.body - a.mean_loud(a1, a1 + 4)) / 10.0).clamp(0.0, 1.0);
        let grid = a.an.beat_confidence.clamp(0.0, 1.0);
        let score = -0.04 + 0.04 * tail_quiet + 0.22 * phrase + 0.12 * 0.5 + 0.12 * grid - 0.22 * a_skip - 0.3 * b_skip;
        Some(Candidate {
            technique: Technique::EchoOut,
            score,
            parts: ScoreParts {
                phrase,
                energy: 0.5,
                vocal_clash: 0.0,
                key: self.keyc,
                tempo: 1.0,
                grid,
                a_skip,
                b_skip,
            },
            a0: a1,
            bars: 0,
            b0,
            k: 1.0,
            ratio: 1.0,
            beatmatched: false,
        })
    }
}

fn ramp_seconds(r: f64) -> f64 {
    ((r - 1.0).abs() / 0.004).clamp(2.0, 24.0)
}

fn locked_mapping(ctx: &Ctx, a0: i64, b0: i64, k: f64, pre_beats: i64, beats: i64, a_start: f64) -> Vec<(f64, f64)> {
    let ja0 = ctx.a.bar_beat(a0);
    let kb0 = ctx.b.bar_beat(b0);
    let mut m = Vec::with_capacity((pre_beats + beats + 1) as usize + 256);
    for i in -pre_beats..=beats {
        let t = ctx.a.beat_time(ja0 + i as f64) - a_start;
        let p = ctx.b.beat_time(kb0 + i as f64 * k);
        if let Some(&(lt, lp)) = m.last() {
            if t <= lt + 1e-4 || p <= lp {
                continue;
            }
        }
        m.push((t, p));
    }
    m
}

fn append_ramp(m: &mut Vec<(f64, f64)>, ramp_len: f64) -> (f64, f64) {
    let n = m.len();
    let (te, pe) = m[n - 1];
    let re = if n >= 2 { (pe - m[n - 2].1) / (te - m[n - 2].0) } else { 1.0 };
    let steps = (ramp_len / 0.1).ceil().max(1.0) as usize;
    for i in 1..=steps {
        let tau = ramp_len * i as f64 / steps as f64;
        let p = pe + re * tau + (1.0 - re) * tau * tau / (2.0 * ramp_len);
        m.push((te + tau, p));
    }
    let (tl, pl) = m[m.len() - 1];
    m.push((tl + 1.0, pl + 1.0));
    (te, te + ramp_len)
}

fn clamp_rates(m: &mut [(f64, f64)], max_stretch: f64) -> bool {
    let mut ok = true;
    for i in 1..m.len() {
        let dt = m[i].0 - m[i - 1].0;
        let r = (m[i].1 - m[i - 1].1) / dt;
        if (r - 1.0).abs() > max_stretch {
            ok = false;
            let rc = r.clamp(1.0 - max_stretch, 1.0 + max_stretch);
            let shift = m[i - 1].1 + rc * dt - m[i].1;
            for p in m[i..].iter_mut() {
                p.1 += shift;
            }
        }
    }
    ok
}

fn finish_plan(ctx: &Ctx, mut p: Plan) -> Plan {
    let a_out = last_audible(&p.decks[0].lanes[LANE_GAIN]);
    let echo_tail = if p.echo_delay > 0.0 && p.echo_feedback > 0.0 {
        let repeats = (0.001f64).ln() / (p.echo_feedback as f64).ln();
        p.echo_delay * repeats.min(24.0)
    } else {
        0.0
    };
    let glide_start = p.handover.max(a_out);
    let glide_end = (glide_start + 6.0).max(p.ramp_end);
    let match_lin = 10f32.powf(p.b_match_db / 20.0);
    if (p.b_match_db).abs() > 0.05 {
        let gs = glide_start as f32;
        let ge = glide_end as f32;
        let md = p.b_match_db;
        let mut extra = Vec::new();
        for i in 0..=12 {
            extra.push(gs + (ge - gs) * i as f32 / 12.0);
        }
        p.decks[1].lanes[LANE_GAIN].scale_by(
            move |t| {
                if t <= gs {
                    match_lin
                } else if t >= ge {
                    1.0
                } else {
                    10f32.powf(md * (1.0 - (t - gs) / (ge - gs)) / 20.0)
                }
            },
            &extra,
        );
    }
    p.duration = (glide_end).max(a_out + echo_tail).max(p.ramp_end).max(p.handover + 0.5) + 0.25;
    p.decks[1].lanes[LANE_GAIN].push(p.duration, 1.0);
    for d in p.decks.iter_mut() {
        d.finalize();
    }
    let b_from = p.b_position(p.t_b) - 1.0;
    let b_to = p.b_position(p.duration) + 12.0;
    p.b_need = (b_from.max(0.0), b_to.min(ctx.b.an.duration));
    p.a_need = ((p.a_start - 14.0).max(0.0), (p.a_start + a_out + 0.5).min(ctx.a.an.duration));
    p
}

fn last_audible(l: &Lane) -> f64 {
    let mut t = 0.0;
    for w in l.points.windows(2) {
        if w[0].1 > 1e-4 || w[1].1 > 1e-4 {
            t = w[1].0 as f64;
        }
    }
    if l.points.last().map(|p| p.1 > 1e-4).unwrap_or(false) {
        t = f64::INFINITY;
    }
    t
}

fn base_plan(ctx: &Ctx, c: &Candidate, technique: Technique) -> Plan {
    Plan {
        version: PLAN_VERSION,
        technique,
        score: c.score,
        parts: c.parts.clone(),
        beatmatched: c.beatmatched,
        bars: c.bars.max(0) as u16,
        a_start: 0.0,
        a_end: 0.0,
        b_start: 0.0,
        t_b: 0.0,
        tempo_ratio: c.ratio,
        beat_multiplier: c.k as f32,
        ramp_start: 0.0,
        ramp_end: 0.0,
        handover: 0.0,
        duration: 0.0,
        echo_delay: 0.0,
        echo_feedback: 0.0,
        b_match_db: ctx.match_db,
        key_compat: ctx.keyc,
        mapping: Vec::new(),
        decks: [DeckLanes::empty(), DeckLanes::empty()],
        a_need: (0.0, 0.0),
        b_need: (0.0, 0.0),
    }
}

fn build(ctx: &Ctx, c: &Candidate) -> Plan {
    match c.technique {
        Technique::BassSwapBlend | Technique::FilterSweep | Technique::ShortBlend => build_blend(ctx, c),
        Technique::DownbeatCut | Technique::EchoOut => build_cut(ctx, c),
        Technique::Crossfade => build_crossfade(ctx),
    }
}

fn build_blend(ctx: &Ctx, c: &Candidate) -> Plan {
    let mut p = base_plan(ctx, c, c.technique);
    let a = &ctx.a;
    let a_start = a.bar_time(c.a0);
    let a_end = a.bar_time(c.a0 + c.bars);
    let t_end = a_end - a_start;
    let beat = t_end / (c.bars * 4) as f64;
    let half_bar = c.a0 + c.bars / 2;
    let swap = a.bar_time(half_bar) - a_start;
    p.a_start = a_start;
    p.a_end = a_end;
    p.t_b = 0.0;
    let mut m = locked_mapping(ctx, c.a0, c.b0, c.k, 4, c.bars * 4, a_start);
    let ramp_len = ramp_seconds(c.ratio);
    let (rs, re) = append_ramp(&mut m, ramp_len);
    clamp_rates(&mut m, ctx.opts.max_stretch);
    p.mapping = m;
    p.b_start = p.b_position(0.0);
    p.tempo_ratio = map_rate(&p.mapping, t_end * 0.5);
    p.ramp_start = rs;
    p.ramp_end = re;
    let [da, db] = &mut p.decks;
    match c.technique {
        Technique::BassSwapBlend => {
            let fade_in_end = swap;
            db.lanes[LANE_GAIN].push(0.0, 0.0);
            db.lanes[LANE_GAIN].curve(0.0, fade_in_end, 0.0, 1.0, Shape::EqualPowerIn);
            db.lanes[LANE_HIGH].push(0.0, 0.25);
            db.lanes[LANE_HIGH].curve(0.0, fade_in_end, 0.25, 1.0, Shape::Smooth);
            db.lanes[LANE_MID].push(0.0, 0.6);
            db.lanes[LANE_MID].curve(0.0, fade_in_end * 0.75, 0.6, 1.0, Shape::Smooth);
            let sw0 = swap - beat * 0.12;
            let sw1 = swap + beat * 0.04;
            db.lanes[LANE_LOW].push(0.0, 0.0);
            db.lanes[LANE_LOW].push(sw0, 0.0);
            db.lanes[LANE_LOW].curve(sw0, sw1, 0.0, 1.0, Shape::EqualPowerIn);
            da.lanes[LANE_LOW].push(0.0, 1.0);
            da.lanes[LANE_LOW].push(sw0, 1.0);
            da.lanes[LANE_LOW].curve(sw0, sw1, 1.0, 0.0, Shape::EqualPowerOut);
            da.lanes[LANE_HIGH].push(0.0, 1.0);
            da.lanes[LANE_HIGH].push(swap, 1.0);
            da.lanes[LANE_HIGH].curve(swap, t_end, 1.0, 0.2, Shape::Smooth);
            let mid_from = swap + (t_end - swap) * 0.35;
            da.lanes[LANE_MID].push(0.0, 1.0);
            da.lanes[LANE_MID].push(mid_from, 1.0);
            da.lanes[LANE_MID].curve(mid_from, t_end, 1.0, 0.45, Shape::Smooth);
            da.lanes[LANE_GAIN].push(0.0, 1.0);
            da.lanes[LANE_GAIN].push(swap, 1.0);
            da.lanes[LANE_GAIN].curve(swap, t_end, 1.0, 0.0, Shape::EqualPowerOut);
            p.handover = swap;
        }
        Technique::FilterSweep => {
            let hp_end = t_end;
            da.lanes[LANE_HP].push(0.0, 20.0);
            da.lanes[LANE_HP].exp_curve(0.0, hp_end * 0.9, 20.0, 1400.0);
            da.lanes[LANE_HP].exp_curve(hp_end * 0.9, hp_end, 1400.0, 3200.0);
            da.lanes[LANE_GAIN].push(0.0, 1.0);
            da.lanes[LANE_GAIN].push(t_end * 0.6, 1.0);
            da.lanes[LANE_GAIN].curve(t_end * 0.6, t_end, 1.0, 0.0, Shape::EqualPowerOut);
            db.lanes[LANE_LP].push(0.0, 350.0);
            db.lanes[LANE_LP].exp_curve(0.0, swap, 350.0, 20000.0);
            db.lanes[LANE_GAIN].push(0.0, 0.0);
            db.lanes[LANE_GAIN].curve(0.0, t_end * 0.35, 0.0, 1.0, Shape::EqualPowerIn);
            db.lanes[LANE_LOW].push(0.0, 0.0);
            db.lanes[LANE_LOW].push(swap - beat * 0.12, 0.0);
            db.lanes[LANE_LOW].curve(swap - beat * 0.12, swap + beat * 0.04, 0.0, 1.0, Shape::EqualPowerIn);
            da.lanes[LANE_LOW].push(0.0, 1.0);
            da.lanes[LANE_LOW].push(swap - beat * 0.12, 1.0);
            da.lanes[LANE_LOW].curve(swap - beat * 0.12, swap + beat * 0.04, 1.0, 0.0, Shape::EqualPowerOut);
            p.handover = swap;
        }
        _ => {
            db.lanes[LANE_GAIN].push(0.0, 0.0);
            db.lanes[LANE_GAIN].curve(0.0, swap, 0.0, 1.0, Shape::EqualPowerIn);
            db.lanes[LANE_LOW].push(0.0, 0.0);
            db.lanes[LANE_LOW].push(swap - beat * 0.12, 0.0);
            db.lanes[LANE_LOW].curve(swap - beat * 0.12, swap + beat * 0.04, 0.0, 1.0, Shape::EqualPowerIn);
            da.lanes[LANE_LOW].push(0.0, 1.0);
            da.lanes[LANE_LOW].push(swap - beat * 0.12, 1.0);
            da.lanes[LANE_LOW].curve(swap - beat * 0.12, swap + beat * 0.04, 1.0, 0.0, Shape::EqualPowerOut);
            da.lanes[LANE_GAIN].push(0.0, 1.0);
            da.lanes[LANE_GAIN].push(swap, 1.0);
            da.lanes[LANE_GAIN].curve(swap, t_end, 1.0, 0.0, Shape::EqualPowerOut);
            p.handover = swap;
        }
    }
    finish_plan(ctx, p)
}

fn build_cut(ctx: &Ctx, c: &Candidate) -> Plan {
    let mut p = base_plan(ctx, c, c.technique);
    let a = &ctx.a;
    let cut_abs = a.bar_time(c.a0);
    let beat = a.an.beat_period_at(cut_abs - 0.01);
    let lead = if c.technique == Technique::EchoOut { a.bar_time(c.a0 - 1) } else { cut_abs - beat };
    let a_start = lead.max(ctx.opts.a_earliest.min(cut_abs - 0.05));
    let cut = cut_abs - a_start;
    p.a_start = a_start;
    p.a_end = cut_abs;
    p.t_b = cut;
    if c.beatmatched {
        let ratio = c.ratio_or_local(ctx);
        let pe = ctx.b.bar_time(c.b0);
        let mut m: Vec<(f64, f64)> = (0..=4).rev().map(|i| (cut - i as f64 * beat, pe - i as f64 * beat * ratio)).collect();
        let lock = 2.0 * beat;
        m.push((cut + lock, pe + lock * ratio));
        let ramp_len = ramp_seconds(ratio);
        let (rs, re) = append_ramp(&mut m, ramp_len);
        clamp_rates(&mut m, ctx.opts.max_stretch);
        p.mapping = m;
        p.tempo_ratio = ratio;
        p.ramp_start = rs;
        p.ramp_end = re;
    } else {
        let b_start = if c.b0 >= 0 { ctx.b.bar_time(c.b0).max(0.0) } else { ctx.b.an.audible_start };
        let entry = cut + if c.technique == Technique::EchoOut { beat } else { 0.0 };
        p.t_b = entry;
        p.mapping = vec![(entry - 1.0, b_start - 1.0), (entry, b_start), (entry + 1.0, b_start + 1.0)];
        p.tempo_ratio = 1.0;
        p.ramp_start = entry;
        p.ramp_end = entry;
    }
    p.b_start = p.b_position(p.t_b);
    let fade = 0.006;
    let [da, db] = &mut p.decks;
    if c.technique == Technique::EchoOut {
        let delay_beats = if a.an.bpm > 0.0 && a.an.bpm < 95.0 { 0.5 } else { 0.75 };
        p.echo_delay = beat * delay_beats;
        p.echo_feedback = 0.58;
        da.lanes[LANE_ECHO].push(0.0, 0.0);
        da.lanes[LANE_ECHO].push(cut - beat, 0.0);
        da.lanes[LANE_ECHO].curve(cut - beat, cut, 0.0, 1.0, Shape::Smooth);
        da.lanes[LANE_LOW].push(0.0, 1.0);
        da.lanes[LANE_LOW].push(cut - beat, 1.0);
        da.lanes[LANE_LOW].curve(cut - beat, cut, 1.0, 0.35, Shape::Smooth);
        da.lanes[LANE_HP].push(0.0, 20.0);
        da.lanes[LANE_HP].push(cut - beat * 2.0, 20.0);
        da.lanes[LANE_HP].exp_curve(cut - beat * 2.0, cut, 20.0, 220.0);
    }
    da.lanes[LANE_GAIN].push(0.0, 1.0);
    da.lanes[LANE_GAIN].push(cut - fade, 1.0);
    da.lanes[LANE_GAIN].curve(cut - fade, cut + fade, 1.0, 0.0, Shape::EqualPowerOut);
    let entry = p.t_b;
    let b_fade = if c.beatmatched { fade } else { 0.012 };
    db.lanes[LANE_GAIN].push(0.0, 0.0);
    db.lanes[LANE_GAIN].push(entry - b_fade, 0.0);
    db.lanes[LANE_GAIN].curve(entry - b_fade, entry + b_fade, 0.0, 1.0, Shape::EqualPowerIn);
    p.handover = cut;
    finish_plan(ctx, p)
}

impl Candidate {
    fn ratio_or_local(&self, ctx: &Ctx) -> f64 {
        let a = &ctx.a;
        let b = &ctx.b;
        let ja = a.bar_beat(self.a0);
        let kb = b.bar_beat(self.b0);
        let ta = a.beat_time(ja) - a.beat_time(ja - 8.0);
        let tb = b.beat_time(kb + 8.0 * self.k) - b.beat_time(kb);
        let r = if ta > 0.0 { tb / ta } else { self.ratio };
        r.clamp(1.0 - ctx.opts.max_stretch, 1.0 + ctx.opts.max_stretch)
    }
}

fn build_crossfade(ctx: &Ctx) -> Plan {
    let a = ctx.a.an;
    let b = ctx.b.an;
    let d = ctx.opts.crossfade_seconds.clamp(0.5, 30.0);
    let a_end = a.audible_end.max(a.lead_silence + 1.0).min(a.duration);
    let a_start = (a_end - d).max(ctx.opts.a_earliest).min(a.duration);
    let d = (a_end - a_start).max(0.25);
    let b_start = b.audible_start.max(0.0);
    let c = Candidate {
        technique: Technique::Crossfade,
        score: 0.0,
        parts: ScoreParts { key: ctx.keyc, tempo: 1.0, grid: ctx.grid, ..Default::default() },
        a0: 0,
        bars: 0,
        b0: 0,
        k: 1.0,
        ratio: 1.0,
        beatmatched: false,
    };
    let mut p = base_plan(ctx, &c, Technique::Crossfade);
    p.a_start = a_start;
    p.a_end = a_start + d;
    p.t_b = 0.0;
    p.b_start = b_start;
    p.mapping = vec![(-1.0, b_start - 1.0), (0.0, b_start), (1.0, b_start + 1.0)];
    p.handover = d * 0.5;
    p.ramp_start = 0.0;
    p.ramp_end = 0.0;
    let [da, db] = &mut p.decks;
    da.lanes[LANE_GAIN].curve(0.0, d, 1.0, 0.0, Shape::EqualPowerOut);
    db.lanes[LANE_GAIN].curve(0.0, d, 0.0, 1.0, Shape::EqualPowerIn);
    finish_plan(ctx, p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_interpolation() {
        let mut l = Lane::default();
        l.push(0.0, 0.0);
        l.push(1.0, 1.0);
        l.push(3.0, 0.0);
        assert!((l.value_at(0.5, 9.0) - 0.5).abs() < 1e-6);
        assert!((l.value_at(2.0, 9.0) - 0.5).abs() < 1e-6);
        assert_eq!(l.value_at(5.0, 9.0), 0.0);
        assert_eq!(Lane::default().value_at(1.0, 9.0), 9.0);
    }

    #[test]
    fn mapping_eval_and_ramp() {
        let mut m = vec![(0.0, 10.0), (1.0, 10.95)];
        let (rs, re) = append_ramp(&mut m, 4.0);
        assert_eq!(rs, 1.0);
        assert_eq!(re, 5.0);
        assert!((map_rate(&m, 0.5) - 0.95).abs() < 1e-9);
        assert!((map_rate(&m, 4.99) - 1.0).abs() < 0.01);
        assert!((map_rate(&m, 50.0) - 1.0).abs() < 1e-9);
        let p5 = map_eval(&m, 5.0);
        assert!((p5 - (10.95 + 0.95 * 4.0 + 0.05 * 2.0)).abs() < 1e-6);
        assert!((map_eval(&m, 7.0) - (p5 + 2.0)).abs() < 1e-6);
    }
}
