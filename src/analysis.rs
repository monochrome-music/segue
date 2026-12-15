use crate::features::{self, SR};
use crate::key::{self, Key};
use crate::loudness::LoudnessMeter;
use crate::resample::Resampler;
use crate::rhythm;
use crate::serial::{Reader, Writer};
use crate::structure::{self, PhraseBoundary};

pub const ANALYSIS_VERSION: u16 = 3;
const MAGIC: &[u8; 4] = b"SGUA";

#[derive(Clone, Debug, Default)]
pub struct Analysis {
    pub version: u16,
    pub duration: f64,
    pub bpm: f32,
    pub beat_confidence: f32,
    pub tempo_confidence: f32,
    pub variable_tempo: bool,
    pub tempo_min: f32,
    pub tempo_max: f32,
    pub grid_period: f64,
    pub grid_offset: f64,
    pub grid_rms: f32,
    pub beats: Vec<f64>,
    pub beat_strength: Vec<f32>,
    pub downbeats: Vec<u32>,
    pub downbeat_confidence: f32,
    pub phrases: Vec<PhraseBoundary>,
    pub phrase_confidence: f32,
    pub bar_loudness: Vec<f32>,
    pub bar_vocal: Vec<f32>,
    pub bar_bass: Vec<f32>,
    pub bar_novelty: Vec<f32>,
    pub key: Key,
    pub key_start: Key,
    pub key_end: Key,
    pub lufs: f32,
    pub peak: f32,
    pub lead_silence: f64,
    pub trail_silence: f64,
    pub audible_start: f64,
    pub audible_end: f64,
}

pub struct Analyzer {
    channels: usize,
    meter: LoudnessMeter,
    resampler: Resampler,
    mono: Vec<f32>,
    scratch: Vec<f32>,
    frames: u64,
    sample_rate: f64,
}

impl Analyzer {
    pub fn new(sample_rate: f64, channels: usize) -> Self {
        let channels = channels.clamp(1, 2);
        Analyzer {
            channels,
            meter: LoudnessMeter::new(sample_rate, channels),
            resampler: Resampler::new(sample_rate, SR as f64),
            mono: Vec::new(),
            scratch: Vec::new(),
            frames: 0,
            sample_rate,
        }
    }

    pub fn reserve_seconds(&mut self, seconds: f64) {
        self.mono.reserve((seconds * SR as f64) as usize + 1024);
    }

    pub fn push_planar(&mut self, chans: &[&[f32]]) {
        let n = chans.first().map(|c| c.len()).unwrap_or(0);
        if n == 0 {
            return;
        }
        let used = &chans[..chans.len().min(self.channels)];
        self.meter.push_planar(used);
        self.scratch.clear();
        if used.len() == 1 {
            self.scratch.extend_from_slice(used[0]);
        } else {
            self.scratch.extend(used[0].iter().zip(used[1].iter()).map(|(a, b)| 0.5 * (a + b)));
        }
        let scratch = std::mem::take(&mut self.scratch);
        self.resampler.push(&scratch, &mut self.mono);
        self.scratch = scratch;
        self.frames += n as u64;
    }

    pub fn finish(mut self) -> Analysis {
        self.resampler.finish(&mut self.mono);
        let expected = (self.frames as f64 * SR as f64 / self.sample_rate).round() as usize;
        self.mono.truncate(expected);
        self.meter.finish();
        let duration = self.frames as f64 / self.sample_rate;
        analyze_mono(&self.mono, &self.meter, duration)
    }
}

pub fn analyze_planar(chans: &[&[f32]], sample_rate: f64) -> Analysis {
    let mut a = Analyzer::new(sample_rate, chans.len());
    let n = chans.first().map(|c| c.len()).unwrap_or(0);
    let step = 65536;
    let mut i = 0;
    while i < n {
        let e = (i + step).min(n);
        let parts: Vec<&[f32]> = chans.iter().map(|c| &c[i..e]).collect();
        a.push_planar(&parts);
        i = e;
    }
    a.finish()
}

fn analyze_mono(mono: &[f32], meter: &LoudnessMeter, duration: f64) -> Analysis {
    let lufs = meter.integrated();
    let (lead, trail) = structure::silence_bounds(mono, SR, -54.0);
    let (aud_start, aud_end) = structure::audible_bounds(&meter.sub_powers, meter.sub_seconds, lufs, 24.0);
    let mut out = Analysis {
        version: ANALYSIS_VERSION,
        duration,
        lufs,
        peak: meter.peak,
        lead_silence: lead,
        trail_silence: trail.min(duration),
        audible_start: aud_start.max(lead),
        audible_end: aud_end.min(trail).max(aud_start.max(lead)),
        ..Default::default()
    };
    if mono.len() < (SR * 6.0) as usize {
        return out;
    }
    let feats = features::compute(mono);
    let rh = rhythm::analyze(&feats.odf, feats.fps, mono);
    let weights: Vec<f32> = feats.energy.iter().map(|e| e.sqrt()).collect();
    let chroma12 = key::fold_chroma(&feats.chroma36, &weights);
    out.key = key::detect(&chroma12);
    let nt = feats.chroma36.len();
    let quarter = (nt / 4).max(1);
    let start_end = (quarter + nt / 8).min(nt);
    out.key_start = key::detect(&key::fold_chroma(&feats.chroma36[..start_end], &weights[..start_end]));
    let tail_from = nt.saturating_sub(quarter + nt / 8);
    out.key_end = key::detect(&key::fold_chroma(&feats.chroma36[tail_from..], &weights[tail_from..]));
    out.bpm = rh.bpm;
    out.beat_confidence = rh.confidence;
    out.tempo_confidence = rh.tempo_confidence;
    out.variable_tempo = rh.variable;
    out.tempo_min = rh.tempo_min;
    out.tempo_max = rh.tempo_max;
    out.grid_period = rh.grid.period;
    out.grid_offset = rh.grid.offset;
    out.grid_rms = rh.grid.rms as f32;
    if rh.beats.len() < 8 {
        out.beats = rh.beats;
        out.beat_strength = rh.strengths;
        return out;
    }
    let bf = structure::beat_features(&feats, &rh.beats, duration);
    let db = structure::downbeats(&bf, &rh.strengths);
    let bars = structure::bar_descriptors(&bf, &rh.beats, &db.indices, &meter.sub_powers, meter.sub_seconds, duration);
    let (phr, pconf) = structure::phrases(&bars.novelty, &bars.loudness);
    out.beats = rh.beats;
    out.beat_strength = rh.strengths;
    out.downbeats = db.indices;
    out.downbeat_confidence = db.confidence;
    out.phrases = phr;
    out.phrase_confidence = pconf;
    out.bar_loudness = bars.loudness;
    out.bar_vocal = bars.vocal;
    out.bar_bass = bars.bass;
    out.bar_novelty = bars.novelty;
    out
}

impl Analysis {
    pub fn bar_count(&self) -> usize {
        self.downbeats.len()
    }

    pub fn bar_start(&self, bar: usize) -> f64 {
        self.beats[self.downbeats[bar] as usize]
    }

    pub fn beat_period_at(&self, t: f64) -> f64 {
        if self.beats.len() < 2 {
            return if self.bpm > 0.0 { 60.0 / self.bpm as f64 } else { 0.5 };
        }
        let i = self.beat_index_at(t).min(self.beats.len() - 2);
        self.beats[i + 1] - self.beats[i]
    }

    pub fn beat_index_at(&self, t: f64) -> usize {
        match self.beats.binary_search_by(|b| b.partial_cmp(&t).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
    }

    pub fn beat_time(&self, idx: f64) -> f64 {
        let n = self.beats.len();
        if n == 0 {
            return idx * 0.5;
        }
        if n == 1 {
            return self.beats[0] + idx * 0.5;
        }
        if idx <= 0.0 {
            let p = self.beats[1] - self.beats[0];
            return self.beats[0] + idx * p;
        }
        let i = idx.floor() as usize;
        if i + 1 >= n {
            let p = self.beats[n - 1] - self.beats[n - 2];
            return self.beats[n - 1] + (idx - (n - 1) as f64) * p;
        }
        let f = idx - i as f64;
        self.beats[i] * (1.0 - f) + self.beats[i + 1] * f
    }

    pub fn beat_position(&self, t: f64) -> f64 {
        let n = self.beats.len();
        if n < 2 {
            return t / 0.5;
        }
        if t <= self.beats[0] {
            return (t - self.beats[0]) / (self.beats[1] - self.beats[0]);
        }
        if t >= self.beats[n - 1] {
            return (n - 1) as f64 + (t - self.beats[n - 1]) / (self.beats[n - 1] - self.beats[n - 2]);
        }
        let i = self.beat_index_at(t);
        (i as f64) + (t - self.beats[i]) / (self.beats[i + 1] - self.beats[i])
    }

    pub fn bar_of_time(&self, t: f64) -> usize {
        let mut lo = 0;
        for (k, &d) in self.downbeats.iter().enumerate() {
            if self.beats[d as usize] <= t + 1e-6 {
                lo = k;
            } else {
                break;
            }
        }
        lo
    }

    pub fn phrase_strength(&self, bar: usize) -> f32 {
        self.phrases.iter().find(|p| p.bar as usize == bar).map(|p| p.strength).unwrap_or(0.0)
    }

    pub fn is_phrase(&self, bar: usize) -> bool {
        self.phrases.iter().any(|p| p.bar as usize == bar)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.bytes(MAGIC);
        w.u16(ANALYSIS_VERSION);
        w.f64(self.duration);
        w.f32(self.bpm);
        w.f32(self.beat_confidence);
        w.f32(self.tempo_confidence);
        w.u8(self.variable_tempo as u8);
        w.f32(self.tempo_min);
        w.f32(self.tempo_max);
        w.f64(self.grid_period);
        w.f64(self.grid_offset);
        w.f32(self.grid_rms);
        w.u32(self.beats.len() as u32);
        let base = self.beats.first().copied().unwrap_or(0.0);
        w.f64(base);
        for &b in &self.beats {
            w.f32((b - base) as f32);
        }
        for &s in &self.beat_strength {
            w.u8((s.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
        w.u32(self.downbeats.len() as u32);
        for &d in &self.downbeats {
            w.u32(d);
        }
        w.f32(self.downbeat_confidence);
        w.u32(self.phrases.len() as u32);
        for p in &self.phrases {
            w.u16(p.bar);
            w.f32(p.strength);
        }
        w.f32(self.phrase_confidence);
        for arr in [&self.bar_loudness, &self.bar_vocal, &self.bar_bass, &self.bar_novelty] {
            w.u32(arr.len() as u32);
            for &v in arr.iter() {
                w.f32(v);
            }
        }
        for k in [&self.key, &self.key_start, &self.key_end] {
            w.u8(k.index());
            w.f32(k.confidence);
        }
        w.f32(self.lufs);
        w.f32(self.peak);
        w.f64(self.lead_silence);
        w.f64(self.trail_silence);
        w.f64(self.audible_start);
        w.f64(self.audible_end);
        w.finish()
    }

    pub fn from_bytes(data: &[u8]) -> Option<Analysis> {
        let mut r = Reader::new(data);
        if r.bytes(4)? != MAGIC {
            return None;
        }
        let version = r.u16()?;
        if version != ANALYSIS_VERSION {
            return None;
        }
        let mut a = Analysis { version, ..Default::default() };
        a.duration = r.f64()?;
        a.bpm = r.f32()?;
        a.beat_confidence = r.f32()?;
        a.tempo_confidence = r.f32()?;
        a.variable_tempo = r.u8()? != 0;
        a.tempo_min = r.f32()?;
        a.tempo_max = r.f32()?;
        a.grid_period = r.f64()?;
        a.grid_offset = r.f64()?;
        a.grid_rms = r.f32()?;
        let nb = r.u32()? as usize;
        if nb > 100_000 {
            return None;
        }
        let base = r.f64()?;
        for _ in 0..nb {
            a.beats.push(base + r.f32()? as f64);
        }
        for _ in 0..nb {
            a.beat_strength.push(r.u8()? as f32 / 255.0);
        }
        let nd = r.u32()? as usize;
        if nd > nb {
            return None;
        }
        for _ in 0..nd {
            let d = r.u32()?;
            if d as usize >= nb {
                return None;
            }
            a.downbeats.push(d);
        }
        a.downbeat_confidence = r.f32()?;
        let np = r.u32()? as usize;
        if np > 10_000 {
            return None;
        }
        for _ in 0..np {
            let bar = r.u16()?;
            let strength = r.f32()?;
            a.phrases.push(PhraseBoundary { bar, strength });
        }
        a.phrase_confidence = r.f32()?;
        let mut arrays: [Vec<f32>; 4] = Default::default();
        for arr in arrays.iter_mut() {
            let n = r.u32()? as usize;
            if n > 50_000 {
                return None;
            }
            for _ in 0..n {
                arr.push(r.f32()?);
            }
        }
        let [l, v, b, n] = arrays;
        a.bar_loudness = l;
        a.bar_vocal = v;
        a.bar_bass = b;
        a.bar_novelty = n;
        let mut keys = [Key::default(); 3];
        for k in keys.iter_mut() {
            let idx = r.u8()?;
            let c = r.f32()?;
            *k = Key::from_index(idx % 24, c);
        }
        a.key = keys[0];
        a.key_start = keys[1];
        a.key_end = keys[2];
        a.lufs = r.f32()?;
        a.peak = r.f32()?;
        a.lead_silence = r.f64()?;
        a.trail_silence = r.f64()?;
        a.audible_start = r.f64()?;
        a.audible_end = r.f64()?;
        Some(a)
    }

    pub fn summary_json(&self) -> String {
        let mut s = String::with_capacity(512);
        s.push('{');
        s.push_str(&format!("\"version\":{},", self.version));
        s.push_str(&format!("\"duration\":{:.3},", self.duration));
        s.push_str(&format!("\"bpm\":{:.3},", self.bpm));
        s.push_str(&format!("\"beatConfidence\":{:.3},", self.beat_confidence));
        s.push_str(&format!("\"tempoConfidence\":{:.3},", self.tempo_confidence));
        s.push_str(&format!("\"variableTempo\":{},", self.variable_tempo));
        s.push_str(&format!("\"tempoRange\":[{:.2},{:.2}],", self.tempo_min, self.tempo_max));
        s.push_str(&format!("\"beats\":{},", self.beats.len()));
        s.push_str(&format!("\"bars\":{},", self.downbeats.len()));
        s.push_str(&format!("\"firstBeat\":{:.4},", self.beats.first().copied().unwrap_or(0.0)));
        s.push_str(&format!(
            "\"firstDownbeat\":{:.4},",
            self.downbeats.first().map(|&d| self.beats[d as usize]).unwrap_or(0.0)
        ));
        s.push_str(&format!("\"downbeatConfidence\":{:.3},", self.downbeat_confidence));
        let ph: Vec<String> = self.phrases.iter().map(|p| p.bar.to_string()).collect();
        s.push_str(&format!("\"phraseBars\":[{}],", ph.join(",")));
        s.push_str(&format!("\"phraseConfidence\":{:.3},", self.phrase_confidence));
        s.push_str(&format!(
            "\"key\":{{\"name\":\"{}\",\"camelot\":\"{}\",\"confidence\":{:.3}}},",
            self.key.name(),
            self.key.camelot(),
            self.key.confidence
        ));
        s.push_str(&format!("\"keyStart\":\"{}\",\"keyEnd\":\"{}\",", self.key_start.camelot(), self.key_end.camelot()));
        s.push_str(&format!("\"lufs\":{:.2},", self.lufs));
        s.push_str(&format!("\"peak\":{:.4},", self.peak));
        s.push_str(&format!("\"leadSilence\":{:.3},", self.lead_silence));
        s.push_str(&format!("\"trailingSilenceStart\":{:.3},", self.trail_silence));
        s.push_str(&format!("\"audibleStart\":{:.3},", self.audible_start));
        s.push_str(&format!("\"audibleEnd\":{:.3}", self.audible_end));
        s.push('}');
        s
    }
}
