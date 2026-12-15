use crate::util::XorShift;
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub struct Section {
    pub bars: usize,
    pub kick: bool,
    pub hats: bool,
    pub snare: bool,
    pub bass: bool,
    pub chords: Vec<[i32; 3]>,
    pub vocal: bool,
    pub level: f32,
}

#[derive(Clone, Debug)]
pub struct TrackSpec {
    pub sr: f32,
    pub bpm: f32,
    pub bpm_end: Option<f32>,
    pub tempo_jump: Option<(usize, f32)>,
    pub lead_silence: f64,
    pub tail_silence: f64,
    pub pickup_beats: usize,
    pub swing: f32,
    pub clicks: bool,
    pub accent_downbeat: bool,
    pub sections: Vec<Section>,
    pub seed: u64,
    pub stereo_width: f32,
}

pub struct Track {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    pub beats: Vec<f64>,
    pub downbeats: Vec<f64>,
    pub section_starts: Vec<f64>,
    pub sr: f32,
}

pub const C_MAJOR_PROG: [[i32; 3]; 4] = [[60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]];
pub const A_MINOR_PROG: [[i32; 3]; 4] = [[57, 60, 64], [62, 65, 69], [64, 68, 71], [57, 60, 64]];

pub fn transpose(prog: &[[i32; 3]], semis: i32) -> Vec<[i32; 3]> {
    prog.iter().map(|c| [c[0] + semis, c[1] + semis, c[2] + semis]).collect()
}

impl Section {
    pub fn full(bars: usize, chords: Vec<[i32; 3]>) -> Self {
        Section { bars, kick: true, hats: true, snare: true, bass: true, chords, vocal: false, level: 1.0 }
    }

    pub fn clicks(bars: usize) -> Self {
        Section { bars, kick: false, hats: false, snare: false, bass: false, chords: Vec::new(), vocal: false, level: 1.0 }
    }
}

impl TrackSpec {
    pub fn simple(bpm: f32, bars: usize, chords: Vec<[i32; 3]>) -> Self {
        TrackSpec {
            sr: 44100.0,
            bpm,
            bpm_end: None,
            tempo_jump: None,
            lead_silence: 0.0,
            tail_silence: 0.0,
            pickup_beats: 0,
            swing: 0.0,
            clicks: false,
            accent_downbeat: true,
            sections: vec![Section::full(bars, chords)],
            seed: 7,
            stereo_width: 0.3,
        }
    }

    pub fn click_track(bpm: f32, bars: usize) -> Self {
        TrackSpec {
            sr: 44100.0,
            bpm,
            bpm_end: None,
            tempo_jump: None,
            lead_silence: 0.0,
            tail_silence: 0.0,
            pickup_beats: 0,
            swing: 0.0,
            clicks: true,
            accent_downbeat: true,
            sections: vec![Section::clicks(bars)],
            seed: 3,
            stereo_width: 0.0,
        }
    }
}

fn midi_hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

fn add(buf: &mut [f32], start: usize, x: &[f32]) {
    for (i, v) in x.iter().enumerate() {
        if let Some(b) = buf.get_mut(start + i) {
            *b += *v;
        }
    }
}

fn kick(sr: f64, amp: f32) -> Vec<f32> {
    let n = (sr * 0.35) as usize;
    let mut ph = 0.0f64;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let f = 45.0 + 110.0 * (-t * 30.0).exp();
            ph += 2.0 * PI * f / sr;
            let env = (-t * 9.0).exp() * (1.0 - (-t * 2000.0).exp());
            let click = if t < 0.004 { (1.0 - t / 0.004) * 0.3 } else { 0.0 };
            ((ph.sin() * env + click) as f32) * amp
        })
        .collect()
}

fn click(sr: f64, freq: f64, amp: f32) -> Vec<f32> {
    let n = (sr * 0.03) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            ((2.0 * PI * freq * t).sin() * (-t * 180.0).exp()) as f32 * amp
        })
        .collect()
}

fn noise_hit(sr: f64, decay: f64, amp: f32, rng: &mut XorShift, tone: f64) -> Vec<f32> {
    let n = (sr * decay * 6.0) as usize;
    let mut prev = 0.0f32;
    (0..n)
        .map(|i| {
            let t = i as f64 / sr;
            let w = rng.next_f32();
            let hp = w - prev;
            prev = w;
            let env = (-t / decay).exp() as f32;
            let body = if tone > 0.0 { ((2.0 * PI * tone * t).sin() * (-t * 25.0).exp()) as f32 * 0.6 } else { 0.0 };
            (hp * 0.5 + body) * env * amp
        })
        .collect()
}

pub fn render(spec: &TrackSpec) -> Track {
    let sr = spec.sr as f64;
    let total_bars: usize = spec.sections.iter().map(|s| s.bars).sum();
    let total_beats = total_bars * 4 + spec.pickup_beats;
    let mut beats = Vec::with_capacity(total_beats + 1);
    let mut t = spec.lead_silence;
    for k in 0..=total_beats {
        beats.push(t);
        let frac = k as f64 / total_beats.max(1) as f64;
        let mut bpm = match spec.bpm_end {
            Some(e) => spec.bpm as f64 + (e as f64 - spec.bpm as f64) * frac,
            None => spec.bpm as f64,
        };
        if let Some((at, b2)) = spec.tempo_jump {
            if k >= at {
                bpm = b2 as f64;
            }
        }
        t += 60.0 / bpm;
    }
    let end_t = t + spec.tail_silence + 0.5;
    let n = (end_t * sr) as usize;
    let mut l = vec![0f32; n];
    let mut r = vec![0f32; n];
    let mut rng = XorShift(spec.seed.max(1));
    let mut downbeats = Vec::new();
    let mut section_starts = Vec::new();
    let mut bar_index = 0usize;
    let beat_at = |k: f64| -> f64 {
        let i = k.floor() as usize;
        let f = k - i as f64;
        if i + 1 < beats.len() {
            beats[i] * (1.0 - f) + beats[i + 1] * f
        } else {
            beats[beats.len() - 1]
        }
    };
    if spec.pickup_beats > 0 && spec.clicks {
        for k in 0..spec.pickup_beats {
            let s = (beats[k] * sr) as usize;
            let c = click(sr, 1000.0, 0.5);
            add(&mut l, s, &c);
            add(&mut r, s, &c);
        }
    }
    let mut vib_phase = 0.0f64;
    for sec in &spec.sections {
        let first_beat = spec.pickup_beats + bar_index * 4;
        section_starts.push(beats[first_beat]);
        for b in 0..sec.bars {
            let bar_beat = spec.pickup_beats + (bar_index + b) * 4;
            downbeats.push(beats[bar_beat]);
            for q in 0..4 {
                let k = bar_beat + q;
                let s = (beats[k] * sr) as usize;
                let accent = spec.accent_downbeat && q == 0;
                if spec.clicks {
                    let c = if accent { click(sr, 2000.0, 0.9) } else { click(sr, 1000.0, 0.5) };
                    add(&mut l, s, &c);
                    add(&mut r, s, &c);
                }
                if sec.kick {
                    let kk = kick(sr, sec.level * if accent { 0.95 } else { 0.8 });
                    add(&mut l, s, &kk);
                    add(&mut r, s, &kk);
                }
                if sec.snare && (q == 1 || q == 3) {
                    let sn = noise_hit(sr, 0.06, 0.35 * sec.level, &mut rng, 190.0);
                    add(&mut l, s, &sn);
                    add(&mut r, s, &sn);
                }
                if sec.hats {
                    for h in 0..2 {
                        let pos = if h == 0 { k as f64 } else { k as f64 + 0.5 + spec.swing as f64 * 0.5 };
                        let hs = (beat_at(pos) * sr) as usize;
                        let hh = noise_hit(sr, 0.012, if h == 0 { 0.1 } else { 0.16 } * sec.level, &mut rng, 0.0);
                        let w = spec.stereo_width;
                        let hl: Vec<f32> = hh.iter().map(|v| v * (1.0 - w)).collect();
                        add(&mut l, hs, &hl);
                        add(&mut r, hs, &hh);
                    }
                }
            }
            if !sec.chords.is_empty() {
                let chord = sec.chords[b % sec.chords.len()];
                let t0 = beats[bar_beat];
                let t1 = beats[bar_beat + 4];
                let s0 = (t0 * sr) as usize;
                let s1 = ((t1 * sr) as usize).min(n);
                for (ni, &note) in chord.iter().enumerate() {
                    let f = midi_hz(note as f64);
                    let pan = (ni as f32 - 1.0) * spec.stereo_width * 0.5;
                    for i in s0..s1 {
                        let tt = (i - s0) as f64 / sr;
                        let env = (1.0 - (-tt * 40.0).exp()) * (1.0 - (-((s1 - i) as f64 / sr) * 60.0).exp());
                        let mut v = 0.0;
                        for h in 1..=4 {
                            v += (2.0 * PI * f * h as f64 * i as f64 / sr).sin() / (h as f64 * h as f64);
                        }
                        let v = (v * env * 0.07) as f32 * sec.level;
                        l[i] += v * (1.0 - pan);
                        r[i] += v * (1.0 + pan);
                    }
                }
                if sec.bass {
                    let root = midi_hz((chord[0] - 24) as f64);
                    for e in 0..8 {
                        let ta = beat_at(bar_beat as f64 + e as f64 * 0.5);
                        let tb = beat_at(bar_beat as f64 + e as f64 * 0.5 + 0.45);
                        let a = (ta * sr) as usize;
                        let bnd = ((tb * sr) as usize).min(n);
                        for i in a..bnd {
                            let tt = (i - a) as f64 / sr;
                            let env = (1.0 - (-tt * 300.0).exp()) * (-tt * 4.0).exp();
                            let ph = 2.0 * PI * root * i as f64 / sr;
                            let v = ((ph.sin() + 0.3 * (2.0 * ph).sin()) * env * 0.22) as f32 * sec.level;
                            l[i] += v;
                            r[i] += v;
                        }
                    }
                }
                if sec.vocal {
                    let notes = [chord[2], chord[1], chord[0] + 12, chord[1]];
                    for (qi, &note) in notes.iter().enumerate() {
                        let ta = beat_at(bar_beat as f64 + qi as f64);
                        let tb = beat_at(bar_beat as f64 + qi as f64 + 0.9);
                        let a = (ta * sr) as usize;
                        let bnd = ((tb * sr) as usize).min(n);
                        let f0 = midi_hz((note - 12) as f64);
                        let mut ph = 0.0f64;
                        for i in a..bnd {
                            let tt = (i - a) as f64 / sr;
                            vib_phase += 2.0 * PI * 5.6 / sr;
                            let f = f0 * 2f64.powf(0.35 * vib_phase.sin() / 12.0);
                            ph += 2.0 * PI * f / sr;
                            let syll = 0.6 + 0.4 * (2.0 * PI * 4.0 * tt).sin().abs();
                            let env = (1.0 - (-tt * 30.0).exp()) * (1.0 - (-((bnd - i) as f64 / sr) * 40.0).exp()) * syll;
                            let mut v = 0.0;
                            for h in 1..=14 {
                                let hf = f * h as f64;
                                let formant = (-((hf - 700.0) / 300.0).powi(2)).exp()
                                    + 0.7 * (-((hf - 1200.0) / 400.0).powi(2)).exp()
                                    + 0.35 * (-((hf - 2600.0) / 500.0).powi(2)).exp()
                                    + 0.15;
                                v += (ph * h as f64).sin() * formant / h as f64;
                            }
                            let v = (v * env * 0.12) as f32 * sec.level;
                            l[i] += v;
                            r[i] += v;
                        }
                    }
                }
            }
        }
        bar_index += sec.bars;
    }
    let peak = l.iter().chain(r.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 0.98 {
        let g = 0.98 / peak;
        for v in l.iter_mut().chain(r.iter_mut()) {
            *v *= g;
        }
    }
    beats.truncate(total_beats);
    Track { left: l, right: r, beats, downbeats, section_starts, sr: spec.sr }
}

pub fn sine(sr: f32, freq: f32, secs: f32, amp: f32) -> Vec<f32> {
    (0..(sr * secs) as usize)
        .map(|i| (2.0 * PI * freq as f64 * i as f64 / sr as f64).sin() as f32 * amp)
        .collect()
}
