use crate::dsp::Eq;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::f32::consts::PI;
use std::sync::Arc;

pub struct Pcm {
    pub data: [Vec<i16>; 2],
    pub channels: usize,
    pub start: i64,
    pub len: usize,
    pub filled: usize,
    dither: u32,
}

impl Default for Pcm {
    fn default() -> Self {
        Pcm::new()
    }
}

impl Pcm {
    pub fn new() -> Self {
        Pcm { data: [Vec::new(), Vec::new()], channels: 0, start: 0, len: 0, filled: 0, dither: 0x9e37_79b9 }
    }

    pub fn reserve(&mut self, start: i64, frames: usize, channels: usize) {
        let channels = channels.clamp(1, 2);
        for c in 0..2 {
            let d = &mut self.data[c];
            d.clear();
            if c < channels {
                d.resize(frames, 0);
            } else {
                d.shrink_to_fit();
            }
        }
        self.channels = channels;
        self.start = start;
        self.len = frames;
        self.filled = 0;
    }

    pub fn release(&mut self) {
        for d in self.data.iter_mut() {
            d.clear();
            d.shrink_to_fit();
        }
        self.len = 0;
        self.filled = 0;
        self.channels = 0;
    }

    fn rand(&mut self) -> f32 {
        let mut x = self.dither;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.dither = x;
        (x as f32 / u32::MAX as f32) - 0.5
    }

    pub fn write(&mut self, offset: usize, chans: &[&[f32]]) {
        let n = chans.first().map(|c| c.len()).unwrap_or(0);
        if offset >= self.len {
            return;
        }
        let n = n.min(self.len - offset);
        for c in 0..self.channels {
            let src = chans[c.min(chans.len() - 1)];
            for i in 0..n {
                let d = self.rand() + self.rand();
                let v = (src[i] * 32767.0 + d).round().clamp(-32768.0, 32767.0) as i16;
                self.data[c][offset + i] = v;
            }
        }
        self.filled = self.filled.max(offset + n);
    }

    #[inline]
    pub fn get(&self, c: usize, track_sample: i64) -> f32 {
        let i = track_sample - self.start;
        if i < 0 || i as usize >= self.filled {
            return 0.0;
        }
        let c = c.min(self.channels.max(1) - 1);
        self.data[c][i as usize] as f32 * (1.0 / 32768.0)
    }

    pub fn end(&self) -> i64 {
        self.start + self.filled as i64
    }

    pub fn ready(&self) -> bool {
        self.channels > 0 && self.filled >= self.len && self.len > 0
    }
}

pub trait DeckControl {
    fn position(&self, out_sample: f64) -> f64;
    fn eq(&self, out_sample: f64) -> Eq;
}

pub fn fft_size_for(sr: f32) -> (usize, usize) {
    if sr > 50000.0 {
        (8192, 1024)
    } else if sr < 32000.0 {
        (2048, 256)
    } else {
        (4096, 512)
    }
}

pub struct SpectralDeck {
    pub n: usize,
    pub hs: usize,
    sr: f32,
    fft: Arc<dyn RealToComplex<f32>>,
    ifft: Arc<dyn ComplexToReal<f32>>,
    win: Vec<f32>,
    norm: f32,
    time: Vec<f32>,
    spec: [Vec<Complex32>; 2],
    scratch_f: Vec<Complex32>,
    scratch_i: Vec<Complex32>,
    mag: Vec<f32>,
    phase_a: Vec<f32>,
    prev_phase_a: Vec<f32>,
    phase_s: Vec<f32>,
    logmag: Vec<f32>,
    prev_logmag: Vec<f32>,
    gains: Vec<f32>,
    is_peak: Vec<u8>,
    owner: Vec<u32>,
    ola: [Vec<f32>; 2],
    ola_mask: usize,
    next_center: i64,
    done_until: i64,
    prev_pos: i64,
    have_prev: bool,
    have_prev_spec: bool,
    pub identity: bool,
    pub want_identity: bool,
    identity_wait: u32,
    df_avg: f32,
    prev_df: f32,
    since_transient: u32,
    k_reset: usize,
    k_df_lo: usize,
    k_df_hi: usize,
    primed: bool,
    consumed: i64,
    lock_left: u32,
    pos_err: f64,
    last_eq: Eq,
    pub transients: u32,
    pub last_pos: f64,
    pub last_rate: f64,
    pub offset: i64,
    identity_frames: u32,
    pub channels: usize,
}

impl SpectralDeck {
    pub fn new(sr: f32) -> Self {
        let (n, hs) = fft_size_for(sr);
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n);
        let ifft = planner.plan_fft_inverse(n);
        let win: Vec<f32> = (0..n).map(|i| (PI * i as f32 / n as f32).sin().powi(2)).collect();
        let mut c = 0.0f32;
        let mut j = 0;
        while j < n {
            c += win[j] * win[j];
            j += hs;
        }
        let bins = n / 2 + 1;
        let sf = fft.get_scratch_len();
        let si = ifft.get_scratch_len();
        let ola_len = (2 * n).next_power_of_two();
        let bin_hz = sr / n as f32;
        SpectralDeck {
            n,
            hs,
            sr,
            fft,
            ifft,
            win,
            norm: 1.0 / (c * n as f32),
            time: vec![0.0; n],
            spec: [vec![Complex32::new(0.0, 0.0); bins], vec![Complex32::new(0.0, 0.0); bins]],
            scratch_f: vec![Complex32::new(0.0, 0.0); sf],
            scratch_i: vec![Complex32::new(0.0, 0.0); si],
            mag: vec![0.0; bins],
            phase_a: vec![0.0; bins],
            prev_phase_a: vec![0.0; bins],
            phase_s: vec![0.0; bins],
            logmag: vec![0.0; bins],
            prev_logmag: vec![0.0; bins],
            gains: vec![1.0; bins],
            is_peak: vec![0; bins],
            owner: vec![0; bins],
            ola: [vec![0.0; ola_len], vec![0.0; ola_len]],
            ola_mask: ola_len - 1,
            next_center: 0,
            done_until: 0,
            prev_pos: 0,
            have_prev: false,
            have_prev_spec: false,
            identity: true,
            want_identity: false,
            identity_wait: 0,
            df_avg: 0.0,
            prev_df: 0.0,
            since_transient: 100,
            k_reset: ((180.0 / bin_hz) as usize).max(1),
            k_df_lo: ((150.0 / bin_hz) as usize).max(1),
            k_df_hi: ((11000.0 / bin_hz) as usize).min(bins - 1),
            primed: false,
            consumed: 0,
            lock_left: 0,
            pos_err: 0.0,
            last_eq: Eq::default(),
            transients: 0,
            last_pos: 0.0,
            last_rate: 1.0,
            offset: 0,
            identity_frames: 0,
            channels: 2,
        }
    }

    pub fn reset(&mut self) {
        for o in self.ola.iter_mut() {
            o.iter_mut().for_each(|v| *v = 0.0);
        }
        self.primed = false;
        self.have_prev = false;
        self.have_prev_spec = false;
        self.identity = true;
        self.want_identity = false;
        self.identity_wait = 0;
        self.df_avg = 0.0;
        self.prev_df = 0.0;
        self.since_transient = 100;
        self.transients = 0;
        self.lock_left = 0;
        self.pos_err = 0.0;
    }

    pub fn settled(&self) -> bool {
        self.identity && self.identity_frames as usize > self.n / self.hs + 1
    }

    pub fn latency_frames(&self) -> usize {
        self.n / self.hs
    }

    pub fn render(&mut self, pcm: &Pcm, ctl: &dyn DeckControl, out: [&mut [f32]; 2], start: i64) {
        let len = out[0].len();
        self.channels = pcm.channels.max(1);
        if !self.primed || start != self.consumed {
            self.prime(start);
        }
        let end = start + len as i64;
        while self.done_until < end {
            let c = self.next_center;
            self.compute_frame(pcm, ctl, c);
            self.next_center += self.hs as i64;
            self.done_until = self.next_center - (self.n / 2) as i64;
        }
        let [ol, or] = out;
        for i in 0..len {
            let idx = ((start + i as i64) as usize) & self.ola_mask;
            ol[i] = self.ola[0][idx];
            or[i] = self.ola[1][idx];
            self.ola[0][idx] = 0.0;
            self.ola[1][idx] = 0.0;
        }
        self.consumed = end;
    }

    fn prime(&mut self, start: i64) {
        for o in self.ola.iter_mut() {
            o.iter_mut().for_each(|v| *v = 0.0);
        }
        let half = (self.n / 2) as i64;
        self.next_center = start - half + self.hs as i64;
        self.done_until = self.next_center - half;
        self.consumed = start;
        self.have_prev = false;
        self.have_prev_spec = false;
        self.lock_left = 0;
        self.pos_err = 0.0;
        self.primed = true;
    }

    fn compute_frame(&mut self, pcm: &Pcm, ctl: &dyn DeckControl, center: i64) {
        let n = self.n;
        let hs = self.hs as i64;
        let half = (n / 2) as i64;
        let exact = ctl.position(center as f64);
        let eq = ctl.eq(center as f64);
        let mut pos;
        if self.lock_left > 0 && self.have_prev && !self.identity {
            pos = self.prev_pos + hs;
            self.lock_left -= 1;
            self.pos_err = pos as f64 - exact;
        } else {
            self.pos_err *= 0.72;
            if self.pos_err.abs() < 0.5 {
                self.pos_err = 0.0;
            }
            pos = (exact + self.pos_err).round() as i64;
            if self.have_prev && (exact + self.pos_err - (self.prev_pos + hs) as f64).abs() < 0.75 {
                pos = self.prev_pos + hs;
            }
        }
        let ha = if self.have_prev { pos - self.prev_pos } else { hs };
        if self.identity && ha != hs {
            self.identity = false;
        }
        self.last_rate = ha as f64 / hs as f64;
        self.last_pos = exact;
        let flat = eq.is_flat();
        let channels = self.channels.min(2);
        let base = (center - half) as usize;
        let skip = (self.consumed - (center - half)).clamp(0, n as i64) as usize;
        if self.identity && flat {
            let scale = self.norm * n as f32;
            for c in 0..2 {
                let src_c = c.min(channels - 1);
                for i in skip..n {
                    let w = self.win[i];
                    let x = pcm.get(src_c, pos - half + i as i64);
                    let idx = (base.wrapping_add(i)) & self.ola_mask;
                    self.ola[c][idx] += x * w * w * scale;
                }
            }
            self.have_prev_spec = false;
        } else {
            self.analyze(pcm, pos);
            let bins = n / 2 + 1;
            let transient = self.detect_transient();
            let mut ha = ha;
            if transient && !self.identity && self.have_prev {
                let lock = (n / self.hs) as i64 - 1;
                let mid = lock as f64 * 0.5 * hs as f64;
                let target = (ctl.position(center as f64 + mid) - mid).round() as i64;
                if target != pos && (target - pos).abs() < hs {
                    pos = target;
                    ha = pos - self.prev_pos;
                    self.analyze(pcm, pos);
                }
                self.lock_left = lock as u32;
                self.pos_err = pos as f64 - exact;
            }
            if !self.identity {
                if !self.have_prev_spec || ha <= 0 {
                    self.phase_s.copy_from_slice(&self.phase_a);
                } else {
                    self.propagate(ha as f32, transient);
                }
                if self.want_identity && ha == hs {
                    self.identity_wait += 1;
                    if transient || self.identity_wait > (3.0 * self.sr / self.hs as f32) as u32 {
                        self.identity = true;
                        self.want_identity = false;
                        self.identity_wait = 0;
                    }
                }
            }
            if self.identity {
                self.phase_s.copy_from_slice(&self.phase_a);
            }
            if !flat {
                if eq != self.last_eq {
                    let bin_hz = self.sr / n as f32;
                    for k in 0..bins {
                        self.gains[k] = eq.gain_at(k as f32 * bin_hz);
                    }
                    self.last_eq = eq;
                }
            }
            for c in 0..2 {
                let sp = &mut self.spec[c];
                for k in 0..bins {
                    let mut v = sp[k];
                    if !self.identity {
                        let rot = self.phase_s[k] - self.phase_a[k];
                        let (s, co) = rot.sin_cos();
                        v = Complex32::new(v.re * co - v.im * s, v.re * s + v.im * co);
                    }
                    if !flat {
                        v *= self.gains[k];
                    }
                    sp[k] = v;
                }
                sp[0].im = 0.0;
                sp[bins - 1].im = 0.0;
                let _ = self.ifft.process_with_scratch(sp, &mut self.time, &mut self.scratch_i);
                for i in skip..n {
                    let idx = (base.wrapping_add(i)) & self.ola_mask;
                    self.ola[c][idx] += self.time[i] * self.win[i] * self.norm;
                }
            }
            std::mem::swap(&mut self.prev_phase_a, &mut self.phase_a);
            std::mem::swap(&mut self.prev_logmag, &mut self.logmag);
            self.have_prev_spec = true;
        }
        self.prev_pos = pos;
        self.offset = pos - center;
        if self.identity {
            self.identity_frames = self.identity_frames.saturating_add(1);
        } else {
            self.identity_frames = 0;
        }
        self.have_prev = true;
    }

    fn analyze(&mut self, pcm: &Pcm, pos: i64) {
        let n = self.n;
        let half = (n / 2) as i64;
        let channels = self.channels.min(2);
        for c in 0..2 {
            let src_c = c.min(channels - 1);
            for i in 0..n {
                self.time[i] = pcm.get(src_c, pos - half + i as i64) * self.win[i];
            }
            let _ = self.fft.process_with_scratch(&mut self.time, &mut self.spec[c], &mut self.scratch_f);
        }
        for k in 0..n / 2 + 1 {
            let m = self.spec[0][k] + self.spec[1][k];
            let mg = m.norm();
            self.mag[k] = mg;
            self.phase_a[k] = m.im.atan2(m.re);
            self.logmag[k] = (mg + 1e-9).ln();
        }
    }

    fn detect_transient(&mut self) -> bool {
        if !self.have_prev_spec {
            self.since_transient = self.since_transient.saturating_add(1);
            return false;
        }
        let mut df = 0.0f32;
        let mut cnt = 0usize;
        for k in self.k_df_lo..=self.k_df_hi {
            let d = self.logmag[k] - self.prev_logmag[k];
            if d > 0.0 {
                df += d;
            }
            if d > 1.0 {
                cnt += 1;
            }
        }
        let span = (self.k_df_hi - self.k_df_lo + 1) as f32;
        df /= span;
        let frac = cnt as f32 / span;
        let rising = df > self.prev_df;
        let is_t = rising && df > 1.8 * self.df_avg + 0.04 && frac > 0.12 && self.since_transient > 3;
        self.df_avg = 0.92 * self.df_avg + 0.08 * df;
        self.prev_df = df;
        if is_t {
            self.since_transient = 0;
            self.transients += 1;
        } else {
            self.since_transient = self.since_transient.saturating_add(1);
        }
        is_t
    }

    fn propagate(&mut self, ha: f32, transient: bool) {
        let n = self.n as f32;
        let hs = self.hs as f32;
        let bins = self.n / 2 + 1;
        let mag = &self.mag;
        let mut floor = 0.0f32;
        for &m in mag.iter() {
            floor = floor.max(m);
        }
        floor *= 1e-5;
        for k in 0..bins {
            let m = mag[k];
            let l1 = if k >= 1 { mag[k - 1] } else { 0.0 };
            let l2 = if k >= 2 { mag[k - 2] } else { 0.0 };
            let r1 = if k + 1 < bins { mag[k + 1] } else { 0.0 };
            let r2 = if k + 2 < bins { mag[k + 2] } else { 0.0 };
            self.is_peak[k] = (m > floor && m > l1 && m >= r1 && m > l2 && m >= r2) as u8;
        }
        let mut last_peak: i64 = -1;
        let mut k = 0usize;
        while k < bins {
            if self.is_peak[k] == 1 {
                if last_peak < 0 {
                    for j in 0..=k {
                        self.owner[j] = k as u32;
                    }
                } else {
                    let lp = last_peak as usize;
                    let mut lo = lp;
                    let mut lv = f32::MAX;
                    for j in lp..=k {
                        if mag[j] < lv {
                            lv = mag[j];
                            lo = j;
                        }
                    }
                    for j in lp..lo {
                        self.owner[j] = lp as u32;
                    }
                    for j in lo..=k {
                        self.owner[j] = k as u32;
                    }
                }
                last_peak = k as i64;
            }
            k += 1;
        }
        if last_peak < 0 {
            self.phase_s.copy_from_slice(&self.phase_a);
            return;
        }
        for j in last_peak as usize..bins {
            self.owner[j] = last_peak as u32;
        }
        let two_pi = 2.0 * PI;
        for k in 0..bins {
            if self.is_peak[k] == 1 {
                let omega = two_pi * k as f32 / n;
                let dphi = crate::util::princarg(self.phase_a[k] - self.prev_phase_a[k] - omega * ha);
                let inst = omega + dphi / ha;
                self.phase_s[k] = crate::util::princarg(self.phase_s[k] + inst * hs);
            }
        }
        let reset_from = if transient { self.k_reset } else { usize::MAX };
        for k in 0..bins {
            if k >= reset_from {
                self.phase_s[k] = self.phase_a[k];
                continue;
            }
            if self.is_peak[k] == 0 {
                let p = self.owner[k] as usize;
                let rot = self.phase_s[p] - self.phase_a[p];
                self.phase_s[k] = self.phase_a[k] + rot;
            }
        }
    }
}
