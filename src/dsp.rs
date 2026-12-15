#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eq {
    pub low: f32,
    pub mid: f32,
    pub high: f32,
    pub hp: f32,
    pub lp: f32,
}

pub const XOVER_LOW: f32 = 220.0;
pub const XOVER_HIGH: f32 = 2600.0;
pub const FILTER_RESONANCE: f32 = 0.6;

impl Default for Eq {
    fn default() -> Self {
        Eq { low: 1.0, mid: 1.0, high: 1.0, hp: 20.0, lp: 20000.0 }
    }
}

impl Eq {
    pub fn hp_active(&self) -> bool {
        self.hp > 21.0
    }

    pub fn lp_active(&self) -> bool {
        self.lp < 19999.0
    }

    pub fn is_flat(&self) -> bool {
        (self.low - 1.0).abs() < 1e-4 && (self.mid - 1.0).abs() < 1e-4 && (self.high - 1.0).abs() < 1e-4 && !self.hp_active() && !self.lp_active()
    }

    pub fn gain_at(&self, f: f32) -> f32 {
        let mut g = 1.0;
        if (self.low - 1.0).abs() > 1e-4 || (self.mid - 1.0).abs() > 1e-4 || (self.high - 1.0).abs() > 1e-4 {
            let xl = f / XOVER_LOW;
            let xl4 = xl * xl * xl * xl;
            let l = 1.0 / (1.0 + xl4);
            let xh = f / XOVER_HIGH;
            let xh4 = xh * xh * xh * xh;
            let h = xh4 / (1.0 + xh4);
            let band_l = l;
            let band_h = (1.0 - l) * h;
            let band_m = (1.0 - l) * (1.0 - h);
            g = self.low * band_l + self.mid * band_m + self.high * band_h;
        }
        if self.hp_active() {
            g *= highpass_mag(f, self.hp);
        }
        if self.lp_active() {
            g *= lowpass_mag(f, self.lp);
        }
        g
    }
}

fn resonance(x: f32) -> f32 {
    let lx = x.max(1e-6).log2();
    1.0 + FILTER_RESONANCE * (-(lx * lx) / 0.08).exp()
}

pub fn highpass_mag(f: f32, fc: f32) -> f32 {
    let x = f / fc;
    let x4 = x * x * x * x;
    let x8 = x4 * x4;
    x4 / (1.0 + x8).sqrt() * resonance(x)
}

pub fn lowpass_mag(f: f32, fc: f32) -> f32 {
    let x = f / fc;
    let x4 = x * x * x * x;
    let x8 = x4 * x4;
    1.0 / (1.0 + x8).sqrt() * resonance(x)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    a: f32,
    z: f32,
}

impl OnePole {
    pub fn lowpass(sr: f32, fc: f32) -> Self {
        OnePole { a: (-2.0 * std::f32::consts::PI * fc / sr).exp(), z: 0.0 }
    }

    pub fn process_lp(&mut self, x: f32) -> f32 {
        self.z = x + self.a * (self.z - x);
        self.z
    }

    pub fn process_hp(&mut self, x: f32) -> f32 {
        x - self.process_lp(x)
    }

    pub fn reset(&mut self) {
        self.z = 0.0;
    }
}

pub struct Echo {
    buf: [Vec<f32>; 2],
    mask: usize,
    pos: usize,
    delay: f32,
    feedback: f32,
    lp: [OnePole; 2],
    hp: [OnePole; 2],
    energy: f32,
}

impl Echo {
    pub fn new(sr: f32, max_seconds: f32) -> Self {
        let n = ((sr * max_seconds) as usize + 2).next_power_of_two();
        Echo {
            buf: [vec![0.0; n], vec![0.0; n]],
            mask: n - 1,
            pos: 0,
            delay: sr * 0.25,
            feedback: 0.5,
            lp: [OnePole::lowpass(sr, 5200.0); 2],
            hp: [OnePole::lowpass(sr, 260.0); 2],
            energy: 0.0,
        }
    }

    pub fn configure(&mut self, delay_samples: f32, feedback: f32) {
        self.delay = delay_samples.clamp(16.0, (self.mask - 4) as f32);
        self.feedback = feedback.clamp(0.0, 0.9);
    }

    pub fn reset(&mut self) {
        for b in self.buf.iter_mut() {
            b.iter_mut().for_each(|v| *v = 0.0);
        }
        for f in self.lp.iter_mut().chain(self.hp.iter_mut()) {
            f.reset();
        }
        self.energy = 0.0;
    }

    pub fn is_silent(&self) -> bool {
        self.energy < 1e-9
    }

    #[inline]
    pub fn process(&mut self, in_l: f32, in_r: f32) -> (f32, f32) {
        let d = self.delay;
        let di = d as usize;
        let frac = d - di as f32;
        let mut out = [0f32; 2];
        let input = [in_l, in_r];
        for c in 0..2 {
            let b = &self.buf[c];
            let i0 = (self.pos.wrapping_sub(di)) & self.mask;
            let i1 = (self.pos.wrapping_sub(di + 1)) & self.mask;
            let y = b[i0] * (1.0 - frac) + b[i1] * frac;
            out[c] = y;
            let fb = self.hp[c].process_hp(self.lp[c].process_lp(y)) * self.feedback;
            self.buf[c][self.pos] = input[c] + fb;
        }
        self.energy = self.energy * 0.9995 + 0.0005 * (out[0] * out[0] + out[1] * out[1] + in_l * in_l + in_r * in_r);
        self.pos = (self.pos + 1) & self.mask;
        (out[0], out[1])
    }
}

pub struct Limiter {
    lookahead: usize,
    threshold: f32,
    release: f32,
    delay: [Vec<f32>; 2],
    dq_idx: Vec<u64>,
    dq_val: Vec<f32>,
    dq_head: usize,
    dq_len: usize,
    box_buf: Vec<f32>,
    box_sum: f64,
    held: f32,
    n: u64,
    pub reduction: f32,
}

impl Limiter {
    pub fn new(sr: f32, threshold: f32) -> Self {
        let lookahead = ((sr * 0.0025) as usize).max(32);
        let cap = lookahead + 2;
        Limiter {
            lookahead,
            threshold,
            release: (-1.0 / (sr * 0.12)).exp(),
            delay: [vec![0.0; cap], vec![0.0; cap]],
            dq_idx: vec![0; cap],
            dq_val: vec![1.0; cap],
            dq_head: 0,
            dq_len: 0,
            box_buf: vec![1.0; lookahead + 1],
            box_sum: (lookahead + 1) as f64,
            held: 1.0,
            n: 0,
            reduction: 1.0,
        }
    }

    pub fn latency(&self) -> usize {
        self.lookahead
    }

    pub fn reset(&mut self) {
        for d in self.delay.iter_mut() {
            d.iter_mut().for_each(|v| *v = 0.0);
        }
        self.box_buf.iter_mut().for_each(|v| *v = 1.0);
        self.box_sum = self.box_buf.len() as f64;
        self.dq_head = 0;
        self.dq_len = 0;
        self.held = 1.0;
        self.n = 0;
        self.reduction = 1.0;
    }

    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let cap = self.delay[0].len();
        let w = (self.n as usize) % cap;
        let peak = l.abs().max(r.abs());
        let g_req = if peak > self.threshold { self.threshold / peak } else { 1.0 };
        while self.dq_len > 0 {
            let back = (self.dq_head + self.dq_len - 1) % cap;
            if self.dq_val[back] >= g_req {
                self.dq_len -= 1;
            } else {
                break;
            }
        }
        let slot = (self.dq_head + self.dq_len) % cap;
        self.dq_idx[slot] = self.n;
        self.dq_val[slot] = g_req;
        self.dq_len += 1;
        let window = self.lookahead as u64 + 1;
        while self.dq_len > 0 && self.dq_idx[self.dq_head] + window <= self.n {
            self.dq_head = (self.dq_head + 1) % cap;
            self.dq_len -= 1;
        }
        let min_g = self.dq_val[self.dq_head];
        self.held = if min_g < self.held { min_g } else { min_g + (self.held - min_g) * self.release };
        let bl = self.lookahead + 1;
        let bi = (self.n as usize) % bl;
        self.box_sum += self.held as f64 - self.box_buf[bi] as f64;
        self.box_buf[bi] = self.held;
        let g = (self.box_sum / bl as f64) as f32;
        let ri = (w + cap - self.lookahead) % cap;
        let out_l = self.delay[0][ri] * g;
        let out_r = self.delay[1][ri] * g;
        self.delay[0][w] = l;
        self.delay[1][w] = r;
        self.n += 1;
        self.reduction = g;
        (out_l, out_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolator_is_unity_when_flat_and_kills_bands() {
        let flat = Eq::default();
        for f in [20.0, 100.0, 220.0, 1000.0, 2600.0, 9000.0] {
            assert!((flat.gain_at(f) - 1.0).abs() < 1e-6);
        }
        let all = Eq { low: 1.0, mid: 1.0, high: 1.0, hp: 20.0, lp: 20000.0 };
        assert!(all.is_flat());
        let kill = Eq { low: 0.0, ..Eq::default() };
        assert!(kill.gain_at(50.0) < 0.01);
        assert!(kill.gain_at(1000.0) > 0.97);
        let hk = Eq { high: 0.0, ..Eq::default() };
        assert!(hk.gain_at(10000.0) < 0.01);
        let unity_sum = Eq { low: 0.5, mid: 0.5, high: 0.5, ..Eq::default() };
        assert!((unity_sum.gain_at(700.0) - 0.5).abs() < 1e-5);
    }

    #[test]
    fn filters_have_expected_shape() {
        assert!(highpass_mag(100.0, 1000.0) < 0.001);
        assert!(highpass_mag(10000.0, 1000.0) > 0.99);
        assert!(highpass_mag(1000.0, 1000.0) > 1.0);
        assert!(lowpass_mag(100.0, 1000.0) > 0.99);
        assert!(lowpass_mag(8000.0, 1000.0) < 0.001);
    }

    #[test]
    fn limiter_holds_ceiling_and_is_transparent_below() {
        let sr = 48000.0;
        let mut lim = Limiter::new(sr, 0.95);
        let lat = lim.latency();
        let mut max_out = 0.0f32;
        let mut quiet_err = 0.0f32;
        let n = 48000;
        let mut hist = vec![0.0f32; n];
        for i in 0..n {
            let x = if (10000..20000).contains(&i) {
                1.8 * (i as f32 * 0.05).sin()
            } else if i == 30000 {
                3.0
            } else {
                0.5 * (i as f32 * 0.01).sin()
            };
            hist[i] = x;
            let (y, _) = lim.process(x, x);
            max_out = max_out.max(y.abs());
            if i >= lat && i < 9000 {
                quiet_err = quiet_err.max((y - hist[i - lat]).abs());
            }
        }
        assert!(max_out <= 0.9501, "max {max_out}");
        assert!(quiet_err < 1e-6, "err {quiet_err}");
    }

    #[test]
    fn echo_repeats_and_decays() {
        let sr = 48000.0;
        let mut e = Echo::new(sr, 2.0);
        e.configure(12000.0, 0.5);
        let mut out = vec![0f32; 60000];
        for (i, o) in out.iter_mut().enumerate() {
            let x = if i < 64 { 1.0 } else { 0.0 };
            *o = e.process(x, x).0;
        }
        let e1: f32 = out[12000..12400].iter().map(|v| v * v).sum();
        let e2: f32 = out[24000..24400].iter().map(|v| v * v).sum();
        let e3: f32 = out[36000..36400].iter().map(|v| v * v).sum();
        assert!(e1 > e2 && e2 > e3 && e3 > 0.0);
        assert!(out[6000].abs() < 1e-6);
    }
}
