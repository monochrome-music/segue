use crate::util::Biquad;
use std::f64::consts::PI;

pub struct KWeighting {
    shelf: Biquad,
    hp: Biquad,
}

impl KWeighting {
    pub fn new(sr: f64) -> Self {
        let f0 = 1681.974450955533;
        let g = 3.999843853973347;
        let q = 0.7071752369554196;
        let k = (PI * f0 / sr).tan();
        let vh = 10f64.powf(g / 20.0);
        let vb = vh.powf(0.4996667741545416);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Biquad::new(
            (vh + vb * k / q + k * k) / a0,
            2.0 * (k * k - vh) / a0,
            (vh - vb * k / q + k * k) / a0,
            2.0 * (k * k - 1.0) / a0,
            (1.0 - k / q + k * k) / a0,
        );
        let f0 = 38.13547087602444;
        let q = 0.5003270373238773;
        let k = (PI * f0 / sr).tan();
        let d = 1.0 + k / q + k * k;
        let hp = Biquad::new(1.0, -2.0, 1.0, 2.0 * (k * k - 1.0) / d, (1.0 - k / q + k * k) / d);
        KWeighting { shelf, hp }
    }

    #[inline]
    pub fn process(&mut self, x: f32) -> f64 {
        self.hp.process(self.shelf.process(x as f64))
    }
}

pub struct LoudnessMeter {
    filters: Vec<KWeighting>,
    sub_len: usize,
    sub_count: usize,
    sub_acc: f64,
    pub sub_powers: Vec<f32>,
    pub sub_seconds: f64,
    pub peak: f32,
}

impl LoudnessMeter {
    pub fn new(sr: f64, channels: usize) -> Self {
        let sub_len = (sr * 0.1).round() as usize;
        LoudnessMeter {
            filters: (0..channels).map(|_| KWeighting::new(sr)).collect(),
            sub_len,
            sub_count: 0,
            sub_acc: 0.0,
            sub_powers: Vec::new(),
            sub_seconds: sub_len as f64 / sr,
            peak: 0.0,
        }
    }

    pub fn push_planar(&mut self, channels: &[&[f32]]) {
        let frames = channels.first().map(|c| c.len()).unwrap_or(0);
        let nch = channels.len().min(self.filters.len());
        let weight = if nch == 1 { 2.0 } else { 1.0 };
        for i in 0..frames {
            let mut sum = 0.0;
            for (c, ch) in channels.iter().enumerate().take(nch) {
                let x = ch[i];
                let a = x.abs();
                if a > self.peak {
                    self.peak = a;
                }
                let y = self.filters[c].process(x);
                sum += y * y;
            }
            self.sub_acc += sum * weight;
            self.sub_count += 1;
            if self.sub_count == self.sub_len {
                self.sub_powers.push((self.sub_acc / self.sub_len as f64) as f32);
                self.sub_acc = 0.0;
                self.sub_count = 0;
            }
        }
    }

    pub fn finish(&mut self) {
        if self.sub_count > self.sub_len / 4 {
            self.sub_powers.push((self.sub_acc / self.sub_count as f64) as f32);
        }
        self.sub_acc = 0.0;
        self.sub_count = 0;
    }

    pub fn integrated(&self) -> f32 {
        integrated_from_subblocks(&self.sub_powers)
    }
}

#[inline]
pub fn power_to_lufs(p: f64) -> f32 {
    if p <= 1e-15 {
        -150.0
    } else {
        (-0.691 + 10.0 * p.log10()) as f32
    }
}

pub fn integrated_from_subblocks(sub: &[f32]) -> f32 {
    if sub.len() < 4 {
        let p = sub.iter().map(|&x| x as f64).sum::<f64>() / sub.len().max(1) as f64;
        return power_to_lufs(p).max(-70.0);
    }
    let blocks: Vec<f64> = (0..=sub.len() - 4)
        .map(|i| sub[i..i + 4].iter().map(|&x| x as f64).sum::<f64>() / 4.0)
        .collect();
    let abs_gate: Vec<f64> = blocks.iter().copied().filter(|&p| power_to_lufs(p) > -70.0).collect();
    if abs_gate.is_empty() {
        return -70.0;
    }
    let mean_abs = abs_gate.iter().sum::<f64>() / abs_gate.len() as f64;
    let rel = power_to_lufs(mean_abs) - 10.0;
    let gated: Vec<f64> = abs_gate.into_iter().filter(|&p| power_to_lufs(p) > rel).collect();
    if gated.is_empty() {
        return power_to_lufs(mean_abs);
    }
    power_to_lufs(gated.iter().sum::<f64>() / gated.len() as f64)
}

pub fn range_loudness(sub: &[f32], start_s: f64, end_s: f64, sub_seconds: f64) -> f32 {
    let a = (start_s / sub_seconds).floor().max(0.0) as usize;
    let b = ((end_s / sub_seconds).ceil() as usize).min(sub.len());
    if b <= a {
        return -70.0;
    }
    let p = sub[a..b].iter().map(|&x| x as f64).sum::<f64>() / (b - a) as f64;
    power_to_lufs(p).max(-70.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(sr: f64, f: f64, amp: f32, secs: f64) -> Vec<f32> {
        (0..(sr * secs) as usize)
            .map(|i| (2.0 * PI * f * i as f64 / sr).sin() as f32 * amp)
            .collect()
    }

    #[test]
    fn ebu_reference_sine() {
        for &sr in &[44100.0, 48000.0, 22050.0] {
            let amp = 10f32.powf(-23.0 / 20.0);
            let s = sine(sr, 1000.0, amp, 20.0);
            let mut m = LoudnessMeter::new(sr, 2);
            m.push_planar(&[&s, &s]);
            m.finish();
            let l = m.integrated();
            assert!((l + 23.0).abs() < 0.15, "sr {sr} lufs {l}");
        }
    }

    #[test]
    fn gating_ignores_silence() {
        let sr = 48000.0;
        let amp = 10f32.powf(-20.0 / 20.0);
        let mut s = sine(sr, 1000.0, amp, 10.0);
        s.extend(std::iter::repeat(0.0).take((sr * 10.0) as usize));
        let mut m = LoudnessMeter::new(sr, 2);
        m.push_planar(&[&s, &s]);
        m.finish();
        assert!((m.integrated() + 20.0).abs() < 0.2);
    }
}
