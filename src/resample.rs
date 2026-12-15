use std::f64::consts::PI;

const TABLE_RES: usize = 256;

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..64 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-12 {
            break;
        }
    }
    sum
}

pub struct Resampler {
    step: f64,
    half_width: f64,
    cutoff: f64,
    table: Vec<f32>,
    table_scale: f64,
    buf: Vec<f32>,
    pos: f64,
    passthrough: bool,
}

impl Resampler {
    pub fn new(in_rate: f64, out_rate: f64) -> Self {
        let step = in_rate / out_rate;
        let passthrough = (step - 1.0).abs() < 1e-9;
        let cutoff = 0.5 * (1.0f64).min(out_rate / in_rate) * 0.94;
        let zero_crossings = 14.0;
        let half_width = zero_crossings / (2.0 * cutoff);
        let beta = 8.6;
        let n = (half_width.ceil() as usize + 2) * TABLE_RES;
        let table_scale = TABLE_RES as f64;
        let norm = bessel_i0(beta);
        let table = (0..=n)
            .map(|i| {
                let x = i as f64 / table_scale;
                if x > half_width {
                    return 0.0;
                }
                let s = if x == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * PI * cutoff * x).sin() / (PI * x)
                };
                let r = x / half_width;
                let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / norm;
                (s * w) as f32
            })
            .collect();
        Resampler {
            step,
            half_width,
            cutoff,
            table,
            table_scale,
            buf: Vec::new(),
            pos: 0.0,
            passthrough,
        }
    }

    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    #[inline]
    fn kernel(&self, x: f64) -> f32 {
        let ax = x.abs() * self.table_scale;
        let i = ax as usize;
        if i + 1 >= self.table.len() {
            return 0.0;
        }
        let f = (ax - i as f64) as f32;
        self.table[i] * (1.0 - f) + self.table[i + 1] * f
    }

    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        if self.passthrough {
            out.extend_from_slice(input);
            return;
        }
        if self.buf.is_empty() {
            let pad = self.half_width.ceil() as usize + 1;
            self.buf.resize(pad, 0.0);
            self.pos = pad as f64;
        }
        self.buf.extend_from_slice(input);
        self.drain(out, false);
    }

    pub fn finish(&mut self, out: &mut Vec<f32>) {
        if self.passthrough {
            return;
        }
        let pad = self.half_width.ceil() as usize + 2;
        self.buf.extend(std::iter::repeat(0.0).take(pad));
        self.drain(out, true);
    }

    fn drain(&mut self, out: &mut Vec<f32>, flush: bool) {
        let hw = self.half_width;
        let len = self.buf.len() as f64;
        let limit = if flush { len - hw.ceil() - 1.0 } else { len - hw - 1.0 };
        while self.pos < limit {
            let center = self.pos;
            let start = (center - hw).ceil().max(0.0) as usize;
            let end = ((center + hw).floor() as usize).min(self.buf.len() - 1);
            let mut acc = 0.0f32;
            for j in start..=end {
                acc += self.buf[j] * self.kernel(j as f64 - center);
            }
            out.push(acc);
            self.pos += self.step;
        }
        let keep_from = (self.pos - hw).floor() as isize - 2;
        if keep_from > 4096 {
            let k = keep_from as usize;
            self.buf.drain(0..k);
            self.pos -= k as f64;
        }
    }
}

pub fn resample(input: &[f32], in_rate: f64, out_rate: f64) -> Vec<f32> {
    let mut r = Resampler::new(in_rate, out_rate);
    let mut out = Vec::with_capacity((input.len() as f64 * out_rate / in_rate) as usize + 16);
    r.push(input, &mut out);
    r.finish(&mut out);
    let expected = (input.len() as f64 * out_rate / in_rate).round() as usize;
    out.truncate(expected);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_sine_and_rejects_alias() {
        let sr = 48000.0;
        let n = 48000;
        let tone: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 1000.0 * i as f64 / sr).sin() as f32 * 0.5)
            .collect();
        let out = resample(&tone, sr, 22050.0);
        assert!((out.len() as i64 - 22050).abs() <= 1);
        let rms = (out[2000..20000].iter().map(|x| x * x).sum::<f32>() / 18000.0).sqrt();
        assert!((rms - 0.5 / 2f32.sqrt()).abs() < 0.01, "rms {rms}");
        let hi: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 15000.0 * i as f64 / sr).sin() as f32 * 0.5)
            .collect();
        let out = resample(&hi, sr, 22050.0);
        let rms = (out[2000..20000].iter().map(|x| x * x).sum::<f32>() / 18000.0).sqrt();
        assert!(rms < 0.003, "alias rms {rms}");
    }

    #[test]
    fn streaming_matches_batch() {
        let sr = 44100.0;
        let x: Vec<f32> = (0..30000).map(|i| ((i as f32) * 0.013).sin() * 0.3).collect();
        let batch = resample(&x, sr, 22050.0);
        let mut r = Resampler::new(sr, 22050.0);
        let mut out = Vec::new();
        for c in x.chunks(777) {
            r.push(c, &mut out);
        }
        r.finish(&mut out);
        out.truncate(batch.len());
        for (a, b) in batch.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
