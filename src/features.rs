use crate::util::{hann, median_small};
use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

pub const SR: f32 = 22050.0;
pub const ODF_N: usize = 1024;
pub const ODF_HOP: usize = 128;
pub const TON_N: usize = 4096;
pub const TON_HOP: usize = 1024;
pub const ODF_BANDS: usize = 4;
pub const TIMBRE_BANDS: usize = 12;

pub struct Features {
    pub fps: f32,
    pub odf: Vec<f32>,
    pub odf_bands: [Vec<f32>; ODF_BANDS],
    pub ton_fps: f32,
    pub chroma36: Vec<[f32; 36]>,
    pub timbre: Vec<[f32; TIMBRE_BANDS]>,
    pub vocal: Vec<f32>,
    pub bass: Vec<f32>,
    pub energy: Vec<f32>,
}

fn frame_count(len: usize, hop: usize) -> usize {
    if len == 0 {
        0
    } else {
        len / hop + 1
    }
}

fn fill_frame(x: &[f32], center: isize, win: &[f32], out: &mut [f32]) {
    let n = win.len() as isize;
    let start = center - n / 2;
    for (i, o) in out.iter_mut().enumerate() {
        let idx = start + i as isize;
        *o = if idx >= 0 && (idx as usize) < x.len() {
            x[idx as usize] * win[i]
        } else {
            0.0
        };
    }
}

pub fn odf_band_edges() -> [(usize, usize); ODF_BANDS] {
    let bin = SR / ODF_N as f32;
    let b = |f: f32| (f / bin).round() as usize;
    [(1, b(150.0)), (b(150.0) + 1, b(600.0)), (b(600.0) + 1, b(3000.0)), (b(3000.0) + 1, ODF_N / 2 - 1)]
}

pub fn compute_odf(x: &[f32]) -> (Vec<f32>, [Vec<f32>; ODF_BANDS]) {
    let n = ODF_N;
    let hop = ODF_HOP;
    let frames = frame_count(x.len(), hop);
    let win = hann(n);
    let wsum: f32 = win.iter().sum::<f32>() * 0.5;
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let mut inbuf = fft.make_input_vec();
    let mut spec = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let bins = n / 2 + 1;
    let lag = 2usize;
    let mut hist: Vec<Vec<f32>> = (0..=lag).map(|_| vec![0.0; bins]).collect();
    let edges = odf_band_edges();
    let mut bands: [Vec<f32>; ODF_BANDS] = Default::default();
    for b in bands.iter_mut() {
        b.reserve(frames);
    }
    for m in 0..frames {
        fill_frame(x, (m * hop) as isize, &win, &mut inbuf);
        fft.process_with_scratch(&mut inbuf, &mut spec, &mut scratch).ok();
        let cur = m % (lag + 1);
        let prev = (m + 1) % (lag + 1);
        for k in 0..bins {
            hist[cur][k] = (1.0 + 1000.0 * spec[k].norm() / wsum).ln();
        }
        for (bi, &(lo, hi)) in edges.iter().enumerate() {
            let mut s = 0.0;
            if m >= lag {
                for k in lo..=hi {
                    let p = hist[prev][k.saturating_sub(1)].max(hist[prev][k]).max(hist[prev][(k + 1).min(bins - 1)]);
                    let d = hist[cur][k] - p;
                    if d > 0.0 {
                        s += d;
                    }
                }
            }
            bands[bi].push(s / (hi + 1 - lo) as f32);
        }
    }
    let weights = [1.4f32, 1.0, 0.9, 0.8];
    let norms: Vec<f32> = bands
        .iter()
        .map(|b| {
            let s = crate::util::std_dev(b);
            if s > 1e-9 {
                1.0 / s
            } else {
                0.0
            }
        })
        .collect();
    let odf = (0..frames)
        .map(|m| (0..ODF_BANDS).map(|b| bands[b][m] * norms[b] * weights[b]).sum())
        .collect();
    (odf, bands)
}

struct MedianRing {
    bins: usize,
    len: usize,
    frames: Vec<Vec<f32>>,
    count: usize,
    tmp: Vec<f32>,
}

impl MedianRing {
    fn new(bins: usize, len: usize) -> Self {
        MedianRing { bins, len, frames: (0..len).map(|_| vec![0.0; bins]).collect(), count: 0, tmp: vec![0.0; len] }
    }

    fn push(&mut self, f: &[f32]) {
        let slot = self.count % self.len;
        self.frames[slot][..self.bins].copy_from_slice(&f[..self.bins]);
        self.count += 1;
    }

    fn frame(&self, idx: usize) -> &[f32] {
        &self.frames[idx % self.len]
    }

    fn median_at(&mut self, center: usize, newest: usize, out: &mut [f32]) {
        let half = self.len / 2;
        let oldest = newest.saturating_sub(self.len - 1);
        for k in 0..self.bins {
            for j in 0..self.len {
                let idx = (center + j).saturating_sub(half).clamp(oldest, newest);
                self.tmp[j] = self.frames[idx % self.len][k];
            }
            out[k] = median_small(&mut self.tmp);
        }
    }
}

pub fn timbre_band_edges() -> Vec<usize> {
    let bin = SR / TON_N as f32;
    let lo: f32 = 40.0;
    let hi: f32 = 11000.0;
    (0..=TIMBRE_BANDS)
        .map(|i| {
            let f = lo * (hi / lo).powf(i as f32 / TIMBRE_BANDS as f32);
            ((f / bin).round() as usize).clamp(1, TON_N / 2)
        })
        .collect()
}

pub fn compute_tonal(x: &[f32]) -> (Vec<[f32; 36]>, Vec<[f32; TIMBRE_BANDS]>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let n = TON_N;
    let hop = TON_HOP;
    let frames = frame_count(x.len(), hop);
    let win = hann(n);
    let wsum: f32 = win.iter().sum::<f32>() * 0.5;
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n);
    let mut inbuf = fft.make_input_vec();
    let mut spec: Vec<Complex32> = fft.make_output_vec();
    let mut scratch = fft.make_scratch_vec();
    let bin_hz = SR / n as f32;
    let max_bin = ((4300.0 / bin_hz) as usize).min(n / 2);
    let chroma_lo = (55.0 / bin_hz).ceil() as usize;
    let chroma_hi = ((4200.0 / bin_hz) as usize).min(max_bin - 2);
    let vocal_lo = (200.0 / bin_hz) as usize;
    let vocal_hi = (4000.0 / bin_hz) as usize;
    let bass_lo = (30.0 / bin_hz).round() as usize;
    let bass_hi = (150.0 / bin_hz).round() as usize;
    let tedges = timbre_band_edges();
    let ring_len = 9;
    let mut ring = MedianRing::new(max_bin + 1, ring_len);
    let mut harm = vec![0f32; max_bin + 1];
    let mut mag = vec![0f32; n / 2 + 1];
    let mut perc_tmp = vec![0f32; 9];
    let mut prev_hm = vec![0f32; max_bin + 1];
    let mut cur_hm = vec![0f32; max_bin + 1];
    let mut chroma = Vec::with_capacity(frames);
    let mut timbre = Vec::with_capacity(frames);
    let mut vocal = Vec::with_capacity(frames);
    let mut bass = Vec::with_capacity(frames);
    let mut energy = Vec::with_capacity(frames);
    let half = ring_len / 2;
    let mut finalize = |t: usize,
                        newest: usize,
                        ring: &mut MedianRing,
                        harm: &mut Vec<f32>,
                        chroma: &mut Vec<[f32; 36]>,
                        vocal: &mut Vec<f32>| {
        ring.median_at(t, newest, harm);
        let m = ring.frame(t).to_vec();
        let mut c = [0f32; 36];
        let mut vh = 0.0f32;
        let mut tot = 1e-12f32;
        let mut hsum = 1e-12f32;
        let mut flux = 0.0f32;
        let mut prev_sum = 0.0f32;
        for k in 0..=max_bin {
            let lo = k.saturating_sub(4);
            let hi = (k + 4).min(max_bin);
            let cnt = hi - lo + 1;
            perc_tmp[..cnt].copy_from_slice(&m[lo..=hi]);
            let p = median_small(&mut perc_tmp[..cnt]);
            let h = harm[k];
            let mask = h * h / (h * h + p * p + 1e-12);
            let hm = m[k] * mask;
            cur_hm[k] = hm;
            tot += m[k] * m[k];
            if k >= vocal_lo && k <= vocal_hi {
                vh += hm * hm;
                hsum += hm;
                prev_sum += prev_hm[k];
                flux += (hm - prev_hm[k]).abs();
            }
        }
        for k in chroma_lo..=chroma_hi {
            let v = cur_hm[k];
            if v > cur_hm[k - 1] && v >= cur_hm[k + 1] && v > 1e-5 {
                let a = (cur_hm[k - 1] + 1e-9).ln();
                let b = (v + 1e-9).ln();
                let cc = (cur_hm[k + 1] + 1e-9).ln();
                let (d, _) = crate::util::parabolic_peak(a, b, cc);
                let f = (k as f32 + d) * bin_hz;
                let pitch = 69.0 + 12.0 * (f / 440.0).log2();
                let pos = (pitch * 3.0).rem_euclid(36.0);
                let i0 = pos.floor() as usize % 36;
                let fr = pos - pos.floor();
                let w = v.sqrt() * if f > 2000.0 { 2000.0 / f } else { 1.0 };
                c[i0] += w * (1.0 - fr);
                c[(i0 + 1) % 36] += w * fr;
            }
        }
        std::mem::swap(&mut prev_hm, &mut cur_hm);
        chroma.push(c);
        let ratio = vh / tot;
        let fl = 2.0 * flux / (hsum + prev_sum + 1e-3);
        vocal.push(fl * ratio.max(0.0).sqrt());
    };
    for t in 0..frames {
        fill_frame(x, (t * hop) as isize, &win, &mut inbuf);
        fft.process_with_scratch(&mut inbuf, &mut spec, &mut scratch).ok();
        for k in 0..=n / 2 {
            mag[k] = spec[k].norm() / wsum;
        }
        let mut tb = [0f32; TIMBRE_BANDS];
        for b in 0..TIMBRE_BANDS {
            let mut s = 1e-10f32;
            for k in tedges[b]..tedges[b + 1].max(tedges[b] + 1) {
                s += mag[k] * mag[k];
            }
            tb[b] = 10.0 * s.log10();
        }
        timbre.push(tb);
        let mut bs = 0.0f32;
        for k in bass_lo..=bass_hi {
            bs += mag[k] * mag[k];
        }
        bass.push(bs);
        energy.push(mag.iter().map(|v| v * v).sum());
        ring.push(&mag);
        if t >= half {
            finalize(t - half, t, &mut ring, &mut harm, &mut chroma, &mut vocal);
        }
    }
    if frames > 0 {
        let start = frames.saturating_sub(half);
        let start = if frames <= half { 0 } else { start };
        for t in start..frames {
            finalize(t, frames - 1, &mut ring, &mut harm, &mut chroma, &mut vocal);
        }
    }
    (chroma, timbre, vocal, bass, energy)
}

pub fn compute(x: &[f32]) -> Features {
    let (odf, odf_bands) = compute_odf(x);
    let (chroma36, timbre, vocal, bass, energy) = compute_tonal(x);
    Features {
        fps: SR / ODF_HOP as f32,
        odf,
        odf_bands,
        ton_fps: SR / TON_HOP as f32,
        chroma36,
        timbre,
        vocal,
        bass,
        energy,
    }
}
