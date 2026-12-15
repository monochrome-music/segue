use crate::features::{ODF_HOP, SR};
use crate::util::{mean, moving_average, parabolic_peak, percentile, std_dev};
use realfft::RealFftPlanner;

pub const MIN_BPM: f32 = 55.0;
pub const MAX_BPM: f32 = 215.0;

#[derive(Clone, Debug, Default)]
pub struct Grid {
    pub period: f64,
    pub offset: f64,
    pub rms: f64,
    pub inliers: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Rhythm {
    pub bpm: f32,
    pub beats: Vec<f64>,
    pub grid: Grid,
    pub variable: bool,
    pub tempo_min: f32,
    pub tempo_max: f32,
    pub confidence: f32,
    pub tempo_confidence: f32,
    pub strengths: Vec<f32>,
}

pub fn onset_envelope(odf: &[f32], fps: f32) -> Vec<f32> {
    if odf.is_empty() {
        return Vec::new();
    }
    let avg = moving_average(odf, (fps * 0.4) as usize);
    let mut env: Vec<f32> = odf.iter().zip(avg.iter()).map(|(a, b)| (a - b).max(0.0)).collect();
    let s = std_dev(&env);
    if s > 1e-9 {
        for v in env.iter_mut() {
            *v /= s;
        }
    }
    env
}

pub fn autocorr(x: &[f32], max_lag: usize) -> Vec<f32> {
    let n = x.len();
    if n < 4 {
        return vec![0.0; max_lag + 1];
    }
    let m = mean(x);
    let size = (2 * n).next_power_of_two();
    let mut planner = RealFftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(size);
    let inv = planner.plan_fft_inverse(size);
    let mut buf = fwd.make_input_vec();
    for (i, v) in x.iter().enumerate() {
        buf[i] = v - m;
    }
    let mut spec = fwd.make_output_vec();
    fwd.process(&mut buf, &mut spec).ok();
    for c in spec.iter_mut() {
        *c = realfft::num_complex::Complex32::new(c.norm_sqr(), 0.0);
    }
    let mut out = inv.make_output_vec();
    inv.process(&mut spec, &mut out).ok();
    let r0 = out[0].max(1e-12);
    (0..=max_lag.min(n - 1))
        .map(|l| out[l] / r0 * n as f32 / (n - l) as f32)
        .chain(std::iter::repeat(0.0).take(max_lag.saturating_sub(n - 1)))
        .collect()
}

fn lag_value(r: &[f32], lag: f32) -> f32 {
    if lag < 1.0 || lag >= (r.len() - 2) as f32 {
        return 0.0;
    }
    let i = lag.round() as usize;
    r[i - 1].max(r[i]).max(r[i + 1])
}

fn prior(bpm: f32) -> f32 {
    let d = (bpm / 118.0).log2();
    (-(d * d) / (2.0 * 0.55 * 0.55)).exp()
}

pub fn tempo_salience(r: &[f32], fps: f32, bpm: f32) -> f32 {
    let tau = 60.0 * fps / bpm;
    lag_value(r, tau) + 0.5 * lag_value(r, 2.0 * tau) + 0.25 * lag_value(r, 4.0 * tau)
}

pub fn tempo_candidates(env: &[f32], fps: f32) -> (Vec<(f32, f32)>, Vec<f32>) {
    let max_lag = (60.0 * fps / MIN_BPM * 4.5) as usize;
    let r = autocorr(env, max_lag);
    let mut grid = Vec::new();
    let mut b = MIN_BPM;
    while b <= MAX_BPM {
        grid.push((b, tempo_salience(&r, fps, b) * prior(b)));
        b += 0.25;
    }
    let mut peaks: Vec<(f32, f32)> = (1..grid.len() - 1)
        .filter(|&i| grid[i].1 >= grid[i - 1].1 && grid[i].1 > grid[i + 1].1)
        .map(|i| {
            let (d, v) = parabolic_peak(grid[i - 1].1, grid[i].1, grid[i + 1].1);
            (grid[i].0 + d * 0.25, v)
        })
        .collect();
    peaks.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    peaks.truncate(8);
    (peaks, r)
}

pub fn local_periods(env: &[f32], fps: f32, period: f32) -> Vec<f32> {
    let n = env.len();
    let win = (fps * 8.0) as usize;
    let hop = (fps * 1.0) as usize;
    if n < win * 2 || hop == 0 {
        return vec![period; n];
    }
    let lo = (period * 0.88).floor().max(2.0) as usize;
    let hi = (period * 1.12).ceil() as usize;
    let mut centers = Vec::new();
    let mut vals = Vec::new();
    let mut start = 0;
    while start + win <= n {
        let seg = &env[start..start + win];
        let energy: f32 = seg.iter().map(|v| v * v).sum::<f32>() / win as f32;
        let r = autocorr(seg, hi * 2 + 2);
        let mut best = lo;
        let mut bestv = f32::MIN;
        for l in lo..=hi {
            let v = r[l] + 0.5 * r[(2 * l).min(r.len() - 1)];
            if v > bestv {
                bestv = v;
                best = l;
            }
        }
        let p = if best > lo && best < hi {
            let (d, _) = parabolic_peak(r[best - 1], r[best], r[best + 1]);
            best as f32 + d
        } else {
            best as f32
        };
        if energy > 0.05 && bestv > 0.1 {
            centers.push((start + win / 2) as f32);
            vals.push(p);
        }
        start += hop;
    }
    if vals.is_empty() {
        return vec![period; n];
    }
    let smoothed: Vec<f32> = (0..vals.len())
        .map(|i| {
            let a = i.saturating_sub(3);
            let b = (i + 4).min(vals.len());
            crate::util::median(&vals[a..b])
        })
        .collect();
    let mut out = Vec::with_capacity(n);
    let mut j = 0;
    for t in 0..n {
        let tf = t as f32;
        while j + 1 < centers.len() && centers[j + 1] < tf {
            j += 1;
        }
        let v = if tf <= centers[0] {
            smoothed[0]
        } else if j + 1 >= centers.len() {
            smoothed[centers.len() - 1]
        } else {
            let f = (tf - centers[j]) / (centers[j + 1] - centers[j]);
            smoothed[j] * (1.0 - f) + smoothed[j + 1] * f
        };
        out.push(v);
    }
    out
}

pub fn track_beats(env: &[f32], periods: &[f32], tightness: f32) -> Vec<f32> {
    let n = env.len();
    if n == 0 {
        return Vec::new();
    }
    let mut score = vec![0f32; n];
    let mut back = vec![usize::MAX; n];
    for t in 0..n {
        let tau = periods[t].max(4.0);
        let lo = t as isize - (tau * 2.0).round() as isize;
        let hi = t as isize - (tau * 0.5).round() as isize;
        let mut best = f32::MIN;
        let mut bi = usize::MAX;
        if hi >= 0 {
            for p in lo.max(0)..=hi {
                let d = ((t as isize - p) as f32 / tau).ln();
                let v = score[p as usize] - tightness * d * d;
                if v > best {
                    best = v;
                    bi = p as usize;
                }
            }
        }
        if bi != usize::MAX && best > 0.0 {
            score[t] = env[t] + best;
            back[t] = bi;
        } else {
            score[t] = env[t];
        }
    }
    let tail = (periods[n - 1] * 1.2) as usize;
    let start = n.saturating_sub(tail.max(1));
    let mut t = start;
    for i in start..n {
        if score[i] > score[t] {
            t = i;
        }
    }
    let mut beats = vec![t];
    while back[t] != usize::MAX {
        t = back[t];
        beats.push(t);
    }
    beats.reverse();
    beats
        .into_iter()
        .map(|b| {
            let tau = periods[b];
            let w = ((tau * 0.08).round() as usize).max(1);
            let a = b.saturating_sub(w);
            let c = (b + w).min(n - 1);
            let mut m = b;
            for i in a..=c {
                if env[i] > env[m] {
                    m = i;
                }
            }
            if m > 0 && m + 1 < n {
                let (d, _) = parabolic_peak(env[m - 1], env[m], env[m + 1]);
                m as f32 + d
            } else {
                m as f32
            }
        })
        .collect()
}

fn env_at(env: &[f32], frame: f32) -> f32 {
    if frame < 0.0 {
        return 0.0;
    }
    let i = frame.round() as usize;
    if i >= env.len() {
        return 0.0;
    }
    let a = i.saturating_sub(2);
    let b = (i + 2).min(env.len() - 1);
    env[a..=b].iter().cloned().fold(0.0, f32::max)
}

fn on_mid_strength(env: &[f32], beats: &[f32]) -> (f32, f32, f32, f32) {
    if beats.len() < 4 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut on = 0.0;
    let mut mid = 0.0;
    let mut even = 0.0;
    let mut odd = 0.0;
    for i in 0..beats.len() - 1 {
        let v = env_at(env, beats[i]);
        on += v;
        if i % 2 == 0 {
            even += v;
        } else {
            odd += v;
        }
        mid += env_at(env, 0.5 * (beats[i] + beats[i + 1]));
    }
    let n = (beats.len() - 1) as f32;
    (on / n, mid / n, even / n * 2.0, odd / n * 2.0)
}

pub fn fit_line(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    if xs.len() < 2 {
        return (0.0, ys.first().copied().unwrap_or(0.0));
    }
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for (x, y) in xs.iter().zip(ys.iter()) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx) * (x - mx);
    }
    let slope = if sxx > 0.0 { sxy / sxx } else { 0.0 };
    (slope, my - slope * mx)
}

pub fn fit_grid(beats: &[f64], weights: &[f32]) -> Grid {
    let n = beats.len();
    if n < 4 {
        return Grid::default();
    }
    let mut idx: Vec<usize> = (0..n).filter(|&i| weights.get(i).copied().unwrap_or(1.0) > 0.3).collect();
    if idx.len() < n / 3 {
        idx = (0..n).collect();
    }
    let mut period = 0.0;
    let mut offset = 0.0;
    for _ in 0..4 {
        let xs: Vec<f64> = idx.iter().map(|&i| i as f64).collect();
        let ys: Vec<f64> = idx.iter().map(|&i| beats[i]).collect();
        let (p, o) = fit_line(&xs, &ys);
        period = p;
        offset = o;
        let res: Vec<f32> = idx.iter().map(|&i| (beats[i] - (o + p * i as f64)).abs() as f32).collect();
        let mad = crate::util::median(&res).max(0.002);
        let keep: Vec<usize> = idx
            .iter()
            .zip(res.iter())
            .filter(|(_, &r)| r <= 3.0 * mad.max(0.004))
            .map(|(&i, _)| i)
            .collect();
        if keep.len() < 4 || keep.len() == idx.len() {
            break;
        }
        idx = keep;
    }
    let res: Vec<f64> = (0..n).map(|i| beats[i] - (offset + period * i as f64)).collect();
    let strong: Vec<f64> = (0..n)
        .filter(|&i| weights.get(i).copied().unwrap_or(1.0) > 0.3)
        .map(|i| res[i])
        .collect();
    let set = if strong.len() >= 4 { &strong } else { &res };
    let rms = (set.iter().map(|r| r * r).sum::<f64>() / set.len() as f64).sqrt();
    let inliers = set.iter().filter(|r| r.abs() < 0.02).count() as f32 / set.len() as f32;
    Grid { period, offset, rms, inliers }
}

pub fn fine_envelope(x: &[f32]) -> (Vec<f32>, f32) {
    let step = 22usize;
    let fr = SR / step as f32;
    let n = x.len() / step;
    let mut hp = crate::util::Biquad::highpass(SR as f64, 40.0, 0.707);
    let mut env = Vec::with_capacity(n);
    let mut acc = 0.0f32;
    let mut cnt = 0;
    let mut smooth = 0.0f32;
    for &v in x.iter() {
        let y = hp.process(v as f64) as f32;
        acc += y * y;
        cnt += 1;
        if cnt == step {
            let p = acc / step as f32;
            smooth = smooth * 0.5 + p * 0.5;
            env.push((smooth + 1e-9).log10() * 10.0);
            acc = 0.0;
            cnt = 0;
        }
    }
    let _ = n;
    (env, fr)
}

fn refine_attack(fine: &[f32], fr: f32, coarse: f64, radius: f64) -> Option<(f64, f32)> {
    let c = coarse * fr as f64;
    let a = ((c - radius * fr as f64).floor().max(1.0)) as usize;
    let b = ((c + radius * fr as f64).ceil() as usize).min(fine.len().saturating_sub(2));
    if b <= a + 2 {
        return None;
    }
    let mut best = 0.0;
    let mut bi = a;
    for i in a..=b {
        let d = fine[i + 1] - fine[i - 1];
        if d > best {
            best = d;
            bi = i;
        }
    }
    if best < 3.0 {
        return None;
    }
    let d0 = fine[bi] - fine[bi.saturating_sub(2)];
    let d1 = fine[bi + 1] - fine[bi - 1];
    let d2 = fine[(bi + 2).min(fine.len() - 1)] - fine[bi];
    let (off, _) = parabolic_peak(d0, d1, d2);
    Some(((bi as f64 + off as f64) / fr as f64, best))
}

const ODF_BIAS_FRAMES: f32 = 1.5;

pub fn analyze(odf: &[f32], fps: f32, mono: &[f32]) -> Rhythm {
    let env = onset_envelope(odf, fps);
    if env.len() < (fps * 8.0) as usize {
        return Rhythm::default();
    }
    let (cands, r) = tempo_candidates(&env, fps);
    if cands.is_empty() {
        return Rhythm::default();
    }
    let total: f32 = cands.iter().map(|c| c.1).sum::<f32>().max(1e-9);
    let mut bpm = cands[0].0;
    let tempo_confidence = (cands[0].1 / total).clamp(0.0, 1.0);
    let quick = |b: f32| {
        let p = 60.0 * fps / b;
        let periods = vec![p; env.len()];
        track_beats(&env, &periods, 100.0)
    };
    for _ in 0..2 {
        let beats = quick(bpm);
        let (on, mid, even, odd) = on_mid_strength(&env, &beats);
        if bpm * 2.0 <= MAX_BPM - 15.0 && mid >= 0.72 * on && on > 0.0 {
            bpm *= 2.0;
            continue;
        }
        if bpm / 2.0 >= MIN_BPM && even.min(odd) < 0.35 * even.max(odd) {
            bpm /= 2.0;
            continue;
        }
        break;
    }
    let period = 60.0 * fps / bpm;
    let periods = local_periods(&env, fps, period);
    let coarse = track_beats(&env, &periods, 100.0);
    let hop_s = ODF_HOP as f64 / SR as f64;
    let (fine, fr) = fine_envelope(mono);
    let mut beats = Vec::with_capacity(coarse.len());
    let mut strengths = Vec::with_capacity(coarse.len());
    let max_env = percentile(&env, 0.98).max(1e-6);
    for &b in coarse.iter() {
        let t = (b - ODF_BIAS_FRAMES) as f64 * hop_s;
        let s = (env_at(&env, b) / max_env).min(1.0);
        let refined = if s > 0.15 { refine_attack(&fine, fr, t + 0.012, 0.03) } else { None };
        match refined {
            Some((rt, _)) => {
                beats.push(rt);
                strengths.push(s);
            }
            None => {
                beats.push(t);
                strengths.push(s * 0.5);
            }
        }
    }
    for i in 1..beats.len() {
        if beats[i] <= beats[i - 1] + 0.15 {
            beats[i] = beats[i - 1] + 0.15;
        }
    }
    let grid = fit_grid(&beats, &strengths);
    let mut local = Vec::new();
    let w = 16usize;
    if beats.len() > w + 2 {
        let mut i = 0;
        while i + w < beats.len() {
            let sl = &strengths[i..i + w];
            if mean(sl) > 0.25 {
                let xs: Vec<f64> = (0..w).map(|k| k as f64).collect();
                let (p, _) = fit_line(&xs, &beats[i..i + w]);
                if p > 0.0 {
                    local.push((60.0 / p) as f32);
                }
            }
            i += 4;
        }
    }
    let (tmin, tmax) = if local.len() >= 3 {
        (percentile(&local, 0.1), percentile(&local, 0.9))
    } else {
        let b = (60.0 / grid.period.max(1e-6)) as f32;
        (b, b)
    };
    let grid_bpm = if grid.period > 0.0 { (60.0 / grid.period) as f32 } else { bpm };
    let variable = grid.rms > 0.014 || (tmax - tmin) / grid_bpm.max(1.0) > 0.015;
    let final_beats: Vec<f64> = if !variable && grid.period > 0.0 {
        let first_t = beats[0];
        let last_t = *beats.last().unwrap();
        let k0 = ((first_t - grid.offset) / grid.period).round() as i64;
        let k1 = ((last_t - grid.offset) / grid.period).round() as i64;
        (k0..=k1).map(|k| grid.offset + grid.period * k as f64).filter(|&t| t >= -0.05).collect()
    } else {
        smooth_beats(&beats, &strengths)
    };
    let salience = {
        let on: f32 = coarse.iter().map(|&b| env_at(&env, b)).sum::<f32>() / coarse.len().max(1) as f32;
        let base = mean(&env).max(1e-6);
        ((on / base - 1.0) / 2.5).clamp(0.0, 1.0)
    };
    let consistency = if variable {
        let sm = &final_beats;
        let n = sm.len().min(beats.len());
        let good = (0..n)
            .filter(|&i| strengths[i] > 0.3)
            .filter(|&i| (sm[i] - beats[i]).abs() < 0.02)
            .count() as f32;
        let tot = (0..n).filter(|&i| strengths[i] > 0.3).count().max(1) as f32;
        (good / tot) * 0.85
    } else {
        grid.inliers
    };
    let confidence = (salience * consistency).sqrt().clamp(0.0, 1.0);
    let bpm_out = if variable {
        let xs: Vec<f64> = (0..final_beats.len()).map(|i| i as f64).collect();
        let (p, _) = fit_line(&xs, &final_beats);
        if p > 0.0 {
            (60.0 / p) as f32
        } else {
            bpm
        }
    } else {
        grid_bpm
    };
    let strengths_out = final_beats
        .iter()
        .map(|&t| {
            let f = (t / hop_s) as f32 + ODF_BIAS_FRAMES;
            (env_at(&env, f) / max_env).min(1.0)
        })
        .collect();
    let _ = r;
    Rhythm {
        bpm: bpm_out,
        beats: final_beats,
        grid,
        variable,
        tempo_min: tmin,
        tempo_max: tmax,
        confidence,
        tempo_confidence,
        strengths: strengths_out,
    }
}

fn smooth_beats(beats: &[f64], strengths: &[f32]) -> Vec<f64> {
    let n = beats.len();
    let half = 3usize;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = i.saturating_sub(half);
        let b = (i + half + 1).min(n);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for k in a..b {
            let w = if k == i { 2 } else { 1 };
            let reps = if strengths[k] > 0.3 { w * 2 } else { w };
            for _ in 0..reps {
                xs.push(k as f64);
                ys.push(beats[k]);
            }
        }
        let (p, o) = fit_line(&xs, &ys);
        out.push(o + p * i as f64);
    }
    for i in 1..n {
        if out[i] <= out[i - 1] + 0.1 {
            out[i] = out[i - 1] + 0.1;
        }
    }
    out
}
