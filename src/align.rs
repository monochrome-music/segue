use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    pub offset: f64,
    pub confidence: f32,
    pub correlation: f32,
}

pub fn align(live: &[f32], reference: &[f32], expected: f64, radius: usize) -> Option<Alignment> {
    let l = live.len();
    if l < 64 || reference.len() < l {
        return None;
    }
    let max_lag = (reference.len() - l) as i64;
    let lo = ((expected.floor() as i64) - radius as i64).clamp(0, max_lag);
    let hi = ((expected.ceil() as i64) + radius as i64).clamp(0, max_lag);
    if hi < lo {
        return None;
    }
    let span = (hi - lo) as usize + 1;
    let seg = emphasize(&reference[lo as usize..lo as usize + span - 1 + l]);
    let live = emphasize(live);
    let live = &live[..];
    let live_energy: f64 = live.iter().map(|&v| v as f64 * v as f64).sum();
    if live_energy < 1e-9 * l as f64 {
        return None;
    }
    let size = (seg.len() + l).next_power_of_two();
    let mut planner = RealFftPlanner::<f32>::new();
    let fwd = planner.plan_fft_forward(size);
    let inv = planner.plan_fft_inverse(size);
    let mut a = vec![0f32; size];
    a[..seg.len()].copy_from_slice(&seg);
    let mut b = vec![0f32; size];
    b[..l].copy_from_slice(live);
    let mut fa = vec![Complex32::new(0.0, 0.0); size / 2 + 1];
    let mut fb = fa.clone();
    fwd.process(&mut a, &mut fa).ok()?;
    fwd.process(&mut b, &mut fb).ok()?;
    for (x, y) in fa.iter_mut().zip(fb.iter()) {
        *x *= y.conj();
    }
    let mut xc = vec![0f32; size];
    inv.process(&mut fa, &mut xc).ok()?;
    let scale = 1.0 / size as f64;
    let mut prefix = vec![0f64; seg.len() + 1];
    for (i, &v) in seg.iter().enumerate() {
        prefix[i + 1] = prefix[i] + v as f64 * v as f64;
    }
    let mut ncc = vec![0f32; span];
    for d in 0..span {
        let e = (prefix[d + l] - prefix[d]).max(0.0);
        let denom = (e * live_energy).sqrt();
        ncc[d] = if denom > 1e-12 { (xc[d] as f64 * scale / denom) as f32 } else { 0.0 };
    }
    let (best, &peak) = ncc.iter().enumerate().max_by(|x, y| x.1.partial_cmp(y.1).unwrap_or(std::cmp::Ordering::Equal))?;
    let guard = (l / 50).clamp(24, 480);
    let mut second = 0.0f32;
    for (d, &v) in ncc.iter().enumerate() {
        if (d as i64 - best as i64).unsigned_abs() as usize > guard {
            second = second.max(v);
        }
    }
    let frac = if best > 0 && best + 1 < span {
        let (ym, y0, yp) = (ncc[best - 1], ncc[best], ncc[best + 1]);
        let den = ym - 2.0 * y0 + yp;
        if den.abs() > 1e-12 {
            (0.5 * (ym - yp) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let distinct = if peak > 0.0 { (1.0 - second.max(0.0) / peak).clamp(0.0, 1.0) } else { 0.0 };
    let confidence = (peak.clamp(0.0, 1.0) * (0.7 + 0.3 * (distinct * 10.0).min(1.0))).clamp(0.0, 1.0);
    Some(Alignment { offset: lo as f64 + best as f64 + frac as f64, confidence, correlation: peak })
}

fn emphasize(x: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    let (mut p1, mut p2) = (x.first().copied().unwrap_or(0.0), 0.0f32);
    let mut first = true;
    for &v in x {
        let d1 = v - 0.97 * p1;
        p1 = v;
        let d2 = if first { 0.0 } else { d1 - 0.97 * p2 };
        p2 = d1;
        first = false;
        out.push(d2);
    }
    out
}

pub fn residual_db(a: &[f32], b: &[f32]) -> f32 {
    let mut e = 0.0f64;
    let mut r = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        e += x as f64 * x as f64;
        r += (x - y) as f64 * (x - y) as f64;
    }
    if e < 1e-12 {
        return 0.0;
    }
    (10.0 * (r / e).max(1e-12).log10()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::XorShift;

    fn music(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = XorShift(seed);
        let mut x = vec![0f32; n];
        let mut lp = 0.0f32;
        for (i, v) in x.iter_mut().enumerate() {
            lp = 0.9 * lp + 0.1 * (rng.next_f32() * 2.0 - 1.0);
            let t = i as f32 / 44100.0;
            let kick = if (t * 2.0).fract() < 0.05 { (t * 2.0).fract().mul_add(-20.0, 1.0) * (t * 330.0).sin() } else { 0.0 };
            *v = 0.4 * lp + 0.3 * (t * 220.0 * std::f32::consts::TAU).sin() + 0.5 * kick;
        }
        x
    }

    #[test]
    fn finds_integer_and_fractional_offsets() {
        let r = music(44100 * 6, 3);
        let true_off = 77_777usize;
        let live: Vec<f32> = r[true_off..true_off + 30000].to_vec();
        let a = align(&live, &r, 80_000.0, 20_000).unwrap();
        assert!((a.offset - true_off as f64).abs() < 0.01, "{a:?}");
        assert!(a.confidence > 0.9, "{a:?}");
        let frac: Vec<f32> = (0..30000).map(|i| 0.5 * (r[true_off + i] + r[true_off + i + 1])).collect();
        let b = align(&frac, &r, 70_000.0, 20_000).unwrap();
        assert!((b.offset - (true_off as f64 + 0.5)).abs() < 0.2, "{b:?}");
    }

    #[test]
    fn rejects_unrelated_audio() {
        let r = music(44100 * 4, 5);
        let other = music(30000, 99);
        let a = align(&other, &r, 50_000.0, 40_000).unwrap();
        assert!(a.confidence < 0.5, "{a:?}");
        assert!(residual_db(&r[1000..2000], &r[1000..2000]) < -100.0);
    }
}
