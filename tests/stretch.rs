use segue::dsp::Eq;
use segue::plan::map_eval;
use segue::stretch::{DeckControl, Pcm, SpectralDeck};

struct Ctl {
    sr: f64,
    map: Vec<(f64, f64)>,
    eq: Eq,
}

impl DeckControl for Ctl {
    fn position(&self, out_sample: f64) -> f64 {
        map_eval(&self.map, out_sample / self.sr) * self.sr
    }

    fn eq(&self, _out_sample: f64) -> Eq {
        self.eq
    }
}

const SR: f64 = 44100.0;

fn pcm_from(l: &[f32], r: &[f32]) -> Pcm {
    let mut p = Pcm::new();
    p.reserve(0, l.len(), 2);
    p.write(0, &[l, r]);
    p
}

fn render(deck: &mut SpectralDeck, pcm: &Pcm, ctl: &Ctl, start: i64, frames: usize) -> (Vec<f32>, Vec<f32>) {
    let mut l = vec![0f32; frames];
    let mut r = vec![0f32; frames];
    let mut i = 0;
    while i < frames {
        let n = 128.min(frames - i);
        let (a, b) = (&mut l[i..i + n], &mut r[i..i + n]);
        deck.render(pcm, ctl, [a, b], start + i as i64);
        i += n;
    }
    (l, r)
}

fn quantized(p: &Pcm, c: usize, i: i64) -> f32 {
    p.get(c, i)
}

fn sine(f: f64, n: usize, amp: f32) -> Vec<f32> {
    (0..n).map(|i| amp * (2.0 * std::f64::consts::PI * f * i as f64 / SR).sin() as f32).collect()
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * 0.3
        })
        .collect()
}

#[test]
fn identity_is_bit_transparent() {
    let n = (SR * 6.0) as usize;
    let l = noise(n, 1);
    let r = noise(n, 2);
    let pcm = pcm_from(&l, &r);
    let ctl = Ctl { sr: SR, map: vec![(0.0, 1.0), (1.0, 2.0)], eq: Eq::default() };
    let mut deck = SpectralDeck::new(SR as f32);
    let start = 1000;
    let (ol, or) = render(&mut deck, &pcm, &ctl, start, (SR * 3.0) as usize);
    let off = SR as i64;
    let mut err = 0.0f32;
    for i in 0..ol.len() {
        let t = start + i as i64 + off;
        err = err.max((ol[i] - quantized(&pcm, 0, t)).abs()).max((or[i] - quantized(&pcm, 1, t)).abs());
    }
    assert!(err < 2e-6, "identity error {err}");
    let ctl2 = Ctl { eq: Eq { low: 0.99995, ..Eq::default() }, ..ctl };
    let mut deck2 = SpectralDeck::new(SR as f32);
    let (ol2, _) = render(&mut deck2, &pcm, &ctl2, start, (SR * 2.0) as usize);
    let mut err2 = 0.0f32;
    for i in 0..ol2.len() {
        err2 = err2.max((ol2[i] - quantized(&pcm, 0, start + i as i64 + off)).abs());
    }
    assert!(err2 < 1e-4, "fft identity error {err2}");
}

fn onsets(x: &[f32], thresh: f32) -> Vec<usize> {
    let mut out = Vec::new();
    let mut last = 0usize;
    let mut env = 0.0f32;
    for (i, &v) in x.iter().enumerate() {
        let a = v.abs();
        env = env.max(a) * 0.999;
        if a > thresh && (out.is_empty() || i - last > 2000) {
            out.push(i);
            last = i;
        }
    }
    let _ = env;
    out
}

fn click_track(n: usize, period: usize, first: usize) -> Vec<f32> {
    let mut x = vec![0f32; n];
    let mut p = first;
    while p + 400 < n {
        for i in 0..400 {
            let e = (-(i as f32) / 60.0).exp();
            x[p + i] += 0.8 * e * (2.0 * std::f32::consts::PI * 1800.0 * i as f32 / SR as f32).sin();
        }
        p += period;
    }
    x
}

#[test]
fn stretched_clicks_land_on_mapped_times() {
    let n = (SR * 30.0) as usize;
    let period = (SR * 0.5) as usize;
    let first = (SR * 0.25) as usize;
    let x = click_track(n, period, first);
    let pcm = pcm_from(&x, &x);
    for &rate in &[0.93, 0.97, 1.04, 1.08] {
        let ctl = Ctl { sr: SR, map: vec![(0.0, 0.0), (1000.0, 1000.0 * rate)], eq: Eq::default() };
        let mut deck = SpectralDeck::new(SR as f32);
        let frames = (SR * 20.0) as usize;
        let (ol, _) = render(&mut deck, &pcm, &ctl, 0, frames);
        let found = onsets(&ol, 0.2);
        let mut errs = Vec::new();
        for &o in found.iter().skip(1) {
            let src = o as f64 * rate;
            let k = ((src - first as f64) / period as f64).round();
            let want_src = first as f64 + k * period as f64;
            let want_out = want_src / rate;
            errs.push((o as f64 - want_out) / SR * 1000.0);
        }
        let max_err = errs.iter().fold(0.0f64, |m, e| m.max(e.abs()));
        let expect = ((frames as f64 * rate - first as f64) / period as f64).floor() as usize;
        println!("rate {rate}: {} onsets, max err {max_err:.2} ms, transients {}", found.len(), deck.transients);
        assert!(found.len() + 2 >= expect, "rate {rate}: found {} expected ~{}", found.len(), expect);
        assert!(max_err < 3.0, "rate {rate}: onset error {max_err} ms");
        let peaks: Vec<f32> = found
            .iter()
            .skip(1)
            .map(|&o| ol[o.saturating_sub(50)..(o + 600).min(ol.len())].iter().fold(0.0f32, |m, v| m.max(v.abs())))
            .collect();
        let pmin = peaks.iter().cloned().fold(f32::MAX, f32::min);
        assert!(pmin > 0.45, "rate {rate}: transient peak collapsed to {pmin}");
    }
}

fn dominant_freq(x: &[f32]) -> f64 {
    let mut crossings = Vec::new();
    for i in 1..x.len() {
        if x[i - 1] <= 0.0 && x[i] > 0.0 {
            let f = x[i - 1] / (x[i - 1] - x[i]);
            crossings.push(i as f64 - 1.0 + f as f64);
        }
    }
    let n = crossings.len();
    (n - 1) as f64 / (crossings[n - 1] - crossings[0]) * SR
}

fn rms_db(x: &[f32]) -> f32 {
    let p: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    10.0 * p.max(1e-20).log10()
}

#[test]
fn pitch_and_level_preserved_with_stereo_separation() {
    let n = (SR * 20.0) as usize;
    let l = sine(440.0, n, 0.5);
    let r = sine(659.25, n, 0.4);
    let pcm = pcm_from(&l, &r);
    for &rate in &[0.92, 0.96, 1.05, 1.08] {
        let ctl = Ctl { sr: SR, map: vec![(0.0, 0.5), (1000.0, 0.5 + 1000.0 * rate)], eq: Eq::default() };
        let mut deck = SpectralDeck::new(SR as f32);
        let (ol, or) = render(&mut deck, &pcm, &ctl, 0, (SR * 12.0) as usize);
        let seg_l = &ol[(SR * 1.0) as usize..(SR * 11.0) as usize];
        let seg_r = &or[(SR * 1.0) as usize..(SR * 11.0) as usize];
        let fl = dominant_freq(seg_l);
        let fr = dominant_freq(seg_r);
        assert!((fl - 440.0).abs() < 0.5, "rate {rate}: L freq {fl}");
        assert!((fr - 659.25).abs() < 0.7, "rate {rate}: R freq {fr}");
        let block = (SR * 0.1) as usize;
        let levels: Vec<f32> = seg_l.chunks(block).map(rms_db).collect();
        let lo = levels.iter().cloned().fold(f32::MAX, f32::min);
        let hi = levels.iter().cloned().fold(f32::MIN, f32::max);
        let want = rms_db(&l[..block * 10]);
        assert!(hi - lo < 0.5, "rate {rate}: level wobble {:.2} dB", hi - lo);
        assert!((levels[5] - want).abs() < 0.5, "rate {rate}: level {} vs {}", levels[5], want);
    }
}

#[test]
fn returns_to_bit_exact_identity_after_ramp() {
    let n = (SR * 40.0) as usize;
    let x = click_track(n, (SR * 0.5) as usize, 1000);
    let bed = noise(n, 9);
    let mix: Vec<f32> = x.iter().zip(bed.iter()).map(|(a, b)| a + 0.2 * b).collect();
    let pcm = pcm_from(&mix, &mix);
    let mut map = vec![(0.0, 0.0), (4.0, 4.0 * 0.95)];
    let (te, pe) = (4.0, 3.8);
    for i in 1..=40 {
        let tau = i as f64 * 0.1;
        map.push((te + tau, pe + 0.95 * tau + 0.05 * tau * tau / 8.0));
    }
    let last = *map.last().unwrap();
    map.push((last.0 + 1.0, last.1 + 1.0));
    let ctl = Ctl { sr: SR, map, eq: Eq::default() };
    let mut deck = SpectralDeck::new(SR as f32);
    let total = (SR * 20.0) as usize;
    let mut l = vec![0f32; total];
    let mut r = vec![0f32; total];
    let mut i = 0;
    while i < total {
        let nn = 128.min(total - i);
        if i as f64 / SR > 8.2 {
            deck.want_identity = !deck.identity;
        }
        deck.render(&pcm, &ctl, [&mut l[i..i + nn], &mut r[i..i + nn]], i as i64);
        i += nn;
    }
    assert!(deck.identity, "deck never returned to identity");
    let from = (SR * 14.0) as usize;
    let mut err = 0.0f32;
    for i in from..total {
        let src = (ctl.position(i as f64)).round() as i64;
        err = err.max((l[i] - pcm.get(0, src)).abs());
    }
    assert!(err < 2e-6, "post-ramp identity error {err}");
}

#[test]
fn spectral_isolator_kills_bass_and_filters_sweep() {
    let n = (SR * 6.0) as usize;
    let lo = sine(60.0, n, 0.4);
    let hi = sine(1000.0, n, 0.4);
    let mix: Vec<f32> = lo.iter().zip(hi.iter()).map(|(a, b)| a + b).collect();
    let pcm = pcm_from(&mix, &mix);
    let ctl = Ctl { sr: SR, map: vec![(0.0, 0.0), (1.0, 1.0)], eq: Eq { low: 0.0, ..Eq::default() } };
    let mut deck = SpectralDeck::new(SR as f32);
    let (ol, _) = render(&mut deck, &pcm, &ctl, 0, (SR * 4.0) as usize);
    let seg = &ol[(SR * 1.0) as usize..(SR * 3.0) as usize];
    let corr = |f: f64| {
        let mut s = 0.0f64;
        let mut c = 0.0f64;
        for (i, &v) in seg.iter().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * f * i as f64 / SR;
            s += v as f64 * ph.sin();
            c += v as f64 * ph.cos();
        }
        2.0 * (s * s + c * c).sqrt() / seg.len() as f64
    };
    let a60 = corr(60.0);
    let a1k = corr(1000.0);
    assert!(a60 < 0.4 * 0.02, "60 Hz residual {a60}");
    assert!((a1k - 0.4).abs() < 0.02, "1 kHz level {a1k}");
    let ctl_hp = Ctl { eq: Eq { hp: 400.0, ..Eq::default() }, ..ctl };
    let mut deck = SpectralDeck::new(SR as f32);
    let (ol, _) = render(&mut deck, &pcm, &ctl_hp, 0, (SR * 4.0) as usize);
    let seg2 = &ol[(SR * 1.0) as usize..(SR * 3.0) as usize];
    let e: f32 = seg2.iter().map(|v| v * v).sum::<f32>() / seg2.len() as f32;
    assert!((e - 0.08).abs() < 0.01, "hp output power {e}");
}
