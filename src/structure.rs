use crate::features::{Features, ODF_HOP, SR, TIMBRE_BANDS, TON_HOP};
use crate::util::{cosine_similarity, mean, std_dev};

pub struct BeatFeatures {
    pub chroma: Vec<[f32; 12]>,
    pub timbre: Vec<[f32; TIMBRE_BANDS]>,
    pub vocal: Vec<f32>,
    pub bass: Vec<f32>,
    pub energy: Vec<f32>,
    pub kick: Vec<f32>,
    pub accent: Vec<f32>,
    pub high: Vec<f32>,
}

fn fold12(c: &[f32; 36]) -> [f32; 12] {
    let mut o = [0f32; 12];
    for i in 0..36 {
        o[((i + 1) / 3) % 12] += c[i];
    }
    o
}

fn odf_peak(x: &[f32], t: f64, before: f64, after: f64) -> f32 {
    let fps = SR as f64 / ODF_HOP as f64;
    let a = ((t - before) * fps).floor().max(0.0) as usize;
    let b = (((t + after) * fps).ceil() as usize).min(x.len().saturating_sub(1));
    if x.is_empty() || b < a {
        return 0.0;
    }
    x[a..=b].iter().cloned().fold(0.0, f32::max)
}

pub fn beat_features(f: &Features, beats: &[f64], duration: f64) -> BeatFeatures {
    let tfps = SR as f64 / TON_HOP as f64;
    let n = beats.len();
    let mut out = BeatFeatures {
        chroma: Vec::with_capacity(n),
        timbre: Vec::with_capacity(n),
        vocal: Vec::with_capacity(n),
        bass: Vec::with_capacity(n),
        energy: Vec::with_capacity(n),
        kick: Vec::with_capacity(n),
        accent: Vec::with_capacity(n),
        high: Vec::with_capacity(n),
    };
    let nt = f.chroma36.len();
    for i in 0..n {
        let t0 = beats[i];
        let t1 = if i + 1 < n { beats[i + 1] } else { (t0 + (t0 - beats[i.saturating_sub(1)]).max(0.3)).min(duration) };
        let a = ((t0 * tfps).round().max(0.0) as usize).min(nt.saturating_sub(1));
        let b = ((t1 * tfps).round() as usize).clamp(a + 1, nt.max(a + 1));
        let mut c = [0f32; 12];
        let mut tb = [0f32; TIMBRE_BANDS];
        let mut v = 0.0;
        let mut bs = 0.0;
        let mut e = 0.0;
        let mut cnt = 0.0f32;
        for k in a..b.min(nt) {
            let ck = fold12(&f.chroma36[k]);
            for j in 0..12 {
                c[j] += ck[j];
            }
            for j in 0..TIMBRE_BANDS {
                tb[j] += f.timbre[k][j];
            }
            v += f.vocal[k];
            bs += f.bass[k];
            e += f.energy[k];
            cnt += 1.0;
        }
        if cnt > 0.0 {
            for j in 0..TIMBRE_BANDS {
                tb[j] /= cnt;
            }
            v /= cnt;
            bs /= cnt;
            e /= cnt;
        }
        let s: f32 = c.iter().sum();
        if s > 1e-9 {
            for j in 0..12 {
                c[j] /= s;
            }
        }
        out.chroma.push(c);
        out.timbre.push(tb);
        out.vocal.push(v);
        out.bass.push(bs);
        out.energy.push(e);
        out.kick.push(odf_peak(&f.odf_bands[0], t0, 0.03, 0.05));
        out.accent.push(odf_peak(&f.odf, t0, 0.03, 0.05));
        out.high.push(odf_peak(&f.odf_bands[3], t0, 0.03, 0.05));
    }
    out
}

fn zscore(x: &[f32]) -> Vec<f32> {
    let m = mean(x);
    let s = std_dev(x).max(1e-9);
    x.iter().map(|v| (v - m) / s).collect()
}

pub struct Downbeats {
    pub indices: Vec<u32>,
    pub confidence: f32,
}

pub fn downbeats(bf: &BeatFeatures, strengths: &[f32]) -> Downbeats {
    let n = bf.chroma.len();
    if n < 8 {
        return Downbeats { indices: (0..n as u32).step_by(4).collect(), confidence: 0.0 };
    }
    let mut change = vec![0f32; n];
    let mut bass_change = vec![0f32; n];
    for i in 1..n {
        let prev = if i >= 2 {
            let mut p = [0f32; 12];
            for j in 0..12 {
                p[j] = bf.chroma[i - 1][j] + bf.chroma[i - 2][j];
            }
            p
        } else {
            bf.chroma[i - 1]
        };
        let next = if i + 1 < n {
            let mut p = [0f32; 12];
            for j in 0..12 {
                p[j] = bf.chroma[i][j] + bf.chroma[i + 1][j];
            }
            p
        } else {
            bf.chroma[i]
        };
        change[i] = 1.0 - cosine_similarity(&prev, &next);
        let lb = (bf.bass[i] + 1e-9).ln() - (bf.bass[i - 1] + 1e-9).ln();
        bass_change[i] = lb.max(0.0);
    }
    let zc = zscore(&change);
    let zk = zscore(&bf.kick);
    let za = zscore(&bf.accent);
    let zh = zscore(&bf.high);
    let zb = zscore(&bass_change);
    let feat: Vec<f32> = (0..n)
        .map(|i| {
            let w = 0.3 + 0.7 * strengths.get(i).copied().unwrap_or(1.0).min(1.0);
            1.0 * zc[i] + 0.55 * za[i] * w + 0.45 * zk[i] * w + 0.35 * zh[i] * w + 0.3 * zb[i]
        })
        .collect();
    let seg = 32usize;
    let nseg = n.div_ceil(seg);
    let mut scores = vec![[0f32; 4]; nseg];
    for s in 0..nseg {
        let a = (s * seg).saturating_sub(8);
        let b = ((s + 1) * seg + 8).min(n);
        for p in 0..4 {
            let mut acc = 0.0;
            let mut cnt = 0.0;
            for i in a..b {
                if i % 4 == p {
                    acc += feat[i];
                    cnt += 1.0;
                }
            }
            scores[s][p] = if cnt > 0.0 { acc / cnt } else { 0.0 };
        }
    }
    let mut global = [0f32; 4];
    for s in 0..nseg {
        for p in 0..4 {
            global[p] += scores[s][p];
        }
    }
    let spread = {
        let all: Vec<f32> = scores.iter().flat_map(|s| s.iter().cloned()).collect();
        std_dev(&all).max(0.05)
    };
    let switch_cost = 2.5 * spread;
    let mut cost = vec![[0f32; 4]; nseg];
    let mut back = vec![[0usize; 4]; nseg];
    for p in 0..4 {
        cost[0][p] = scores[0][p] + 0.15 * global[p] / nseg as f32;
    }
    for s in 1..nseg {
        for p in 0..4 {
            let mut best = f32::MIN;
            let mut bp = 0;
            for q in 0..4 {
                let v = cost[s - 1][q] - if q == p { 0.0 } else { switch_cost };
                if v > best {
                    best = v;
                    bp = q;
                }
            }
            cost[s][p] = best + scores[s][p] + 0.15 * global[p] / nseg as f32;
            back[s][p] = bp;
        }
    }
    let mut p = 0;
    for q in 1..4 {
        if cost[nseg - 1][q] > cost[nseg - 1][p] {
            p = q;
        }
    }
    let mut phases = vec![0usize; nseg];
    for s in (0..nseg).rev() {
        phases[s] = p;
        p = back[s][p];
    }
    let mut indices = Vec::new();
    let mut last: Option<usize> = None;
    for i in 0..n {
        let ph = phases[i / seg];
        if i % 4 == ph {
            if let Some(l) = last {
                if i - l < 2 {
                    continue;
                }
            }
            indices.push(i as u32);
            last = Some(i);
        }
    }
    let mut sorted = global;
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let margin = (sorted[0] - sorted[1]) / nseg as f32;
    let confidence = (margin / 0.6).clamp(0.0, 1.0);
    Downbeats { indices, confidence }
}

pub struct Bars {
    pub starts: Vec<f64>,
    pub loudness: Vec<f32>,
    pub vocal: Vec<f32>,
    pub bass: Vec<f32>,
    pub novelty: Vec<f32>,
}

pub fn bar_starts(beats: &[f64], downbeats: &[u32]) -> Vec<f64> {
    downbeats.iter().map(|&i| beats[i as usize]).collect()
}

pub fn bar_descriptors(
    bf: &BeatFeatures,
    beats: &[f64],
    downbeats: &[u32],
    sub_powers: &[f32],
    sub_seconds: f64,
    duration: f64,
) -> Bars {
    let starts = bar_starts(beats, downbeats);
    let nb = starts.len();
    let mut loudness = Vec::with_capacity(nb);
    let mut vocal = Vec::with_capacity(nb);
    let mut bass = Vec::with_capacity(nb);
    let mut feats: Vec<Vec<f32>> = Vec::with_capacity(nb);
    for k in 0..nb {
        let a = downbeats[k] as usize;
        let b = if k + 1 < nb { downbeats[k + 1] as usize } else { (a + 4).min(beats.len()) };
        let t0 = starts[k];
        let t1 = if k + 1 < nb { starts[k + 1] } else { (t0 + 4.0 * (beats.get(a + 1).copied().unwrap_or(t0 + 0.5) - t0)).min(duration) };
        loudness.push(crate::loudness::range_loudness(sub_powers, t0, t1, sub_seconds));
        let b = b.max(a + 1).min(beats.len());
        let cnt = (b - a).max(1) as f32;
        let v: f32 = bf.vocal[a..b].iter().sum::<f32>() / cnt;
        let bs: f32 = bf.bass[a..b].iter().sum::<f32>() / cnt;
        vocal.push(v);
        bass.push(bs);
        let mut c = [0f32; 12];
        let mut tb = [0f32; TIMBRE_BANDS];
        for i in a..b {
            for j in 0..12 {
                c[j] += bf.chroma[i][j];
            }
            for j in 0..TIMBRE_BANDS {
                tb[j] += bf.timbre[i][j] / cnt;
            }
        }
        let mut fv = Vec::with_capacity(12 + TIMBRE_BANDS + 2);
        let s: f32 = c.iter().sum::<f32>().max(1e-9);
        fv.extend(c.iter().map(|v| v / s));
        fv.extend(tb.iter());
        fv.push(*loudness.last().unwrap());
        fv.push(v);
        feats.push(fv);
    }
    let dims = feats.first().map(|f| f.len()).unwrap_or(0);
    for d in 0..dims {
        let col: Vec<f32> = feats.iter().map(|f| f[d]).collect();
        let m = mean(&col);
        let s = std_dev(&col).max(1e-6);
        let w = if d < 12 { 1.0 } else if d < 12 + TIMBRE_BANDS { 0.45 } else { 1.2 };
        for f in feats.iter_mut() {
            f[d] = (f[d] - m) / s * w;
        }
    }
    let novelty = checkerboard_novelty(&feats);
    let bass_max = bass.iter().cloned().fold(1e-12, f32::max);
    let bass_rel = bass.iter().map(|b| ((b / bass_max).max(1e-6).log10() * 10.0 / 30.0 + 1.0).clamp(0.0, 1.0)).collect();
    let vocal_rel = vocal.iter().map(|v| ((v - 0.06) / 0.1).clamp(0.0, 1.0)).collect();
    Bars { starts, loudness, vocal: vocal_rel, bass: bass_rel, novelty }
}

fn checkerboard_novelty(feats: &[Vec<f32>]) -> Vec<f32> {
    let n = feats.len();
    if n < 4 {
        return vec![0.0; n];
    }
    let dist = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum::<f32>().sqrt() };
    let mut ds = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n.min(i + 33) {
            ds.push(dist(&feats[i], &feats[j]));
        }
    }
    let scale = crate::util::median(&ds).max(1e-6);
    let sim = |i: usize, j: usize| -> f32 {
        let d = dist(&feats[i], &feats[j]) / scale;
        (-d * d * 0.5).exp()
    };
    let mut out = vec![0f32; n];
    for &(k, wgt) in &[(4usize, 0.6f32), (8usize, 0.4f32)] {
        let mut nov = vec![0f32; n];
        for c in 0..n {
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for a in 1..=k {
                for b in 1..=k {
                    let g = (-((a as f32 - 0.5).powi(2) + (b as f32 - 0.5).powi(2)) / (2.0 * (k as f32 * 0.5).powi(2))).exp();
                    if c >= a && c + b - 1 < n {
                        let cross = sim(c - a, c + b - 1);
                        let within_l = if c >= a.max(b) { sim(c - a, c - b) } else { 1.0 };
                        let within_r = if c + a.max(b) - 1 < n { sim(c + a - 1, c + b - 1) } else { 1.0 };
                        acc += g * (0.5 * (within_l + within_r) - cross);
                        wsum += g;
                    }
                }
            }
            nov[c] = if wsum > 0.0 { (acc / wsum).max(0.0) } else { 0.0 };
        }
        let mx = nov.iter().cloned().fold(1e-9, f32::max);
        for c in 0..n {
            out[c] += wgt * nov[c] / mx;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhraseBoundary {
    pub bar: u16,
    pub strength: f32,
}

pub fn phrases(novelty: &[f32], loudness: &[f32]) -> (Vec<PhraseBoundary>, f32) {
    let n = novelty.len();
    if n == 0 {
        return (Vec::new(), 0.0);
    }
    let mut energy_jump = vec![0f32; n];
    for b in 0..n {
        let before = if b >= 2 { 0.5 * (loudness[b - 1] + loudness[b - 2]) } else if b == 1 { loudness[0] } else { -70.0 };
        let after = if b + 1 < n { 0.5 * (loudness[b] + loudness[b + 1]) } else { loudness[b] };
        energy_jump[b] = ((after - before).abs() / 6.0).min(1.0);
    }
    let score: Vec<f32> = (0..n).map(|b| (0.75 * novelty[b] + 0.25 * energy_jump[b]).min(1.5)).collect();
    let gaps: [(usize, f32); 8] = [(8, 0.0), (16, 0.0), (32, 0.12), (4, 0.42), (12, 0.38), (24, 0.3), (2, 0.8), (6, 0.7)];
    let mut best = vec![f32::MIN; n + 1];
    let mut back = vec![usize::MAX; n + 1];
    best[0] = score[0] * 0.2;
    for b in 1..=n {
        let mut bv = f32::MIN;
        let mut bi = usize::MAX;
        for &(g, pen) in &gaps {
            if b >= g && best[b - g] > f32::MIN {
                let gain = if b < n { score[b] } else { 0.0 };
                let v = best[b - g] + gain - pen;
                if v > bv {
                    bv = v;
                    bi = b - g;
                }
            }
        }
        if b == n {
            for p in (n.saturating_sub(7))..n {
                if best[p] > f32::MIN {
                    let v = best[p] - 0.5;
                    if v > bv {
                        bv = v;
                        bi = p;
                    }
                }
            }
        }
        best[b] = bv;
        back[b] = bi;
    }
    let mut bounds = Vec::new();
    let mut b = n;
    while b != usize::MAX && b > 0 {
        let p = back[b];
        if p == usize::MAX {
            break;
        }
        if b < n {
            bounds.push(b);
        }
        b = p;
    }
    bounds.push(0);
    bounds.reverse();
    bounds.dedup();
    let mx = score.iter().cloned().fold(1e-9, f32::max);
    let list: Vec<PhraseBoundary> = bounds
        .iter()
        .map(|&b| PhraseBoundary { bar: b as u16, strength: if b == 0 { 1.0 } else { (score[b] / mx).clamp(0.0, 1.0) } })
        .collect();
    let on: f32 = list.iter().skip(1).map(|p| p.strength).sum::<f32>() / (list.len().saturating_sub(1)).max(1) as f32;
    let avg = mean(&score) / mx;
    let confidence = ((on - avg) * 2.0).clamp(0.0, 1.0);
    (list, confidence)
}

pub fn silence_bounds(mono: &[f32], sr: f32, threshold_db: f32) -> (f64, f64) {
    let thr = crate::util::db_to_lin(threshold_db);
    let win = (sr * 0.01) as usize;
    let n = mono.len();
    if n == 0 || win == 0 {
        return (0.0, 0.0);
    }
    let mut first = None;
    let mut last = None;
    let mut i = 0;
    while i + win <= n {
        let peak = mono[i..i + win].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        if peak > thr {
            if first.is_none() {
                first = Some(i);
            }
            last = Some(i + win);
        }
        i += win;
    }
    match (first, last) {
        (Some(a), Some(b)) => (a as f64 / sr as f64, b as f64 / sr as f64),
        _ => (0.0, n as f64 / sr as f64),
    }
}

pub fn audible_bounds(sub: &[f32], sub_seconds: f64, integrated: f32, rel: f32) -> (f64, f64) {
    let thr = integrated - rel;
    let short: Vec<f32> = (0..sub.len())
        .map(|i| {
            let a = i.saturating_sub(2);
            let b = (i + 3).min(sub.len());
            let p = sub[a..b].iter().map(|&x| x as f64).sum::<f64>() / (b - a) as f64;
            crate::loudness::power_to_lufs(p)
        })
        .collect();
    let first = short.iter().position(|&l| l > thr).unwrap_or(0);
    let last = short.iter().rposition(|&l| l > thr).unwrap_or(sub.len().saturating_sub(1));
    (first as f64 * sub_seconds, (last + 1) as f64 * sub_seconds)
}
