use crate::util::pearson;

const MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
const NAMES: [&str; 12] = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Key {
    pub pc: u8,
    pub minor: bool,
    pub confidence: f32,
}

impl Key {
    pub fn camelot_number(&self) -> u8 {
        let major_pc = if self.minor { (self.pc + 3) % 12 } else { self.pc };
        ((major_pc as u32 * 7 % 12 + 7) % 12 + 1) as u8
    }

    pub fn camelot(&self) -> String {
        format!("{}{}", self.camelot_number(), if self.minor { "A" } else { "B" })
    }

    pub fn name(&self) -> String {
        format!("{}{}", NAMES[self.pc as usize % 12], if self.minor { "m" } else { "" })
    }

    pub fn index(&self) -> u8 {
        self.pc + if self.minor { 12 } else { 0 }
    }

    pub fn from_index(i: u8, confidence: f32) -> Key {
        Key { pc: i % 12, minor: i >= 12, confidence }
    }
}

pub fn compatibility(a: &Key, b: &Key) -> f32 {
    let na = a.camelot_number() as i32;
    let nb = b.camelot_number() as i32;
    let d = ((na - nb).rem_euclid(12)).min((nb - na).rem_euclid(12));
    let up = (nb - na).rem_euclid(12);
    let same_mode = a.minor == b.minor;
    let base = match (d, same_mode) {
        (0, true) => 1.0,
        (0, false) => 0.9,
        (1, true) => 0.88,
        (1, false) => 0.6,
        (2, true) => 0.55,
        _ => {
            if same_mode && (up == 7 || up == 2) {
                0.45
            } else if same_mode && up == 5 {
                0.3
            } else {
                0.1
            }
        }
    };
    let conf = (a.confidence.min(b.confidence)).clamp(0.0, 1.0);
    let neutral = 0.6;
    neutral + (base - neutral) * (0.35 + 0.65 * conf)
}

pub fn fold_chroma(chroma36: &[[f32; 36]], weights: &[f32]) -> [f32; 12] {
    let mut acc36 = [0f32; 36];
    for (c, &w) in chroma36.iter().zip(weights.iter()) {
        let s: f32 = c.iter().sum();
        if s <= 1e-9 {
            continue;
        }
        for i in 0..36 {
            acc36[i] += c[i] / s * w;
        }
    }
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for i in 0..36 {
        let ang = (i % 3) as f32 * std::f32::consts::TAU / 3.0;
        sx += acc36[i] * ang.cos();
        sy += acc36[i] * ang.sin();
    }
    let shift = sy.atan2(sx) / std::f32::consts::TAU * 3.0;
    let mut out = [0f32; 12];
    for i in 0..36 {
        let pos = (i as f32 - shift) / 3.0;
        let base = pos.floor();
        let fr = pos - base;
        let k0 = (base as i32).rem_euclid(12) as usize;
        let k1 = (k0 + 1) % 12;
        out[k0] += acc36[i] * (1.0 - fr);
        out[k1] += acc36[i] * fr;
    }
    out
}

pub fn detect(chroma12: &[f32; 12]) -> Key {
    let total: f32 = chroma12.iter().sum();
    if total <= 1e-9 {
        return Key::default();
    }
    let mut scores = [0f32; 24];
    for k in 0..24 {
        let prof = if k < 12 { &MAJOR } else { &MINOR };
        let root = k % 12;
        let rotated: Vec<f32> = (0..12).map(|i| prof[(i + 12 - root) % 12]).collect();
        scores[k] = pearson(chroma12, &rotated);
    }
    let mut best = 0;
    for k in 1..24 {
        if scores[k] > scores[best] {
            best = k;
        }
    }
    let bk = Key::from_index(best as u8, 0.0);
    let mut second = f32::MIN;
    for k in 0..24 {
        if k == best {
            continue;
        }
        if Key::from_index(k as u8, 0.0).camelot_number() == bk.camelot_number() {
            continue;
        }
        second = second.max(scores[k]);
    }
    let r1 = scores[best];
    let conf = (((r1 - second) * 4.0).clamp(0.0, 1.0) * r1.clamp(0.0, 1.0)).sqrt();
    Key { pc: bk.pc, minor: bk.minor, confidence: conf }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camelot_table() {
        let cases = [
            (0, false, "8B"),
            (7, false, "9B"),
            (11, false, "1B"),
            (5, false, "7B"),
            (9, true, "8A"),
            (4, true, "9A"),
            (0, true, "5A"),
            (8, true, "1A"),
        ];
        for (pc, minor, want) in cases {
            assert_eq!(Key { pc, minor, confidence: 1.0 }.camelot(), want);
        }
    }

    #[test]
    fn compatibility_ordering() {
        let c = Key { pc: 0, minor: false, confidence: 1.0 };
        let g = Key { pc: 7, minor: false, confidence: 1.0 };
        let am = Key { pc: 9, minor: true, confidence: 1.0 };
        let fs = Key { pc: 6, minor: false, confidence: 1.0 };
        assert!(compatibility(&c, &c) > compatibility(&c, &g));
        assert!(compatibility(&c, &g) > compatibility(&c, &fs));
        assert!(compatibility(&c, &am) > compatibility(&c, &fs));
    }
}
