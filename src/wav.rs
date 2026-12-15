use std::io::{Error, ErrorKind, Read, Result, Write};
use std::path::Path;

pub struct Wav {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

impl Wav {
    pub fn frames(&self) -> usize {
        self.channels.first().map(|c| c.len()).unwrap_or(0)
    }

    pub fn stereo(&self) -> (Vec<f32>, Vec<f32>) {
        let l = self.channels.first().cloned().unwrap_or_default();
        let r = self.channels.get(1).cloned().unwrap_or_else(|| l.clone());
        (l, r)
    }
}

fn bad(msg: &str) -> Error {
    Error::new(ErrorKind::InvalidData, msg.to_string())
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

pub fn parse(bytes: &[u8]) -> Result<Wav> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(bad("not a RIFF/WAVE file"));
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32_at(bytes, pos + 4) as usize;
        let body_start = pos + 8;
        let body_end = (body_start + size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(bad("short fmt chunk"));
            }
            let mut tag = u16_at(body, 0);
            if tag == 0xfffe && body.len() >= 26 {
                tag = u16_at(body, 24);
            }
            fmt = Some((tag, u16_at(body, 2), u32_at(body, 4), u16_at(body, 14)));
        } else if id == b"data" {
            data = Some(body);
        }
        pos = body_start + size + (size & 1);
    }
    let (tag, ch, sr, bits) = fmt.ok_or_else(|| bad("missing fmt chunk"))?;
    let data = data.ok_or_else(|| bad("missing data chunk"))?;
    let ch = ch.max(1) as usize;
    let bps = (bits as usize).div_ceil(8);
    if bps == 0 {
        return Err(bad("invalid bit depth"));
    }
    let frames = data.len() / (bps * ch);
    let mut channels = vec![Vec::with_capacity(frames); ch];
    for f in 0..frames {
        for (c, out) in channels.iter_mut().enumerate() {
            let i = (f * ch + c) * bps;
            let s = &data[i..i + bps];
            let v = match (tag, bps) {
                (1, 1) => (s[0] as f32 - 128.0) / 128.0,
                (1, 2) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 3) => ((i32::from_le_bytes([0, s[0], s[1], s[2]])) >> 8) as f32 / 8_388_608.0,
                (1, 4) => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
                (3, 4) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 8) => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32,
                _ => return Err(bad("unsupported sample format")),
            };
            out.push(v);
        }
    }
    Ok(Wav { sample_rate: sr, channels })
}

pub fn read(path: &Path) -> Result<Wav> {
    let mut f = std::fs::File::open(path)?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)?;
    parse(&bytes)
}

pub fn encode(sample_rate: u32, channels: &[&[f32]], float: bool) -> Vec<u8> {
    let ch = channels.len().max(1);
    let frames = channels.first().map(|c| c.len()).unwrap_or(0);
    let bps = if float { 4 } else { 2 };
    let data_len = frames * ch * bps;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(if float { 3u16 } else { 1u16 }).to_le_bytes());
    out.extend_from_slice(&(ch as u16).to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * (ch * bps) as u32).to_le_bytes());
    out.extend_from_slice(&((ch * bps) as u16).to_le_bytes());
    out.extend_from_slice(&((bps * 8) as u16).to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for f in 0..frames {
        for c in channels.iter() {
            let v = c[f];
            if float {
                out.extend_from_slice(&v.to_le_bytes());
            } else {
                let s = (v * 32767.0).round().clamp(-32768.0, 32767.0) as i16;
                out.extend_from_slice(&s.to_le_bytes());
            }
        }
    }
    out
}

pub fn write(path: &Path, sample_rate: u32, channels: &[&[f32]], float: bool) -> Result<()> {
    let mut f = std::fs::File::create(path)?;
    f.write_all(&encode(sample_rate, channels, float))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_pcm16_and_float() {
        let l: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.01).sin() * 0.7).collect();
        let r: Vec<f32> = l.iter().map(|v| -v).collect();
        let w = parse(&encode(48000, &[&l, &r], true)).unwrap();
        assert_eq!(w.sample_rate, 48000);
        assert_eq!(w.channels[1], r);
        let w16 = parse(&encode(44100, &[&l], false)).unwrap();
        assert_eq!(w16.channels.len(), 1);
        assert!(w16.channels[0].iter().zip(l.iter()).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}
