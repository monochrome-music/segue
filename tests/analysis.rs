use segue::analysis::analyze_planar;
use segue::synth::{self, Section, TrackSpec, A_MINOR_PROG, C_MAJOR_PROG};
use segue::Analysis;

fn analyze(spec: &TrackSpec) -> (Analysis, synth::Track) {
    let t = synth::render(spec);
    let a = analyze_planar(&[&t.left, &t.right], t.sr as f64);
    (a, t)
}

fn beat_errors(a: &Analysis, truth: &[f64]) -> (f64, f64, usize) {
    let mut errs = Vec::new();
    for &b in truth {
        if let Some(best) = a.beats.iter().map(|x| x - b).min_by(|p, q| p.abs().partial_cmp(&q.abs()).unwrap()) {
            errs.push(best);
        }
    }
    let mean = errs.iter().sum::<f64>() / errs.len() as f64;
    let max = errs.iter().fold(0.0f64, |m, e| m.max(e.abs()));
    let hits = errs.iter().filter(|e| e.abs() < 0.02).count();
    (mean, max, hits)
}

fn downbeat_hits(a: &Analysis, truth: &[f64]) -> f32 {
    let det: Vec<f64> = a.downbeats.iter().map(|&d| a.beats[d as usize]).collect();
    let hits = truth.iter().filter(|&&t| det.iter().any(|&d| (d - t).abs() < 0.03)).count();
    hits as f32 / truth.len() as f32
}

#[test]
fn click_tracks_tempo_beats_downbeats() {
    for &bpm in &[84.0f32, 100.0, 120.0, 128.0, 140.0, 174.0] {
        let mut spec = TrackSpec::click_track(bpm, 48);
        spec.lead_silence = 1.3;
        let (a, t) = analyze(&spec);
        let (mean, max, hits) = beat_errors(&a, &t.beats);
        let db = downbeat_hits(&a, &t.downbeats);
        println!(
            "bpm {bpm}: detected {:.3} conf {:.2} mean_err {:.4} max_err {:.4} hits {}/{} downbeats {:.2} conf {:.2} var {}",
            a.bpm,
            a.beat_confidence,
            mean,
            max,
            hits,
            t.beats.len(),
            db,
            a.downbeat_confidence,
            a.variable_tempo
        );
        assert!((a.bpm - bpm).abs() < 0.1, "bpm {bpm} detected {}", a.bpm);
        assert!(!a.variable_tempo);
        assert!(max < 0.006, "beat max err {max}");
        assert!(hits as f32 >= t.beats.len() as f32 * 0.97);
        assert!(db > 0.95, "downbeats {db}");
        assert!(a.beat_confidence > 0.6);
        assert!((a.lead_silence - 1.3).abs() < 0.02);
    }
}

#[test]
fn produced_tracks_tempo_and_grid() {
    for &(bpm, swing) in &[(124.0f32, 0.0f32), (128.0, 0.0), (96.0, 0.3), (110.0, 0.2), (138.0, 0.0), (90.0, 0.0)] {
        let mut spec = TrackSpec::simple(bpm, 40, C_MAJOR_PROG.to_vec());
        spec.swing = swing;
        spec.lead_silence = 0.4;
        let (a, t) = analyze(&spec);
        let (mean, max, hits) = beat_errors(&a, &t.beats);
        let db = downbeat_hits(&a, &t.downbeats);
        println!(
            "bpm {bpm} swing {swing}: detected {:.3} conf {:.2} mean {:.4} max {:.4} hits {}/{} db {:.2} ({:.2}) key {} var {}",
            a.bpm,
            a.beat_confidence,
            mean,
            max,
            hits,
            t.beats.len(),
            db,
            a.downbeat_confidence,
            a.key.camelot(),
            a.variable_tempo
        );
        assert!((a.bpm - bpm).abs() < 0.1, "bpm {bpm} detected {}", a.bpm);
        assert!(max < 0.012, "max err {max}");
        assert!(db > 0.9, "downbeats {db}");
        assert!(!a.variable_tempo);
    }
}

#[test]
fn tempo_change_is_detected_and_followed() {
    let mut spec = TrackSpec::simple(120.0, 48, C_MAJOR_PROG.to_vec());
    spec.tempo_jump = Some((96, 127.0));
    let (a, t) = analyze(&spec);
    let (mean, max, hits) = beat_errors(&a, &t.beats);
    println!(
        "jump: bpm {:.2} var {} range {:.1}-{:.1} mean {:.4} max {:.4} hits {}/{}",
        a.bpm,
        a.variable_tempo,
        a.tempo_min,
        a.tempo_max,
        mean,
        max,
        hits,
        t.beats.len()
    );
    assert!(a.variable_tempo);
    assert!(hits as f32 >= t.beats.len() as f32 * 0.9);
    let mut spec = TrackSpec::simple(118.0, 48, C_MAJOR_PROG.to_vec());
    spec.bpm_end = Some(126.0);
    let (a, t) = analyze(&spec);
    let (mean, max, hits) = beat_errors(&a, &t.beats);
    println!(
        "ramp: bpm {:.2} var {} range {:.1}-{:.1} mean {:.4} max {:.4} hits {}/{}",
        a.bpm,
        a.variable_tempo,
        a.tempo_min,
        a.tempo_max,
        mean,
        max,
        hits,
        t.beats.len()
    );
    assert!(a.variable_tempo);
    assert!(a.tempo_min < 120.5 && a.tempo_max > 123.5);
    assert!(hits as f32 >= t.beats.len() as f32 * 0.9);
}

#[test]
fn key_detection_on_progressions() {
    let cases: Vec<(Vec<[i32; 3]>, &str)> = vec![
        (C_MAJOR_PROG.to_vec(), "8B"),
        (synth::transpose(&C_MAJOR_PROG, 7), "9B"),
        (synth::transpose(&C_MAJOR_PROG, -3), "11B"),
        (A_MINOR_PROG.to_vec(), "8A"),
        (synth::transpose(&A_MINOR_PROG, 5), "7A"),
        (synth::transpose(&A_MINOR_PROG, -4), "4A"),
    ];
    for (prog, want) in cases {
        let mut spec = TrackSpec::simple(122.0, 24, prog);
        for s in spec.sections.iter_mut() {
            s.hats = false;
            s.snare = false;
        }
        let (a, _) = analyze(&spec);
        println!("want {want} got {} ({}) conf {:.2}", a.key.camelot(), a.key.name(), a.key.confidence);
        assert_eq!(a.key.camelot(), want);
    }
}

#[test]
fn phrase_boundaries_and_vocal_proxy() {
    let prog2 = synth::transpose(&C_MAJOR_PROG, 2);
    let mut spec = TrackSpec::simple(126.0, 8, C_MAJOR_PROG.to_vec());
    spec.sections = vec![
        Section { bars: 8, kick: true, hats: false, snare: false, bass: false, chords: vec![[60, 64, 67]], vocal: false, level: 0.8 },
        Section::full(16, C_MAJOR_PROG.to_vec()),
        Section { vocal: true, ..Section::full(16, prog2.clone()) },
        Section { bars: 8, kick: false, hats: false, snare: false, bass: false, chords: vec![[57, 60, 64], [53, 57, 60]], vocal: false, level: 0.6 },
        Section { vocal: true, ..Section::full(16, prog2) },
        Section::full(8, C_MAJOR_PROG.to_vec()),
    ];
    let (a, t) = analyze(&spec);
    let truth_bars = [8usize, 24, 40, 48, 64];
    let det_times: Vec<f64> = a.phrases.iter().map(|p| a.bar_start(p.bar as usize)).collect();
    println!("phrases {:?}", a.phrases.iter().map(|p| (p.bar, (p.strength * 100.0) as i32)).collect::<Vec<_>>());
    println!("sections {:?}", t.section_starts);
    println!("vocal {:?}", a.bar_vocal.iter().map(|v| (v * 100.0) as i32).collect::<Vec<_>>());
    println!("loud {:?}", a.bar_loudness.iter().map(|v| *v as i32).collect::<Vec<_>>());
    let mut found = 0;
    for (i, &b) in truth_bars.iter().enumerate() {
        let tt = t.section_starts[i + 1];
        let _ = b;
        if det_times.iter().any(|&d| (d - tt).abs() < 0.05) {
            found += 1;
        }
    }
    assert!(found >= 4, "found {found} of {}", truth_bars.len());
    let first_db = a.bar_start(0);
    assert!((first_db - t.downbeats[0]).abs() < 0.03);
    let bar_of = |t0: f64| a.bar_of_time(t0 + 0.05);
    let vocal_bars: Vec<usize> = (bar_of(t.section_starts[2])..bar_of(t.section_starts[3])).collect();
    let plain_bars: Vec<usize> = (bar_of(t.section_starts[1])..bar_of(t.section_starts[2])).collect();
    let v_mean = vocal_bars.iter().map(|&b| a.bar_vocal[b]).sum::<f32>() / vocal_bars.len() as f32;
    let p_mean = plain_bars.iter().map(|&b| a.bar_vocal[b]).sum::<f32>() / plain_bars.len() as f32;
    println!("vocal mean {v_mean:.3} plain mean {p_mean:.3}");
    assert!(v_mean > p_mean * 1.8 && v_mean > 0.3);
}

#[test]
fn serialization_roundtrip_and_version() {
    let spec = TrackSpec::simple(125.0, 24, C_MAJOR_PROG.to_vec());
    let (a, _) = analyze(&spec);
    let bytes = a.to_bytes();
    let b = Analysis::from_bytes(&bytes).expect("decode");
    assert_eq!(a.beats.len(), b.beats.len());
    for (x, y) in a.beats.iter().zip(b.beats.iter()) {
        assert!((x - y).abs() < 1e-4);
    }
    assert_eq!(a.downbeats, b.downbeats);
    assert_eq!(a.key, b.key);
    assert_eq!(a.phrases.len(), b.phrases.len());
    let mut bad = bytes.clone();
    bad[4] = bad[4].wrapping_add(1);
    assert!(Analysis::from_bytes(&bad).is_none());
    assert!(Analysis::from_bytes(&bytes[..bytes.len() / 2]).is_none());
    assert!(bytes.len() < 16 * 1024);
    let json = a.summary_json();
    assert!(json.contains("\"camelot\":\"8B\""));
}

#[test]
fn loudness_and_silence() {
    let mut spec = TrackSpec::simple(128.0, 16, C_MAJOR_PROG.to_vec());
    spec.lead_silence = 2.0;
    spec.tail_silence = 3.0;
    let (a, t) = analyze(&spec);
    let dur = t.left.len() as f64 / t.sr as f64;
    println!("lufs {:.2} lead {:.3} trail {:.3} dur {:.3} audible {:.3}-{:.3}", a.lufs, a.lead_silence, a.trail_silence, dur, a.audible_start, a.audible_end);
    assert!((a.lead_silence - 2.0).abs() < 0.02);
    assert!(a.trail_silence < dur - 2.8 && a.trail_silence > dur - 4.5);
    assert!(a.lufs < -5.0 && a.lufs > -30.0);
}
