use segue::analysis::{analyze_planar, Analysis};
use segue::key::Key;
use segue::plan::{self, Plan, PlanOptions, Technique, LANE_GAIN, LANE_LOW, MAX_STRETCH};
use segue::structure::PhraseBoundary;
use segue::synth::{self, Section, TrackSpec, C_MAJOR_PROG};

struct Spec {
    bpm: f64,
    bars: usize,
    key: Key,
    loud: Box<dyn Fn(usize) -> f32>,
    vocal: Box<dyn Fn(usize) -> f32>,
    phrase_every: usize,
    conf: f32,
    lufs: f32,
}

fn key(pc: u8, minor: bool) -> Key {
    Key { pc, minor, confidence: 0.9 }
}

fn spec(bpm: f64, bars: usize, k: Key) -> Spec {
    Spec {
        bpm,
        bars,
        key: k,
        loud: Box::new(|_| -8.0),
        vocal: Box::new(|_| 0.0),
        phrase_every: 16,
        conf: 0.95,
        lufs: -8.0,
    }
}

fn fake(s: &Spec) -> Analysis {
    let p = 60.0 / s.bpm;
    let offset = 0.35;
    let nb = s.bars * 4;
    let beats: Vec<f64> = (0..nb).map(|i| offset + i as f64 * p).collect();
    let downbeats: Vec<u32> = (0..s.bars).map(|b| (b * 4) as u32).collect();
    let phrases: Vec<PhraseBoundary> = (0..s.bars)
        .step_by(s.phrase_every)
        .map(|b| PhraseBoundary { bar: b as u16, strength: if b == 0 { 1.0 } else { 0.8 } })
        .collect();
    let duration = offset + nb as f64 * p + 1.5;
    Analysis {
        version: segue::ANALYSIS_VERSION,
        duration,
        bpm: s.bpm as f32,
        beat_confidence: s.conf,
        tempo_confidence: s.conf,
        variable_tempo: false,
        tempo_min: s.bpm as f32,
        tempo_max: s.bpm as f32,
        grid_period: p,
        grid_offset: offset,
        grid_rms: 0.001,
        beat_strength: vec![1.0; nb],
        beats,
        downbeats,
        downbeat_confidence: s.conf,
        phrases,
        phrase_confidence: 0.8,
        bar_loudness: (0..s.bars).map(|b| (s.loud)(b)).collect(),
        bar_vocal: (0..s.bars).map(|b| (s.vocal)(b)).collect(),
        bar_bass: vec![0.8; s.bars],
        bar_novelty: vec![0.0; s.bars],
        key: s.key,
        key_start: s.key,
        key_end: s.key,
        lufs: s.lufs,
        peak: 0.9,
        lead_silence: 0.0,
        trail_silence: duration - 1.0,
        audible_start: 0.0,
        audible_end: duration - 1.2,
    }
}

fn dj_track(bpm: f64, k: Key) -> Analysis {
    let mut s = spec(bpm, 96, k);
    s.loud = Box::new(|b| if b < 16 || b >= 80 { -12.0 } else { -8.0 });
    s.vocal = Box::new(|b| if (24..40).contains(&b) || (56..72).contains(&b) { 0.8 } else { 0.0 });
    fake(&s)
}

fn check_invariants(a: &Analysis, b: &Analysis, p: &Plan) {
    for w in p.mapping.windows(2) {
        assert!(w[1].0 > w[0].0, "mapping time not increasing");
        let r = (w[1].1 - w[0].1) / (w[1].0 - w[0].0);
        assert!((r - 1.0).abs() <= MAX_STRETCH + 1e-9, "rate {r} exceeds stretch limit");
    }
    assert!((p.b_rate(p.duration + 1.0) - 1.0).abs() < 1e-9);
    assert!(p.a_start >= 0.0 && p.a_end <= a.duration + 1e-6);
    assert!(p.handover > 0.0 && p.handover < p.duration);
    let a_gain_end = p.decks[0].value(LANE_GAIN, (p.a_end - p.a_start) as f32 + 0.05);
    assert!(a_gain_end < 1e-3, "A must be silent after a_end, got {a_gain_end}");
    let b_gain_end = p.decks[1].value(LANE_GAIN, p.duration as f32);
    assert!((b_gain_end - 1.0).abs() < 1e-4, "B gain must end at unity, got {b_gain_end}");
    assert!(p.b_position(p.duration) < b.duration);
    assert!(p.a_need.0 <= p.a_start && p.a_need.1 >= p.a_end - 1e-6);
    assert!(p.b_need.0 <= p.b_start.max(0.0) && p.b_need.1 >= p.b_position(p.duration));
    let back = Plan::from_bytes(&p.to_bytes()).expect("roundtrip");
    assert_eq!(&back, p);
}

fn assert_beats_locked(a: &Analysis, b: &Analysis, p: &Plan) {
    let t_end = p.a_end - p.a_start;
    let ja = a.beat_index_at(p.a_start + 1e-6);
    let kb = b.beat_position(p.b_position(0.0));
    let mut n = 0;
    let mut i = 0;
    while ja + i < a.beats.len() {
        let ta = a.beats[ja + i] - p.a_start;
        if ta > t_end + 1e-6 {
            break;
        }
        let pb = p.b_position(ta);
        let want = b.beat_time(kb + i as f64 * p.beat_multiplier as f64);
        assert!((pb - want).abs() < 5e-4, "beat {i}: B at {pb:.5} expected {want:.5}");
        n += 1;
        i += 1;
    }
    assert!(n >= 8, "only {n} locked beats");
}

#[test]
fn compatible_tracks_get_long_beatmatched_bass_swap() {
    let a = dj_track(124.0, key(0, false));
    let b = dj_track(128.0, key(7, false));
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert_eq!(p.technique, Technique::BassSwapBlend);
    assert!(p.beatmatched);
    assert!(p.bars >= 16, "bars {}", p.bars);
    assert!((p.tempo_ratio - 124.0 / 128.0).abs() < 1e-4, "ratio {}", p.tempo_ratio);
    assert_eq!(a.bar_of_time(p.a_start + 1e-6) % 16, 0, "A entry must sit on a phrase");
    assert_eq!(b.bar_of_time(p.b_start + 1e-6), 0);
    assert!(p.parts.vocal_clash < 0.05);
    assert_beats_locked(&a, &b, &p);
    check_invariants(&a, &b, &p);
    let swap = p.handover as f32;
    assert!(p.decks[1].value(LANE_LOW, swap - 0.3) < 0.01);
    assert!(p.decks[1].value(LANE_LOW, swap + 0.3) > 0.99);
    assert!(p.decks[0].value(LANE_LOW, swap + 0.3) < 0.01);
    assert!(p.ramp_end > p.ramp_start && p.ramp_start >= p.a_end - p.a_start - 1e-6);
    let r_mid = p.b_rate((p.a_end - p.a_start) * 0.5);
    assert!((r_mid - 124.0 / 128.0).abs() < 1e-4);
}

#[test]
fn half_and_double_time_pairs_beatmatch() {
    let a = dj_track(87.0, key(9, true));
    let b = dj_track(174.0, key(9, true));
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert!(p.beatmatched);
    assert_eq!(p.beat_multiplier, 2.0);
    assert!((p.tempo_ratio - 1.0).abs() < 1e-3);
    assert_beats_locked(&a, &b, &p);
    check_invariants(&a, &b, &p);
    let p2 = plan::plan(&b, &a, &PlanOptions::default());
    assert!(p2.beatmatched);
    assert_eq!(p2.beat_multiplier, 0.5);
    check_invariants(&b, &a, &p2);
}

#[test]
fn distant_tempos_never_stretch() {
    let a = dj_track(100.0, key(0, false));
    let b = dj_track(128.0, key(0, false));
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert!(!p.beatmatched);
    assert!(matches!(p.technique, Technique::EchoOut | Technique::Crossfade));
    assert!((p.tempo_ratio - 1.0).abs() < 1e-9);
    for t in 0..40 {
        assert!((p.b_rate(t as f64 * 0.5) - 1.0).abs() < 1e-9);
    }
    check_invariants(&a, &b, &p);
    let a2 = dj_track(120.0, key(0, false));
    let b2 = dj_track(131.5, key(0, false));
    let p2 = plan::plan(&a2, &b2, &PlanOptions::default());
    assert!(!p2.beatmatched, "9.6% apart must not be beatmatched");
    let b3 = dj_track(129.0, key(0, false));
    let p3 = plan::plan(&a2, &b3, &PlanOptions::default());
    assert!(p3.beatmatched, "7.5% apart may be beatmatched");
    check_invariants(&a2, &b3, &p3);
}

#[test]
fn key_clash_prefers_short_blend() {
    let a = dj_track(126.0, key(0, false));
    let b = dj_track(126.0, key(6, false));
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert_eq!(p.technique, Technique::ShortBlend);
    assert!(p.bars <= 4);
    assert!(p.key_compat < 0.4);
    check_invariants(&a, &b, &p);
}

#[test]
fn unreliable_grid_falls_back_to_crossfade() {
    let a = dj_track(124.0, key(0, false));
    let mut s = spec(124.0, 96, key(0, false));
    s.conf = 0.1;
    let b = fake(&s);
    let opts = PlanOptions { crossfade_seconds: 8.0, ..Default::default() };
    let p = plan::plan(&a, &b, &opts);
    println!("{}", p.to_json());
    assert!(p.technique == Technique::Crossfade || (p.technique == Technique::EchoOut && !p.beatmatched));
    let mut sa = spec(124.0, 96, key(0, false));
    sa.conf = 0.1;
    let a2 = fake(&sa);
    let p2 = plan::plan(&a2, &b, &opts);
    assert_eq!(p2.technique, Technique::Crossfade);
    assert!(((p2.a_end - p2.a_start) - 8.0).abs() < 1e-6);
    assert!((p2.a_end - a2.audible_end).abs() < 1e-6);
    assert!((p2.b_start - b.audible_start).abs() < 1e-6);
    check_invariants(&a2, &b, &p2);
    let empty = Analysis { duration: 30.0, audible_end: 29.0, ..Default::default() };
    let p3 = plan::plan(&empty, &empty, &opts);
    assert_eq!(p3.technique, Technique::Crossfade);
}

#[test]
fn vocals_are_not_stacked() {
    let mut sa = spec(124.0, 96, key(0, false));
    sa.loud = Box::new(|b| if b >= 80 { -10.0 } else { -8.0 });
    sa.vocal = Box::new(|b| if b >= 64 { 0.9 } else { 0.0 });
    let a = fake(&sa);
    let mut sb = spec(124.0, 96, key(7, false));
    sb.vocal = Box::new(|b| if b < 16 { 0.9 } else { 0.0 });
    let b = fake(&sb);
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert!(p.parts.vocal_clash < 0.25, "clash {}", p.parts.vocal_clash);
    check_invariants(&a, &b, &p);
}

#[test]
fn respects_earliest_start_and_matches_loudness() {
    let a = dj_track(124.0, key(0, false));
    let mut bs = spec(124.0, 96, key(0, false));
    bs.lufs = -15.0;
    bs.loud = Box::new(|b| if b < 16 { -19.0 } else { -15.0 });
    let b = fake(&bs);
    let opts = PlanOptions { a_earliest: a.duration - 20.0, ..Default::default() };
    let p = plan::plan(&a, &b, &opts);
    println!("{}", p.to_json());
    assert!(p.a_start >= opts.a_earliest - 1e-9);
    assert!((p.b_match_db - 6.0).abs() < 1e-6);
    let g_mid = p.decks[1].value(LANE_GAIN, p.handover as f32);
    assert!(g_mid > 1.5, "matched gain {g_mid}");
    check_invariants(&a, &b, &p);
    let opts_rg = PlanOptions { a_gain_db: -2.0, b_gain_db: 5.0, ..Default::default() };
    let p2 = plan::plan(&a, &b, &opts_rg);
    assert!(p2.b_match_db.abs() < 1e-6);
}

#[test]
fn allow_mask_forces_techniques() {
    let a = dj_track(124.0, key(0, false));
    let b = dj_track(126.0, key(0, false));
    for t in Technique::ALL {
        let opts = PlanOptions { allow: t.bit(), ..Default::default() };
        let p = plan::plan(&a, &b, &opts);
        assert_eq!(p.technique, t, "forced {:?}", t);
        check_invariants(&a, &b, &p);
        if t == Technique::EchoOut {
            assert!(p.echo_delay > 0.0 && p.echo_feedback > 0.0);
        }
        if t == Technique::DownbeatCut {
            let cut = p.a_end - p.a_start;
            assert!((p.b_position(cut) - b.bar_start(b.bar_of_time(p.b_start + 1e-6))).abs() < 2.0);
            let bp = p.b_position(cut);
            let nearest = b.beats.iter().map(|x| (x - bp).abs()).fold(f64::MAX, f64::min);
            assert!(nearest < 1e-3, "B must enter on a beat");
        }
    }
}

#[test]
fn synthesized_tracks_plan_end_to_end() {
    let mk = |bpm: f32, seed: u64, transpose: i32| {
        let prog = synth::transpose(&C_MAJOR_PROG, transpose);
        let mut s = TrackSpec::simple(bpm, 8, prog.clone());
        s.seed = seed;
        s.sections = vec![
            Section { bars: 16, kick: true, hats: true, snare: false, bass: false, chords: prog.clone(), vocal: false, level: 0.6 },
            Section::full(16, prog.clone()),
            Section { vocal: true, ..Section::full(16, prog.clone()) },
            Section::full(16, prog.clone()),
            Section { bars: 16, kick: true, hats: true, snare: false, bass: false, chords: prog.clone(), vocal: false, level: 0.6 },
        ];
        let t = synth::render(&s);
        let an = analyze_planar(&[&t.left, &t.right], t.sr as f64);
        (t, an)
    };
    let (_ta, a) = mk(124.0, 1, 0);
    let (tb, b) = mk(128.0, 2, 7);
    let p = plan::plan(&a, &b, &PlanOptions::default());
    println!("{}", p.to_json());
    assert!(p.beatmatched);
    assert!(matches!(p.technique, Technique::BassSwapBlend | Technique::FilterSweep));
    assert!((p.tempo_ratio - 124.0 / 128.0).abs() < 2e-3);
    let first_db = tb.downbeats[0];
    let rel = (p.b_start - first_db).rem_euclid(60.0 / 128.0 * 4.0);
    let rel = rel.min(60.0 / 128.0 * 4.0 - rel);
    assert!(rel < 0.02, "B entry {} not on a bar line (rel {rel})", p.b_start);
    check_invariants(&a, &b, &p);
}
