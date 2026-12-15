use segue::analysis::{analyze_planar, Analysis};
use segue::plan::{self, Plan, PlanOptions, Technique};
use segue::render::*;
use segue::sim::{simulate, Live, SimConfig, SimResult};
use segue::synth::{self, Section, Track, TrackSpec, C_MAJOR_PROG};
use std::sync::OnceLock;

struct Pair {
    a: Track,
    b: Track,
    an_a: Analysis,
    an_b: Analysis,
}

fn mk(bpm: f32, seed: u64, transpose: i32) -> (Track, Analysis) {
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
}

fn pair() -> &'static Pair {
    static P: OnceLock<Pair> = OnceLock::new();
    P.get_or_init(|| {
        let (a, an_a) = mk(124.0, 1, 0);
        let (b, an_b) = mk(128.0, 2, 7);
        Pair { a, b, an_a, an_b }
    })
}

fn run(plan: &Plan, cfg: &SimConfig) -> SimResult {
    let p = pair();
    simulate([&p.a.left, &p.a.right], [&p.b.left, &p.b.right], p.a.sr, plan, cfg)
}

fn live_sample(p: &Pair, l: Live, frame: i64) -> (f32, f32) {
    let get = |t: &Track, i: i64| {
        if i < 0 || i as usize >= t.left.len() {
            (0.0, 0.0)
        } else {
            (t.left[i as usize], t.right[i as usize])
        }
    };
    match l {
        Live::A(o) => get(&p.a, o + frame),
        Live::B(o) => get(&p.b, o + frame),
        Live::Silent => (0.0, 0.0),
    }
}

fn max_click(x: &[f32], from: usize, to: usize) -> f32 {
    let mut m = 0.0f32;
    for i in from.max(2)..to.min(x.len()) {
        let d2 = x[i] - 2.0 * x[i - 1] + x[i - 2];
        m = m.max(d2.abs());
    }
    m
}

fn check_full_cycle(plan: &Plan, res: &SimResult) {
    let p = pair();
    let sr = p.a.sr as f64;
    let engaged = res.engaged_frame.expect("engine never engaged");
    let handover = res.handover_frame.expect("handover never happened");
    let idle = res.idle_frame.expect("never returned to passthrough");
    if res.handoff_frame.is_none() {
        println!("events {:?}", res.events.iter().map(|e| (e.0 as f64 / sr, e.1)).collect::<Vec<_>>());
        println!("plan {}", plan.to_json());
    }
    assert!(res.handoff_frame.is_some());
    println!(
        "{:?} engaged {:.2}s handover {:.2}s idle {:.2}s delay {:.1}ms residuals {:?} attempts {} peak {:.3}",
        plan.technique,
        engaged as f64 / sr,
        handover as f64 / sr,
        idle as f64 / sr,
        res.delay as f64 / sr * 1000.0,
        res.residuals,
        res.handoff_attempts,
        res.max_peak
    );
    assert!(res.residuals[0] < -40.0, "engage residual {:?}", res.residuals);
    assert!(*res.residuals.last().unwrap() < -40.0, "handoff residual {:?}", res.residuals);
    let src_peak = p.a.left.iter().chain(p.a.right.iter()).chain(p.b.left.iter()).chain(p.b.right.iter()).fold(0.0f32, |m, v| m.max(v.abs()));
    let active_peak = res.left[engaged as usize..res.handoff_frame.unwrap() as usize].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(active_peak <= LIMIT_CEILING + 1e-4, "limiter let {active_peak} through");
    assert!(res.max_peak <= src_peak.max(LIMIT_CEILING + 1e-4), "peak {}", res.max_peak);
    let engage_req = res.engage_frame.unwrap() as usize;
    for i in 0..engage_req {
        let (l, r) = live_sample(p, res.live_at(i as i64), i as i64);
        assert_eq!((res.left[i], res.right[i]), (l, r), "pre-engage passthrough differs at {i}");
    }
    let mut err = 0.0f32;
    for i in engage_req..(engaged as usize + (2.0 * sr) as usize) {
        let (l, _) = live_sample(p, res.live_at(i as i64), i as i64);
        err = err.max((res.left[i] - l).abs());
    }
    assert!(err < 2e-3, "engage crossfade not transparent: {err}");
    let d = res.delay as i64;
    let mut err = 0.0f32;
    for i in (idle as usize)..res.left.len() {
        let f = i as i64 - d;
        let (l, r) = live_sample(p, res.live_at(f), f);
        err = err.max((res.left[i] - l).abs()).max((res.right[i] - r).abs());
    }
    assert!(err < 1e-6, "post-handoff passthrough not exact: {err}");
    let ho = res.handoff_frame.unwrap() as usize;
    let mut err = 0.0f32;
    for i in ho..(idle as usize) {
        let f = i as i64 - d;
        let (l, _) = live_sample(p, res.live_at(f), f);
        err = err.max((res.left[i] - l).abs());
    }
    assert!(err < 2e-3, "handoff crossfade not transparent: {err}");
    let input_click = {
        let lb: Vec<f32> = (ho..idle as usize).map(|i| live_sample(p, res.live_at(i as i64 - d), i as i64 - d).0).collect();
        max_click(&lb, 0, lb.len())
    };
    let out_click = max_click(&res.left, ho, idle as usize);
    assert!(out_click <= input_click * 1.05 + 1e-3, "click at handoff {out_click} vs {input_click}");
}

#[test]
fn full_cycle_bass_swap() {
    let p = pair();
    let plan = plan::plan(&p.an_a, &p.an_b, &PlanOptions::default());
    assert!(plan.beatmatched);
    let res = run(&plan, &SimConfig::default());
    check_full_cycle(&plan, &res);
}

#[test]
fn full_cycle_every_technique() {
    let p = pair();
    for t in [Technique::FilterSweep, Technique::EchoOut, Technique::DownbeatCut, Technique::ShortBlend, Technique::Crossfade] {
        let opts = PlanOptions { allow: t.bit(), ..PlanOptions::default() };
        let plan = plan::plan(&p.an_a, &p.an_b, &opts);
        assert_eq!(plan.technique, t);
        let res = run(&plan, &SimConfig::default());
        check_full_cycle(&plan, &res);
    }
}

#[test]
fn deck_b_follows_plan_mapping_and_beats_line_up() {
    let p = pair();
    let plan = plan::plan(&p.an_a, &p.an_b, &PlanOptions::default());
    let res = run(&plan, &SimConfig::default());
    assert!(!res.b_positions.is_empty());
    let sr = p.a.sr as f64;
    let blend: Vec<f64> = p
        .a
        .beats
        .iter()
        .map(|&bt| bt - plan.a_start)
        .filter(|&t| t > plan.t_b && t < plan.a_end.min(plan.ramp_start.max(plan.t_b + 1.0)))
        .collect();
    assert!(!blend.is_empty());
    for t in blend {
        let bp = plan.b_position(t);
        let nearest = p.b.beats.iter().map(|&x| (x - bp).abs()).fold(f64::MAX, f64::min);
        assert!(nearest * 1000.0 < 3.0, "A beat at t={t:.3} maps to B {bp:.4}, {:.2} ms off-grid", nearest * 1000.0);
    }
    let _ = sr;
}

#[test]
fn pause_during_blend_freezes_and_recovers() {
    let p = pair();
    let plan = plan::plan(&p.an_a, &p.an_b, &PlanOptions::default());
    let at = plan.t_b + (plan.handover - plan.t_b) * 0.5;
    let cfg = SimConfig { pause_at: Some((at, 1.5)), ..SimConfig::default() };
    let res = run(&plan, &cfg);
    check_full_cycle(&plan, &res);
    let sr = p.a.sr as f64;
    let quiet = res.events.len();
    assert!(quiet > 0);
    let mut silent_run = 0usize;
    let mut best = 0usize;
    for &v in &res.left {
        if v == 0.0 {
            silent_run += 1;
            best = best.max(silent_run);
        } else {
            silent_run = 0;
        }
    }
    assert!(best as f64 > 1.3 * sr, "pause did not silence output ({best} samples)");
}

#[test]
fn abort_returns_to_live_quickly() {
    let p = pair();
    let plan = plan::plan(&p.an_a, &p.an_b, &PlanOptions::default());
    let cfg = SimConfig { abort_at: Some(plan.t_b + 2.0), ..SimConfig::default() };
    let res = run(&plan, &cfg);
    let idle = res.idle_frame.expect("abort never reached idle");
    let ab = res.events.iter().find(|e| e.1 & EV_ABORTED != 0).expect("no abort event").0;
    let sr = p.a.sr as f64;
    assert!(((idle - ab) as f64) < 0.03 * sr);
    for i in (idle as usize)..res.left.len() {
        let (l, _) = live_sample(p, res.live_at(i as i64), i as i64);
        assert_eq!(res.left[i], l);
    }
}

#[test]
fn engine_rejects_misaligned_engage() {
    let p = pair();
    let plan = plan::plan(&p.an_a, &p.an_b, &PlanOptions::default());
    let sr = p.a.sr;
    let mut eng = Engine::new(sr);
    assert!(eng.load_plan(plan.clone()));
    for (deck, t, need) in [(0usize, &p.a, plan.a_need), (1, &p.b, plan.b_need)] {
        let s = (need.0 * sr as f64).floor().max(0.0) as usize;
        let e = ((need.1 * sr as f64).ceil() as usize).min(t.left.len());
        assert!(eng.deck_reserve(deck, s as i64, e - s, 2));
        eng.deck_write(deck, 0, &[&t.left[s..e], &t.right[s..e]]);
    }
    assert!(eng.ready());
    let a_off = ((plan.a_start - 6.0) * sr as f64) as i64;
    let mut frame = 0i64;
    let mut engaged = false;
    let mut failed = false;
    while frame < (sr as i64) * 3 {
        for i in 0..MAX_BLOCK {
            let idx = (a_off + frame + i as i64) as usize;
            eng.io[0][i] = p.a.left[idx];
            eng.io[1][i] = p.a.right[idx];
        }
        eng.process(MAX_BLOCK, frame);
        frame += MAX_BLOCK as i64;
        if frame == 128 * 40 {
            assert!(eng.engage(frame - 128, (a_off + frame - 128) as f64 + 0.04 * sr as f64));
        }
        let ev = eng.take_events();
        engaged |= ev & EV_ENGAGED != 0;
        failed |= ev & EV_ENGAGE_FAILED != 0;
    }
    assert!(failed && !engaged);
    assert_eq!(eng.mode(), MODE_IDLE);
}
