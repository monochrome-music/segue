use segue::analysis::{analyze_planar, Analysis};
use segue::plan::{self, Plan, PlanOptions, Technique};
use segue::resample::resample;
use segue::sim::{simulate, SimConfig};
use segue::synth::{self, Section, TrackSpec, A_MINOR_PROG, C_MAJOR_PROG};
use segue::wav;
use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::Instant;

struct Audio {
    sr: f32,
    left: Vec<f32>,
    right: Vec<f32>,
}

fn usage() -> ! {
    eprintln!(
        "usage:
  segue analyze <track.wav>
  segue plan <a.wav> <b.wav> [--technique NAME] [--earliest SECONDS]
  segue render <a.wav> <b.wav> <out.wav> [--technique NAME] [--earliest SECONDS] [--pause T,DUR] [--pre SECONDS] [--post SECONDS]
  segue demo <out-dir>

techniques: bass-swap-blend filter-sweep echo-out downbeat-cut short-blend crossfade"
    );
    exit(2)
}

fn load(path: &Path, target_sr: Option<f32>) -> Audio {
    let w = wav::read(path).unwrap_or_else(|e| {
        eprintln!("{}: {e}", path.display());
        exit(1)
    });
    let (mut l, mut r) = w.stereo();
    let mut sr = w.sample_rate as f32;
    if let Some(t) = target_sr {
        if (t - sr).abs() > 0.5 {
            l = resample(&l, sr as f64, t as f64);
            r = resample(&r, sr as f64, t as f64);
            sr = t;
        }
    }
    Audio { sr, left: l, right: r }
}

fn analyze(a: &Audio, label: &str) -> Analysis {
    let t0 = Instant::now();
    let an = analyze_planar(&[&a.left, &a.right], a.sr as f64);
    eprintln!(
        "{label}: {:.1}s analysed in {:.2}s, {:.2} bpm (conf {:.2}), key {}, {:.1} LUFS",
        a.left.len() as f64 / a.sr as f64,
        t0.elapsed().as_secs_f64(),
        an.bpm,
        an.beat_confidence,
        an.key.camelot(),
        an.lufs
    );
    an
}

struct Opts {
    technique: Option<Technique>,
    earliest: f64,
    pause: Option<(f64, f64)>,
    pre: f64,
    post: f64,
}

fn parse_opts(args: &[String]) -> Opts {
    let mut o = Opts { technique: None, earliest: 0.0, pause: None, pre: 3.0, post: 4.0 };
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--technique" => {
                o.technique = Some(Technique::from_name(&v).unwrap_or_else(|| usage()));
                i += 1;
            }
            "--earliest" => {
                o.earliest = v.parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--pause" => {
                let parts: Vec<f64> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                if parts.len() != 2 {
                    usage();
                }
                o.pause = Some((parts[0], parts[1]));
                i += 1;
            }
            "--pre" => {
                o.pre = v.parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--post" => {
                o.post = v.parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            _ => usage(),
        }
        i += 1;
    }
    o
}

fn make_plan(a: &Analysis, b: &Analysis, o: &Opts) -> Plan {
    let mut opts = PlanOptions { a_earliest: o.earliest, ..PlanOptions::default() };
    if let Some(t) = o.technique {
        opts.allow = t.bit();
    }
    let t0 = Instant::now();
    let p = plan::plan(a, b, &opts);
    eprintln!(
        "plan: {} ({} bars) score {:.3} in {:.1} ms, A out at {:.2}s, B in at {:.2}s, ratio {:.4}{}",
        p.technique.name(),
        p.bars,
        p.score,
        t0.elapsed().as_secs_f64() * 1000.0,
        p.a_start,
        p.b_start,
        p.tempo_ratio,
        if p.beatmatched { ", beatmatched" } else { "" }
    );
    p
}

fn render(a: &Audio, b: &Audio, p: &Plan, o: &Opts, out: &Path) {
    let cfg = SimConfig { pause_at: o.pause, pre_roll: o.pre, post_roll: o.post, ..SimConfig::default() };
    let t0 = Instant::now();
    let res = simulate([&a.left, &a.right], [&b.left, &b.right], a.sr, p, &cfg);
    let secs = res.left.len() as f64 / a.sr as f64;
    let elapsed = t0.elapsed().as_secs_f64();
    let sr = a.sr as f64;
    let at = |f: Option<i64>| f.map(|f| format!("{:.2}s", f as f64 / sr)).unwrap_or_else(|| "never".into());
    eprintln!(
        "render: {secs:.1}s of audio in {elapsed:.2}s ({:.0}x realtime); engaged {} handover {} handoff {} passthrough {}",
        secs / elapsed.max(1e-9),
        at(res.engaged_frame),
        at(res.handover_frame),
        at(res.handoff_frame),
        at(res.idle_frame)
    );
    eprintln!(
        "        residuals {:?} dB, final live delay {:.1} ms, peak {:.3}",
        res.residuals.iter().map(|r| (r * 10.0).round() / 10.0).collect::<Vec<_>>(),
        res.delay as f64 / sr * 1000.0,
        res.max_peak
    );
    wav::write(out, a.sr as u32, &[&res.left, &res.right], false).unwrap_or_else(|e| {
        eprintln!("{}: {e}", out.display());
        exit(1)
    });
    let json = out.with_extension("plan.json");
    let _ = std::fs::write(&json, p.to_json());
    eprintln!("wrote {} and {}", out.display(), json.display());
}

fn demo_track(bpm: f32, seed: u64, prog: Vec<[i32; 3]>) -> Audio {
    let mut s = TrackSpec::simple(bpm, 8, prog.clone());
    s.seed = seed;
    s.sr = 44100.0;
    let quiet = |bars| Section { bars, kick: true, hats: true, snare: false, bass: false, chords: prog.clone(), vocal: false, level: 0.6 };
    s.sections = vec![
        quiet(16),
        Section::full(16, prog.clone()),
        Section { vocal: true, ..Section::full(16, prog.clone()) },
        Section::full(16, prog.clone()),
        quiet(16),
    ];
    let t = synth::render(&s);
    Audio { sr: t.sr, left: t.left, right: t.right }
}

fn demo(dir: &Path) {
    let _ = std::fs::create_dir_all(dir);
    let a = demo_track(124.0, 1, C_MAJOR_PROG.to_vec());
    let b = demo_track(128.0, 2, synth::transpose(&C_MAJOR_PROG, 7));
    let c = demo_track(100.0, 3, A_MINOR_PROG.to_vec());
    for (name, x) in [("a-124bpm.wav", &a), ("b-128bpm.wav", &b), ("c-100bpm.wav", &c)] {
        let _ = wav::write(&dir.join(name), x.sr as u32, &[&x.left, &x.right], false);
    }
    let an_a = analyze(&a, "a");
    let an_b = analyze(&b, "b");
    let an_c = analyze(&c, "c");
    let base = Opts { technique: None, earliest: 0.0, pause: None, pre: 3.0, post: 4.0 };
    let p = make_plan(&an_a, &an_b, &base);
    render(&a, &b, &p, &base, &dir.join("a-to-b-auto.wav"));
    for t in Technique::ALL {
        let o = Opts { technique: Some(t), ..base };
        let p = make_plan(&an_a, &an_b, &o);
        render(&a, &b, &p, &o, &dir.join(format!("a-to-b-{}.wav", t.name())));
    }
    let p = make_plan(&an_b, &an_c, &base);
    render(&b, &c, &p, &base, &dir.join("b-to-c-auto.wav"));
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("");
    match cmd {
        "analyze" if args.len() == 2 => {
            let a = load(Path::new(&args[1]), None);
            let an = analyze(&a, "track");
            println!("{}", an.summary_json());
        }
        "plan" if args.len() >= 3 => {
            let o = parse_opts(&args[3..]);
            let a = load(Path::new(&args[1]), None);
            let b = load(Path::new(&args[2]), Some(a.sr));
            let p = make_plan(&analyze(&a, "a"), &analyze(&b, "b"), &o);
            println!("{}", p.to_json());
        }
        "render" if args.len() >= 4 => {
            let o = parse_opts(&args[4..]);
            let a = load(Path::new(&args[1]), None);
            let b = load(Path::new(&args[2]), Some(a.sr));
            let p = make_plan(&analyze(&a, "a"), &analyze(&b, "b"), &o);
            render(&a, &b, &p, &o, &PathBuf::from(&args[3]));
        }
        "demo" if args.len() == 2 => demo(Path::new(&args[1])),
        _ => usage(),
    }
}
