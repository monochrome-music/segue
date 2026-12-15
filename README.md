# segue

Beat-matched transitions between two audio tracks, in Rust.

Given two tracks, segue analyzes them (tempo, beat grid, downbeats, 8/16/32-bar phrases, key, LUFS, energy), picks a transition and cue points, and renders it through a two-deck engine with phase-vocoder time-stretching, EQ/filters, and gain automation.

`segue::render::Engine` runs realtime. `segue::sim` drives the same engine offline for batch rendering and tests.

## Techniques

The planner scores candidate `(A phrase boundary, B entry point, technique)` combinations and picks the highest score. If beat confidence is low or the tempo gap is too wide, it falls back toward a plain crossfade.

- `bass-swap`: phrase-aligned blend that swaps the low band on a downbeat so the low end doesn't stack.
- `filter-sweep`: high-passes A out while bringing B in. Used when grids line up but the tracks clash harmonically or texturally.
- `echo-out`: catches A's last beat in a feedback delay over B's intro.
- `downbeat-cut`: hard cut on a shared downbeat.
- `short-blend`: brief beat-aligned overlap for weaker grids.
- `crossfade`: equal-power crossfade, no time-stretching.

## Rust

```rust
use segue::analysis::analyze_planar;
use segue::plan::{self, PlanOptions};

let a = analyze_planar(&[&a_left, &a_right], 44_100.0);
let b = analyze_planar(&[&b_left, &b_right], 44_100.0);
let p = plan::plan(&a, &b, &PlanOptions::default());
```

See `examples/segue.rs` for offline rendering with `segue::sim`.

## CLI

```sh
cargo run --release --example segue -- analyze a.wav
cargo run --release --example segue -- plan a.wav b.wav
cargo run --release --example segue -- render a.wav b.wav out.wav [--technique filter-sweep]
cargo run --release --example segue -- demo out/
```

`demo` synthesizes test tracks and renders every technique to `out/`.

## C ABI / WebAssembly

```sh
rustup target add wasm32-unknown-unknown
sh build-wasm.sh # -> dist/segue.wasm
```

Exports a flat `segue_*` C ABI with no `wasm-bindgen` dependency. Analysis and plan outputs are opaque byte blobs with version accessors (`segue_analysis_version`, `segue_plan_version`) for cache invalidation. Max render block size is `segue_max_block()` frames.

Memory and blobs:

* `segue_alloc`, `segue_free`
* `segue_blob_ptr`, `segue_blob_len`, `segue_blob_free`

Streaming analysis:

* `segue_analyzer_new(sr, channels)`
* Fill the buffer from `segue_analyzer_input(h, frames)` with interleaved `f32` PCM and call `segue_analyzer_push`
* `segue_analyzer_finish` returns the analysis blob (`segue_analysis_json` for debugging)

Planning:

* `segue_plan(a, b, options)` returns the plan blob
* `segue_plan_json` for inspection, `segue_plan_eval(plan, lane, t)` to sample automation curves

Realtime engine (e.g. from an `AudioWorklet`):

* `segue_engine_new(sr)`
* Load deck audio with `segue_engine_deck_reserve`, `segue_engine_staging`, `segue_engine_deck_write`, then `segue_engine_load_plan`
* Per render quantum: write input to `segue_engine_io(h, ch)`, call `segue_engine_process`, read output from the same buffers
* `segue_engine_capture` + `segue_align` lock to live playback
* `segue_engine_engage`, `segue_engine_handoff`, `segue_engine_abort`, `segue_engine_status`, `segue_engine_take_events`

## Tests

```sh
cargo test --release
```

## License

Apache-2.0 or MIT.
