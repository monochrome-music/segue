use crate::align::align;
use crate::analysis::{Analysis, Analyzer, ANALYSIS_VERSION};
use crate::plan::{self, Plan, PlanOptions, PLAN_VERSION};
use crate::render::{Engine, MAX_BLOCK};
use std::slice;

pub struct AnalyzerHost {
    analyzer: Option<Analyzer>,
    channels: usize,
    staging: Vec<f32>,
}

pub struct EngineHost {
    engine: Engine,
    staging: Vec<f32>,
    capture: Vec<f32>,
}

unsafe fn bytes<'a>(ptr: *const u8, len: usize) -> &'a [u8] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

fn blob(v: Vec<u8>) -> *mut Vec<u8> {
    Box::into_raw(Box::new(v))
}

#[no_mangle]
pub extern "C" fn segue_alloc(len: usize) -> *mut u8 {
    let mut v = vec![0u8; len.max(1)];
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

#[no_mangle]
pub unsafe extern "C" fn segue_free(ptr: *mut u8, len: usize) {
    if !ptr.is_null() {
        drop(Vec::from_raw_parts(ptr, len.max(1), len.max(1)));
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_blob_ptr(b: *const Vec<u8>) -> *const u8 {
    if b.is_null() {
        std::ptr::null()
    } else {
        (*b).as_ptr()
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_blob_len(b: *const Vec<u8>) -> usize {
    if b.is_null() {
        0
    } else {
        (*b).len()
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_blob_free(b: *mut Vec<u8>) {
    if !b.is_null() {
        drop(Box::from_raw(b));
    }
}

#[no_mangle]
pub extern "C" fn segue_analysis_version() -> u32 {
    ANALYSIS_VERSION as u32
}

#[no_mangle]
pub extern "C" fn segue_plan_version() -> u32 {
    PLAN_VERSION as u32
}

#[no_mangle]
pub extern "C" fn segue_max_block() -> u32 {
    MAX_BLOCK as u32
}

#[no_mangle]
pub extern "C" fn segue_analyzer_new(sample_rate: f64, channels: u32) -> *mut AnalyzerHost {
    let channels = (channels as usize).clamp(1, 2);
    Box::into_raw(Box::new(AnalyzerHost { analyzer: Some(Analyzer::new(sample_rate, channels)), channels, staging: Vec::new() }))
}

#[no_mangle]
pub unsafe extern "C" fn segue_analyzer_reserve(h: *mut AnalyzerHost, seconds: f64) {
    if let Some(a) = h.as_mut().and_then(|h| h.analyzer.as_mut()) {
        a.reserve_seconds(seconds);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_analyzer_input(h: *mut AnalyzerHost, frames: u32) -> *mut f32 {
    let Some(h) = h.as_mut() else {
        return std::ptr::null_mut();
    };
    let need = frames as usize * h.channels;
    if h.staging.len() < need {
        h.staging.resize(need, 0.0);
    }
    h.staging.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn segue_analyzer_push(h: *mut AnalyzerHost, frames: u32) {
    let Some(h) = h.as_mut() else {
        return;
    };
    let n = frames as usize;
    if n * h.channels > h.staging.len() {
        return;
    }
    if let Some(a) = h.analyzer.as_mut() {
        if h.channels == 1 {
            a.push_planar(&[&h.staging[..n]]);
        } else {
            a.push_planar(&[&h.staging[..n], &h.staging[n..2 * n]]);
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_analyzer_finish(h: *mut AnalyzerHost) -> *mut Vec<u8> {
    let Some(h) = h.as_mut() else {
        return std::ptr::null_mut();
    };
    h.staging = Vec::new();
    match h.analyzer.take() {
        Some(a) => blob(a.finish().to_bytes()),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_analyzer_free(h: *mut AnalyzerHost) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_analysis_json(ptr: *const u8, len: usize) -> *mut Vec<u8> {
    match Analysis::from_bytes(bytes(ptr, len)) {
        Some(a) => blob(a.summary_json().into_bytes()),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_plan(a_ptr: *const u8, a_len: usize, b_ptr: *const u8, b_len: usize, o_ptr: *const u8, o_len: usize) -> *mut Vec<u8> {
    let (Some(a), Some(b)) = (Analysis::from_bytes(bytes(a_ptr, a_len)), Analysis::from_bytes(bytes(b_ptr, b_len))) else {
        return std::ptr::null_mut();
    };
    let opts = PlanOptions::from_bytes(bytes(o_ptr, o_len)).unwrap_or_default();
    blob(plan::plan(&a, &b, &opts).to_bytes())
}

#[no_mangle]
pub unsafe extern "C" fn segue_plan_json(ptr: *const u8, len: usize) -> *mut Vec<u8> {
    match Plan::from_bytes(bytes(ptr, len)) {
        Some(p) => blob(p.to_json().into_bytes()),
        None => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_plan_eval(ptr: *const u8, len: usize, kind: u32, t: f64) -> f64 {
    match Plan::from_bytes(bytes(ptr, len)) {
        Some(p) => match kind {
            0 => p.b_position(t),
            1 => p.live_b_position(t),
            2 => p.b_rate(t),
            3 => p.identity_time(),
            _ => f64::NAN,
        },
        None => f64::NAN,
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_align(live: *const f32, live_len: usize, reference: *const f32, ref_len: usize, expected: f64, radius: u32, out: *mut f64) -> i32 {
    if live.is_null() || reference.is_null() || out.is_null() {
        return 0;
    }
    let l = slice::from_raw_parts(live, live_len);
    let r = slice::from_raw_parts(reference, ref_len);
    match align(l, r, expected, radius as usize) {
        Some(a) => {
            let o = slice::from_raw_parts_mut(out, 3);
            o[0] = a.offset;
            o[1] = a.confidence as f64;
            o[2] = a.correlation as f64;
            1
        }
        None => 0,
    }
}

#[no_mangle]
pub extern "C" fn segue_engine_new(sample_rate: f32) -> *mut EngineHost {
    Box::into_raw(Box::new(EngineHost { engine: Engine::new(sample_rate), staging: Vec::new(), capture: Vec::new() }))
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_free(h: *mut EngineHost) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_io(h: *mut EngineHost, index: u32) -> *mut f32 {
    match h.as_mut() {
        Some(h) if (index as usize) < 4 => h.engine.io[index as usize].as_mut_ptr(),
        _ => std::ptr::null_mut(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_process(h: *mut EngineHost, frames: u32, frame_index: f64) {
    if let Some(h) = h.as_mut() {
        h.engine.process(frames as usize, frame_index as i64);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_status(h: *mut EngineHost) -> *const f64 {
    match h.as_ref() {
        Some(h) => h.engine.status.as_ptr(),
        None => std::ptr::null(),
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_take_events(h: *mut EngineHost) -> u32 {
    h.as_mut().map(|h| h.engine.take_events()).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_set_passthrough_gain(h: *mut EngineHost, g: f32) {
    if let Some(h) = h.as_mut() {
        h.engine.set_passthrough_gain(g);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_set_deck_gain(h: *mut EngineHost, deck: u32, g: f32) {
    if let Some(h) = h.as_mut() {
        h.engine.set_deck_gain(deck as usize, g);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_load_plan(h: *mut EngineHost, ptr: *const u8, len: usize) -> i32 {
    let Some(h) = h.as_mut() else {
        return 0;
    };
    match Plan::from_bytes(bytes(ptr, len)) {
        Some(p) => h.engine.load_plan(p) as i32,
        None => 0,
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_clear_plan(h: *mut EngineHost) {
    if let Some(h) = h.as_mut() {
        h.engine.clear_plan();
        h.staging = Vec::new();
        h.capture = Vec::new();
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_deck_reserve(h: *mut EngineHost, deck: u32, start: f64, frames: u32, channels: u32) -> i32 {
    h.as_mut().map(|h| h.engine.deck_reserve(deck as usize, start as i64, frames as usize, channels as usize) as i32).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_staging(h: *mut EngineHost, frames: u32) -> *mut f32 {
    let Some(h) = h.as_mut() else {
        return std::ptr::null_mut();
    };
    let need = frames as usize * 2;
    if h.staging.len() < need {
        h.staging.resize(need, 0.0);
    }
    h.staging.as_mut_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_deck_write(h: *mut EngineHost, deck: u32, offset: u32, frames: u32, channels: u32) {
    let Some(h) = h.as_mut() else {
        return;
    };
    let n = frames as usize;
    if n * 2 > h.staging.len() {
        return;
    }
    let (l, r) = h.staging.split_at(n);
    if channels >= 2 {
        h.engine.deck_write(deck as usize, offset as usize, &[l, &r[..n]]);
    } else {
        h.engine.deck_write(deck as usize, offset as usize, &[l]);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_ready(h: *mut EngineHost) -> i32 {
    h.as_ref().map(|h| h.engine.ready() as i32).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_capture(h: *mut EngineHost, from_frame: f64, len: u32) -> u32 {
    let Some(h) = h.as_mut() else {
        return 0;
    };
    if h.capture.len() < len as usize {
        h.capture.resize(len as usize, 0.0);
    }
    let EngineHost { engine, capture, .. } = h;
    engine.capture(from_frame as i64, &mut capture[..len as usize]) as u32
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_capture_ptr(h: *mut EngineHost) -> *const f32 {
    h.as_ref().map(|h| h.capture.as_ptr()).unwrap_or(std::ptr::null())
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_capture_end(h: *mut EngineHost) -> f64 {
    h.as_ref().map(|h| h.engine.capture_end() as f64).unwrap_or(0.0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_engage(h: *mut EngineHost, live_frame: f64, a_sample: f64) -> i32 {
    h.as_mut().map(|h| h.engine.engage(live_frame as i64, a_sample) as i32).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_handoff(h: *mut EngineHost, delay: u32) -> i32 {
    h.as_mut().map(|h| h.engine.handoff(delay as usize) as i32).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_abort(h: *mut EngineHost) {
    if let Some(h) = h.as_mut() {
        h.engine.abort();
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_force_splice(h: *mut EngineHost, delay: u32) {
    if let Some(h) = h.as_mut() {
        h.engine.force_splice(delay as usize);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_flush_delay(h: *mut EngineHost) {
    if let Some(h) = h.as_mut() {
        h.engine.flush_delay();
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_set_paused(h: *mut EngineHost, paused: i32) {
    if let Some(h) = h.as_mut() {
        h.engine.set_paused(paused != 0);
    }
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_b_offset(h: *mut EngineHost) -> f64 {
    h.as_ref().map(|h| h.engine.b_offset() as f64).unwrap_or(0.0)
}

#[no_mangle]
pub unsafe extern "C" fn segue_engine_clock(h: *mut EngineHost) -> f64 {
    h.as_ref().map(|h| h.engine.clock() as f64).unwrap_or(0.0)
}
