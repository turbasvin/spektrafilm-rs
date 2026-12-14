//! C ABI over the spektrafilm pipeline, for embedding via `ctypes`/`dlopen`.
//!
//! Build the f32 library with `cargo build --release -p spektrafilm-ffi` and the
//! f64 (CPU-only, reference precision) one with `--features precision-f64`.
//!
//! Conventions:
//! - Functions returning `int` give 0 on success or an `SF_*` error code; the
//!   message is available from `sf_last_error()` (per thread).
//! - Functions returning a pointer give NULL on error; the code is available
//!   from `sf_last_error_code()` and the message from `sf_last_error()`.
//! - `const char*` results are owned by the library and stay valid until the
//!   next call to the library on the same thread.
//! - Optional string arguments may be NULL.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use spektrafilm_core::params::RuntimeParams;
use spektrafilm_core::pipeline::Pipeline;
use spektrafilm_core::profile;
use spektrafilm_gpu::ComputeBackend;
use spektrafilm_gpu::cpu_backend::CpuBackend;
use spektrafilm_math::image::ImageBuf;
use spektrafilm_math::precision::{self, Scalar};

const F64: bool = cfg!(feature = "precision-f64");
const MAX_CACHED_PIPELINES: usize = 8;

pub const SF_OK: c_int = 0;
pub const SF_INVALID_ARGUMENT: c_int = 1;
pub const SF_NOT_FOUND: c_int = 2;
pub const SF_ERROR: c_int = 3;
pub const SF_PANIC: c_int = 4;

pub const SF_DTYPE_U8: c_int = 0;
pub const SF_DTYPE_F32: c_int = 1;
pub const SF_DTYPE_F64: c_int = 2;

pub const SF_COLORSPACE_SRGB: c_int = 0;
pub const SF_COLORSPACE_LINEAR_SRGB: c_int = 1;
pub const SF_COLORSPACE_PARAMS: c_int = 2;

// ── Errors ──────────────────────────────────────────────────────────────

struct SfError {
    code: c_int,
    msg: String,
}

type Res<T> = Result<T, SfError>;

fn invalid(msg: impl Into<String>) -> SfError {
    SfError { code: SF_INVALID_ARGUMENT, msg: msg.into() }
}

fn failure(msg: impl Into<String>) -> SfError {
    SfError { code: SF_ERROR, msg: msg.into() }
}

fn io_error(path: &Path, e: impl std::fmt::Display) -> SfError {
    if path.exists() {
        failure(format!("{}: {e}", path.display()))
    } else {
        SfError { code: SF_NOT_FOUND, msg: format!("{}: not found", path.display()) }
    }
}

fn to_cstring(s: &str) -> CString {
    CString::new(s.replace('\0', " ")).unwrap_or_default()
}

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static LAST_ERROR_CODE: Cell<c_int> = const { Cell::new(SF_OK) };
    static RETURN_STR: RefCell<CString> = RefCell::new(CString::default());
}

/// Runs `f`, converting both errors and panics into an `SF_*` code plus a
/// stored message. Panics must never unwind across the C boundary.
fn guarded<T>(f: impl FnOnce() -> Res<T>) -> Result<T, c_int> {
    let err = match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(v)) => return Ok(v),
        Ok(Err(e)) => e,
        Err(p) => {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "unknown panic".into());
            SfError { code: SF_PANIC, msg: format!("internal panic: {msg}") }
        }
    };
    LAST_ERROR.with(|c| *c.borrow_mut() = to_cstring(&err.msg));
    LAST_ERROR_CODE.with(|c| c.set(err.code));
    Err(err.code)
}

fn return_str(s: &str) -> *const c_char {
    RETURN_STR.with(|c| {
        *c.borrow_mut() = to_cstring(s);
        c.borrow().as_ptr()
    })
}

unsafe fn opt_str(p: *const c_char, what: &str) -> Res<Option<String>> {
    if p.is_null() {
        return Ok(None);
    }
    // SAFETY: the caller passes a valid NUL-terminated string.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map(|s| Some(s.to_string()))
        .map_err(|_| invalid(format!("{what} is not valid UTF-8")))
}

unsafe fn req_str(p: *const c_char, what: &str) -> Res<String> {
    // SAFETY: forwarded to the caller's guarantee.
    unsafe { opt_str(p, what) }?.ok_or_else(|| invalid(format!("{what} must not be NULL")))
}

// ── Backend selection ───────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum BackendKind {
    Auto,
    Gpu,
    Metal,
    Cpu,
}

fn parse_backend(s: Option<&str>) -> Res<BackendKind> {
    match s.map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("auto") => Ok(BackendKind::Auto),
        Some("gpu") | Some("wgpu") => Ok(BackendKind::Gpu),
        Some("metal") => Ok(BackendKind::Metal),
        Some("cpu") => Ok(BackendKind::Cpu),
        Some(o) => Err(invalid(format!(
            "unknown backend '{o}' (expected auto, gpu, metal or cpu)"
        ))),
    }
}

struct CachedBackend {
    backend: Arc<dyn ComputeBackend>,
    name: String,
}

fn wgpu_backend_name(kind: BackendKind, name: &str, api: wgpu::Backend) -> Res<String> {
    let name = format!("{name} [{api:?}]");
    if kind == BackendKind::Metal && api != wgpu::Backend::Metal {
        return Err(failure(format!(
            "backend 'metal' requested but wgpu selected: {name}"
        )));
    }
    Ok(name)
}

/// Backends are created lazily, once per kind, and live for the process:
/// device creation and shader compilation are the expensive parts.
fn backend_for(kind: BackendKind) -> Res<Arc<CachedBackend>> {
    static BACKENDS: OnceLock<Mutex<HashMap<BackendKind, Arc<CachedBackend>>>> = OnceLock::new();
    let mut map = BACKENDS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(b) = map.get(&kind) {
        return Ok(b.clone());
    }

    let (backend, name): (Arc<dyn ComputeBackend>, Option<String>) = match kind {
        BackendKind::Cpu => (Arc::new(CpuBackend), None),
        // f64 must stay on the CPU: the WGSL shaders compute in f32.
        BackendKind::Auto if F64 => (Arc::new(CpuBackend), None),
        BackendKind::Auto => (Arc::from(spektrafilm_gpu::select_backend()), None),
        BackendKind::Gpu | BackendKind::Metal => {
            if F64 {
                return Err(invalid(
                    "the f64 library is CPU-only (GPU shaders are f32); use backend 'cpu' or 'auto'",
                ));
            }
            let gpu = spektrafilm_gpu::wgpu_backend::WgpuBackend::new()
                .ok_or_else(|| failure("no wgpu GPU adapter available"))?;
            let name = wgpu_backend_name(kind, gpu.name(), gpu.backend())?;
            (Arc::new(gpu), Some(name))
        }
    };
    let name = name.unwrap_or_else(|| backend.name().to_owned());
    let cached = Arc::new(CachedBackend { backend, name });
    map.insert(kind, cached.clone());
    Ok(cached)
}

// ── Params / profiles / pipeline ────────────────────────────────────────

fn resolve_data_dir(data_dir: Option<String>) -> PathBuf {
    data_dir
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("SPEKTRAFILM_DATA_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("data"))
}

/// A JSON object, or the path to a JSON file (same schema as CLI `--params`).
fn parse_params(params: Option<String>) -> Res<RuntimeParams> {
    let Some(text) = params.filter(|p| !p.trim().is_empty()) else {
        return Ok(RuntimeParams::default());
    };
    let json = if text.trim_start().starts_with('{') {
        text
    } else {
        std::fs::read_to_string(&text).map_err(|e| io_error(Path::new(&text), e))?
    };
    serde_json::from_str(&json).map_err(|e| invalid(format!("invalid params: {e}")))
}

fn load_profile(data_dir: &Path, name: &str) -> Res<profile::Profile> {
    profile::load_profile_by_name(data_dir, name).map_err(|e| {
        let path = data_dir.join("profiles").join(format!("{name}.json"));
        if path.exists() {
            failure(format!("loading profile '{name}': {e}"))
        } else {
            SfError {
                code: SF_NOT_FOUND,
                msg: format!("profile '{name}' not found in {}", data_dir.join("profiles").display()),
            }
        }
    })
}

/// Pipelines are expensive to build (spectral LUT load + calibration), so
/// they are cached by their full configuration.
fn pipeline_for(
    data_dir: &Path,
    film_name: &str,
    paper_name: Option<&str>,
    scan_film: bool,
    params: RuntimeParams,
) -> Res<Arc<Pipeline>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Arc<Pipeline>>>> = OnceLock::new();

    let film = load_profile(data_dir, film_name)?;
    let print_stock = if scan_film {
        film_name.to_string()
    } else if let Some(p) = paper_name {
        p.to_string()
    } else if let Some(t) = &film.info.target_print {
        t.clone()
    } else {
        return Err(invalid(
            "no paper specified and film has no target_print — pass a paper or scan_film",
        ));
    };

    let key = format!(
        "{}\u{0}{film_name}\u{0}{print_stock}\u{0}{}",
        data_dir.display(),
        serde_json::to_string(&params).map_err(|e| failure(e.to_string()))?
    );
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(p.clone());
    }

    let print = load_profile(data_dir, &print_stock)?;
    let pipeline = Pipeline::new_with_spectral(film, print, params, data_dir).map_err(|e| {
        failure(format!("building pipeline (spectral LUT in {}?): {e}", data_dir.display()))
    })?;
    let pipeline = Arc::new(pipeline);

    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if guard.len() >= MAX_CACHED_PIPELINES {
        guard.clear();
    }
    guard.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// PNG/JPEG-style input: linear sRGB primaries, gamma already decoded by the loader.
fn mark_linear_srgb_input(params: &mut RuntimeParams) {
    params.io.input_color_space = "sRGB".to_string();
    params.io.input_cctf_decoding = false;
}

// ── Image I/O (mirrors crates/spektrafilm-cli) ──────────────────────────

fn ext_of(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase()
}

/// Camera RAW extensions; same set as the CLI and GUI loaders.
const RAW_EXTENSIONS: &[&str] = &[
    "dng", "cr2", "cr3", "nef", "nrw", "arw", "srf", "sr2", "raf", "orf", "rw2", "pef", "srw",
    "x3f", "iiq", "3fr", "crw", "rwl", "mrw", "mef", "kdc", "ari", "bay", "dcr", "drf", "erf",
    "fff", "k25", "mos", "ptx",
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputKind {
    Png,
    Jpeg,
    Tiff,
    Raw,
}

fn input_kind(path: &Path) -> Res<InputKind> {
    match ext_of(path).as_str() {
        "png" => Ok(InputKind::Png),
        "jpg" | "jpeg" => Ok(InputKind::Jpeg),
        "tif" | "tiff" => Ok(InputKind::Tiff),
        ext if RAW_EXTENSIONS.contains(&ext) => Ok(InputKind::Raw),
        ext => Err(invalid(format!(
            "unsupported image format: .{ext} (supported: tiff, png, jpg, jpeg, raw)"
        ))),
    }
}

fn load_image(path: &Path, kind: InputKind) -> Res<ImageBuf> {
    match kind {
        InputKind::Raw => load_raw(path),
        // PNG and JPEG are sRGB gamma-encoded: decode to linear.
        InputKind::Png => load_raster(path, true),
        InputKind::Jpeg => load_raster(path, true),
        InputKind::Tiff => load_raster(path, false),
    }
}

fn load_raster(path: &Path, srgb_decode: bool) -> Res<ImageBuf> {
    let mut reader = image::ImageReader::open(path)
        .map_err(|e| io_error(path, e))?
        .with_guessed_format()
        .map_err(|e| io_error(path, e))?;
    // Large float TIFFs exceed the decoder's default allocation cap.
    reader.no_limits();
    let img = reader
        .decode()
        .map_err(|e| failure(format!("decoding {}: {e}", path.display())))?;
    let rgb = img.to_rgb32f();
    let (w, h) = (rgb.width(), rgb.height());
    let data = rgb
        .into_raw()
        .into_iter()
        .map(|v| {
            let s = precision::from_f32(v);
            if srgb_decode { precision::srgb_decode(s) } else { s }
        })
        .collect();
    Ok(ImageBuf::from_data(w, h, data))
}

/// Decode a camera RAW via `rawler`, as the CLI and GUI do.
fn load_raw(path: &Path) -> Res<ImageBuf> {
    use rawler::{
        decode_file,
        imgop::develop::{ProcessingStep, RawDevelop},
    };
    if !path.exists() {
        return Err(io_error(path, "no such file"));
    }
    let raw = decode_file(path).map_err(|e| failure(format!("RAW decode failed: {e:?}")))?;
    let mut dev = RawDevelop::default();
    // Drop the sRGB gamma step: we want linear sRGB primaries; the pipeline
    // applies its own sRGB OETF at the very end.
    dev.steps.retain(|s| !matches!(s, ProcessingStep::SRgb));
    let intermediate = dev
        .develop_intermediate(&raw)
        .map_err(|e| failure(format!("RAW develop failed: {e:?}")))?;
    rawler_intermediate_to_image_buf(intermediate)
}

fn rawler_intermediate_to_image_buf(
    intermediate: rawler::imgop::develop::Intermediate,
) -> Res<ImageBuf> {
    use rawler::imgop::develop::Intermediate;
    use rayon::prelude::*;

    let floor = |v: f32| precision::from_f32(v.max(0.0));
    let (w, h, data): (usize, usize, Vec<Scalar>) = match intermediate {
        Intermediate::Monochrome(p) => (
            p.width,
            p.height,
            p.data
                .par_iter()
                .flat_map_iter(|&v| {
                    let v = floor(v);
                    [v, v, v]
                })
                .collect(),
        ),
        Intermediate::ThreeColor(p) => (
            p.width,
            p.height,
            p.data
                .par_iter()
                .flat_map_iter(|px| [floor(px[0]), floor(px[1]), floor(px[2])])
                .collect(),
        ),
        Intermediate::FourColor(p) => (
            p.width,
            p.height,
            p.data
                .par_iter()
                .flat_map_iter(|px| [floor(px[0]), floor(px[1]), floor(px[2])])
                .collect(),
        ),
    };
    Ok(ImageBuf::from_data(w as u32, h as u32, data))
}

fn quantize_u8(img: &ImageBuf) -> Vec<u8> {
    img.data
        .iter()
        .map(|&v| ((v.clamp(0.0, 1.0) * 255.0).round_ties_even()) as u8)
        .collect()
}

fn save_image(img: &ImageBuf, path: &Path) -> Res<()> {
    let save_err = |e: &dyn std::fmt::Display| failure(format!("saving {}: {e}", path.display()));
    match ext_of(path).as_str() {
        "png" => {
            let buf: image::ImageBuffer<image::Rgb<u8>, Vec<u8>> =
                image::ImageBuffer::from_raw(img.width, img.height, quantize_u8(img))
                    .ok_or_else(|| failure("creating image buffer"))?;
            buf.save(path).map_err(|e| save_err(&e))
        }
        "tif" | "tiff" => {
            let data: Vec<u16> = img
                .data
                .iter()
                .map(|&v| ((v.clamp(0.0, 1.0) * 65535.0).round_ties_even()) as u16)
                .collect();
            let buf: image::ImageBuffer<image::Rgb<u16>, Vec<u16>> =
                image::ImageBuffer::from_raw(img.width, img.height, data)
                    .ok_or_else(|| failure("creating image buffer"))?;
            buf.save(path).map_err(|e| save_err(&e))
        }
        "jpg" | "jpeg" => {
            use image::ImageEncoder;
            let file = std::fs::File::create(path).map_err(|e| io_error(path, e))?;
            let mut w = std::io::BufWriter::new(file);
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut w, 95)
                .write_image(&quantize_u8(img), img.width, img.height, image::ExtendedColorType::Rgb8)
                .map_err(|e| save_err(&e))
        }
        ext => Err(invalid(format!(
            "unsupported output format: .{ext} (supported: tiff, png, jpg)"
        ))),
    }
}

// ── Exported API ────────────────────────────────────────────────────────

/// Result of `sf_process_rgb`: interleaved HxWx3 samples of the library's
/// native precision (see `sf_precision`). Release with `sf_image_free`.
pub struct SfImage {
    width: u32,
    height: u32,
    data: Vec<Scalar>,
}

/// "f32" or "f64": the precision this library was compiled with.
#[unsafe(no_mangle)]
pub extern "C" fn sf_precision() -> *const c_char {
    if F64 { c"f64".as_ptr() } else { c"f32".as_ptr() }
}

/// Size in bytes of one output sample (4 for f32, 8 for f64).
#[unsafe(no_mangle)]
pub extern "C" fn sf_scalar_size() -> u32 {
    std::mem::size_of::<Scalar>() as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn sf_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr().cast()
}

/// `SF_*` code of the last failed call on this thread (`SF_OK` if none).
#[unsafe(no_mangle)]
pub extern "C" fn sf_last_error_code() -> c_int {
    LAST_ERROR_CODE.with(Cell::get)
}

/// Message of the last failed call on this thread ("" if none).
#[unsafe(no_mangle)]
pub extern "C" fn sf_last_error() -> *const c_char {
    LAST_ERROR.with(|c| c.borrow().as_ptr())
}

/// Description of the backend that `backend` (NULL/"auto"/"gpu"/"metal"/"cpu")
/// resolves to, e.g. "wgpu (GPU) [Metal]" for an explicit GPU request.
/// Auto-selected backends have generic names. NULL on error.
///
/// # Safety
/// `backend` must be NULL or a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_backend_name(backend: *const c_char) -> *const c_char {
    let r = guarded(|| {
        // SAFETY: guaranteed by this function's contract.
        let kind = parse_backend(unsafe { opt_str(backend, "backend") }?.as_deref())?;
        Ok(backend_for(kind)?.name.clone())
    });
    match r {
        Ok(s) => return_str(&s),
        Err(_) => ptr::null(),
    }
}

/// Newline-separated profile (film/paper) names in `data_dir` (NULL = default).
/// NULL on error.
///
/// # Safety
/// `data_dir` must be NULL or a valid NUL-terminated string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_list_profiles(data_dir: *const c_char) -> *const c_char {
    let r = guarded(|| {
        // SAFETY: guaranteed by this function's contract.
        let dir = resolve_data_dir(unsafe { opt_str(data_dir, "data_dir") }?).join("profiles");
        let entries = std::fs::read_dir(&dir).map_err(|e| io_error(&dir, e))?;
        let mut names: Vec<String> = entries
            .flatten()
            .filter_map(|e| {
                e.file_name().to_string_lossy().strip_suffix(".json").map(str::to_string)
            })
            .collect();
        names.sort();
        Ok(names.join("\n"))
    });
    match r {
        Ok(s) => return_str(&s),
        Err(_) => ptr::null(),
    }
}

/// Process an image file (PNG/JPEG/TIFF/camera RAW in; PNG/TIFF/JPEG out).
/// `params` is a JSON object or a path to a JSON file.
/// On success writes the output size to `out_width`/`out_height` (may be NULL).
///
/// # Safety
/// All string arguments must be NULL (where optional) or valid NUL-terminated
/// strings; the out pointers must be NULL or valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_process_file(
    input: *const c_char,
    output: *const c_char,
    film: *const c_char,
    paper: *const c_char,
    scan_film: c_int,
    params: *const c_char,
    data_dir: *const c_char,
    backend: *const c_char,
    out_width: *mut u32,
    out_height: *mut u32,
) -> c_int {
    let r = guarded(|| {
        // SAFETY: guaranteed by this function's contract.
        let (input, output, film, paper, params, data_dir, backend) = unsafe {
            (
                req_str(input, "input")?,
                req_str(output, "output")?,
                req_str(film, "film")?,
                opt_str(paper, "paper")?,
                opt_str(params, "params")?,
                opt_str(data_dir, "data_dir")?,
                opt_str(backend, "backend")?,
            )
        };
        let (input, output) = (PathBuf::from(input), PathBuf::from(output));
        let data_dir = resolve_data_dir(data_dir);
        let kind = parse_backend(backend.as_deref())?;
        let scan_film = scan_film != 0;
        let mut params = parse_params(params)?;
        params.io.scan_film = scan_film;

        let input_kind = input_kind(&input)?;
        // PNG and RAW both reach the pipeline as linear sRGB, so tell it not
        // to decode gamma a second time (TIFF follows the `io` params).
        if input_kind != InputKind::Tiff {
            mark_linear_srgb_input(&mut params);
        }

        let pipeline = pipeline_for(&data_dir, &film, paper.as_deref(), scan_film, params)?;
        let backend = backend_for(kind)?;
        let image = load_image(&input, input_kind)?;
        let result = pipeline.process(image, backend.backend.as_ref());
        save_image(&result, &output)?;
        Ok((result.width, result.height))
    });
    match r {
        Ok((w, h)) => {
            // SAFETY: out pointers are NULL or valid per the contract.
            unsafe {
                if !out_width.is_null() {
                    *out_width = w;
                }
                if !out_height.is_null() {
                    *out_height = h;
                }
            }
            SF_OK
        }
        Err(code) => code,
    }
}

/// Copies `len` samples of `dtype` at `data` into an `ImageBuf`.
///
/// # Safety
/// `data` must point to `width * height * 3` readable samples of `dtype`.
unsafe fn image_from_raw(data: *const c_void, dtype: c_int, width: u32, height: u32) -> Res<ImageBuf> {
    if data.is_null() {
        return Err(invalid("image data must not be NULL"));
    }
    if width == 0 || height == 0 {
        return Err(invalid("image dimensions must be non-zero"));
    }
    let len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| invalid("image dimensions overflow"))?;
    // SAFETY: the caller guarantees `len` readable samples of the given dtype.
    let samples: Vec<Scalar> = unsafe {
        match dtype {
            SF_DTYPE_U8 => std::slice::from_raw_parts(data.cast::<u8>(), len)
                .iter()
                // Scaled in f32 exactly like the file loader, so results match `sf_process_file`.
                .map(|&v| precision::from_f32(v as f32 / 255.0))
                .collect(),
            SF_DTYPE_F32 => std::slice::from_raw_parts(data.cast::<f32>(), len)
                .iter()
                .map(|&v| precision::from_f32(v))
                .collect(),
            SF_DTYPE_F64 => std::slice::from_raw_parts(data.cast::<f64>(), len)
                .iter()
                .map(|&v| precision::from_f64(v))
                .collect(),
            o => return Err(invalid(format!("unknown dtype {o} (expected 0=u8, 1=f32, 2=f64)"))),
        }
    };
    Ok(ImageBuf::from_data(width, height, samples))
}

/// Process an in-memory interleaved RGB image of `width` x `height` pixels.
/// `colorspace`: `SF_COLORSPACE_SRGB` (gamma-encoded, like a PNG),
/// `SF_COLORSPACE_LINEAR_SRGB`, or `SF_COLORSPACE_PARAMS` (use the `io` input
/// settings from `params`, like a TIFF). Returns NULL on error; free the result
/// with `sf_image_free`.
///
/// # Safety
/// `data` must point to `width * height * 3` readable samples of `dtype`; string
/// arguments must be NULL (where optional) or valid NUL-terminated strings.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_process_rgb(
    data: *const c_void,
    dtype: c_int,
    width: u32,
    height: u32,
    film: *const c_char,
    paper: *const c_char,
    scan_film: c_int,
    params: *const c_char,
    data_dir: *const c_char,
    backend: *const c_char,
    colorspace: c_int,
) -> *mut SfImage {
    let r = guarded(|| {
        // SAFETY: guaranteed by this function's contract.
        let (film, paper, params, data_dir, backend) = unsafe {
            (
                req_str(film, "film")?,
                opt_str(paper, "paper")?,
                opt_str(params, "params")?,
                opt_str(data_dir, "data_dir")?,
                opt_str(backend, "backend")?,
            )
        };
        let data_dir = resolve_data_dir(data_dir);
        let kind = parse_backend(backend.as_deref())?;
        let scan_film = scan_film != 0;
        let mut params = parse_params(params)?;
        params.io.scan_film = scan_film;

        // SAFETY: guaranteed by this function's contract.
        let mut img = unsafe { image_from_raw(data, dtype, width, height) }?;
        match colorspace {
            SF_COLORSPACE_SRGB => {
                img.data.iter_mut().for_each(|v| *v = precision::srgb_decode(*v));
                mark_linear_srgb_input(&mut params);
            }
            SF_COLORSPACE_LINEAR_SRGB => mark_linear_srgb_input(&mut params),
            SF_COLORSPACE_PARAMS => {}
            o => {
                return Err(invalid(format!(
                    "unknown colorspace {o} (expected 0=srgb, 1=linear_srgb, 2=params)"
                )));
            }
        }

        let pipeline = pipeline_for(&data_dir, &film, paper.as_deref(), scan_film, params)?;
        let backend = backend_for(kind)?;
        let result = pipeline.process(img, backend.backend.as_ref());
        Ok(Box::new(SfImage { width: result.width, height: result.height, data: result.data }))
    });
    match r {
        Ok(img) => Box::into_raw(img),
        Err(_) => ptr::null_mut(),
    }
}

/// # Safety
/// `img` must be a live pointer returned by `sf_process_rgb`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_image_width(img: *const SfImage) -> u32 {
    // SAFETY: guaranteed by this function's contract.
    unsafe { img.as_ref() }.map_or(0, |i| i.width)
}

/// # Safety
/// `img` must be a live pointer returned by `sf_process_rgb`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_image_height(img: *const SfImage) -> u32 {
    // SAFETY: guaranteed by this function's contract.
    unsafe { img.as_ref() }.map_or(0, |i| i.height)
}

/// Pointer to `width * height * 3` samples of `sf_scalar_size()` bytes each.
///
/// # Safety
/// `img` must be a live pointer returned by `sf_process_rgb`; the pointer is
/// only valid until `sf_image_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_image_data(img: *const SfImage) -> *const c_void {
    // SAFETY: guaranteed by this function's contract.
    unsafe { img.as_ref() }.map_or(ptr::null(), |i| i.data.as_ptr().cast())
}

/// # Safety
/// `img` must be NULL or a pointer returned by `sf_process_rgb` that has not
/// been freed yet.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sf_image_free(img: *mut SfImage) {
    if !img.is_null() {
        // SAFETY: guaranteed by this function's contract.
        drop(unsafe { Box::from_raw(img) });
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BackendKind, ComputeBackend, CpuBackend, InputKind, input_kind, sf_backend_name,
        wgpu_backend_name,
    };
    use std::ffi::CStr;
    use std::path::Path;

    #[test]
    fn validates_and_names_explicit_wgpu_backends() {
        let metal = wgpu_backend_name(BackendKind::Metal, "wgpu (GPU)", wgpu::Backend::Metal);
        assert!(matches!(metal, Ok(name) if name == "wgpu (GPU) [Metal]"));

        let vulkan = wgpu_backend_name(BackendKind::Gpu, "wgpu (GPU)", wgpu::Backend::Vulkan);
        assert!(matches!(vulkan, Ok(name) if name == "wgpu (GPU) [Vulkan]"));

        let mismatch = wgpu_backend_name(BackendKind::Metal, "Metal GPU", wgpu::Backend::Vulkan);
        assert!(matches!(mismatch, Err(err) if err.msg.contains("[Vulkan]")));
    }

    #[test]
    fn cpu_backend_name_is_generic() {
        let name = unsafe { sf_backend_name(c"cpu".as_ptr()) };
        assert!(!name.is_null());
        assert_eq!(
            unsafe { CStr::from_ptr(name) }.to_str().unwrap(),
            CpuBackend.name()
        );
    }

    #[cfg(feature = "precision-f64")]
    #[test]
    fn auto_backend_name_is_generic_for_f64() {
        let name = unsafe { sf_backend_name(std::ptr::null()) };
        assert!(!name.is_null());
        assert_eq!(
            unsafe { CStr::from_ptr(name) }.to_str().unwrap(),
            CpuBackend.name()
        );
    }

    #[test]
    fn recognizes_jpeg_input_extensions() {
        assert!(matches!(input_kind(Path::new("input.jpg")), Ok(InputKind::Jpeg)));
        assert!(matches!(input_kind(Path::new("input.jpeg")), Ok(InputKind::Jpeg)));
    }
}
