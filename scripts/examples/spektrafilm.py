#!/usr/bin/env python3
"""In-process spektrafilm: Python front-end for the Rust core, via ctypes.

Two shared libraries built from the `spektrafilm-ffi` crate provide the engine
and are selected at runtime:

    libspektrafilm_ffi       f32, wgpu/Metal (WGSL) GPU backend with CPU fallback
    libspektrafilm_ffi_f64   f64, CPU only (reference precision)

Build both with `scripts/build_ffi.sh`, or by hand:

    cargo build --release -p spektrafilm-ffi --features precision-f64
    cp target/release/libspektrafilm_ffi.dylib target/release/libspektrafilm_ffi_f64.dylib
    cargo build --release -p spektrafilm-ffi

(`.so` on Linux, `.dll` on Windows.) Libraries are looked up in
$SPEKTRAFILM_LIB_DIR, then the repository's `target/release`, then next to
this example. Precision is chosen per call (``precision="f64"``), globally with
``set_precision()``, or with ``SPEKTRAFILM_PRECISION`` (default f32).

Equivalent of the CLI:

    ./spektrafilm process IMG -o OUT --film F --paper P
    python scripts/examples/spectrafilm.py process IMG -o OUT --film F --paper P [--precision f64]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Union

__all__ = [
    "process",
    "process_array",
    "list_profiles",
    "backend_name",
    "set_precision",
    "get_precision",
]

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
_STEMS = {"f32": "spektrafilm_ffi", "f64": "spektrafilm_ffi_f64"}
_BUILD_HINT = "scripts/build_ffi.sh"

# Mirrors the SF_* constants in crates/spektrafilm-ffi.
_SF_INVALID_ARGUMENT, _SF_NOT_FOUND = 1, 2
_DTYPE = {"uint8": 0, "float32": 1, "float64": 2}
_COLORSPACE = {"srgb": 0, "linear_srgb": 1, "params": 2}

ParamsT = Union[None, Mapping[str, Any], str, "os.PathLike[str]"]

_precision: Optional[str] = None
_engines: dict = {}


def _normalize(precision: str) -> str:
    p = str(precision).lower().replace("float", "f").replace("fp", "f")
    if p not in _STEMS:
        raise ValueError(f"precision must be 'f32' or 'f64', got {precision!r}")
    return p


def set_precision(precision: str) -> None:
    """Set the default precision ('f32' or 'f64') for later calls."""
    global _precision
    _precision = _normalize(precision)


def get_precision() -> str:
    """Default precision: set_precision() > $SPEKTRAFILM_PRECISION > 'f32'."""
    return _precision or _normalize(os.environ.get("SPEKTRAFILM_PRECISION", "f32"))


def _library_filename(stem: str) -> str:
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    if sys.platform.startswith("win"):
        return f"{stem}.dll"
    return f"lib{stem}.so"


def _find_library(precision: str) -> Path:
    name = _library_filename(_STEMS[precision])
    dirs = []
    if os.environ.get("SPEKTRAFILM_LIB_DIR"):
        dirs.append(Path(os.environ["SPEKTRAFILM_LIB_DIR"]))
    dirs += [_ROOT / "target" / "release", _ROOT, _HERE]
    for d in dirs:
        if (d / name).is_file():
            return d / name
    raise ImportError(
        f"{name} ({precision}) not found in: {', '.join(str(d) for d in dirs)}.\n"
        f"Build it with {_BUILD_HINT}"
    )


def _params_arg(params: ParamsT) -> Optional[bytes]:
    """dict -> JSON; str is passed through (JSON text or a path to a JSON file)."""
    if params is None:
        return None
    if isinstance(params, Mapping):
        return json.dumps(params).encode()
    return os.fsencode(params) if isinstance(params, os.PathLike) else str(params).encode()


def _text(value) -> Optional[bytes]:
    if value is None:
        return None
    return os.fsencode(value) if isinstance(value, os.PathLike) else str(value).encode()


class _Engine:
    """One loaded spektrafilm shared library with typed bindings."""

    def __init__(self, precision: str):
        path = _find_library(precision)
        # CDLL (not PyDLL) releases the GIL while the pipeline runs.
        lib = ctypes.CDLL(str(path))
        c_str, c_int, c_u32 = ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32
        pu32, vp = ctypes.POINTER(c_u32), ctypes.c_void_p

        def declare(name, restype, *argtypes):
            fn = getattr(lib, name)
            fn.restype, fn.argtypes = restype, argtypes
            return fn

        self.lib = lib
        self.path = path
        self._precision_fn = declare("sf_precision", c_str)
        self._scalar_size = declare("sf_scalar_size", c_u32)
        self._last_error = declare("sf_last_error", c_str)
        self._last_error_code = declare("sf_last_error_code", c_int)
        self._backend_name = declare("sf_backend_name", c_str, c_str)
        self._list_profiles = declare("sf_list_profiles", c_str, c_str)
        self._process_file = declare(
            "sf_process_file", c_int,
            c_str, c_str, c_str, c_str, c_int, c_str, c_str, c_str, pu32, pu32,
        )
        self._process_rgb = declare(
            "sf_process_rgb", vp,
            vp, c_int, c_u32, c_u32, c_str, c_str, c_int, c_str, c_str, c_str, c_int,
        )
        self._image_width = declare("sf_image_width", c_u32, vp)
        self._image_height = declare("sf_image_height", c_u32, vp)
        self._image_data = declare("sf_image_data", vp, vp)
        self._image_free = declare("sf_image_free", None, vp)

        self.precision = self._precision_fn().decode()
        # Guards against a mislabeled build (e.g. the f64 build left un-suffixed).
        if self.precision != precision:
            raise ImportError(
                f"{path} was compiled as {self.precision}, expected {precision}; "
                f"rebuild with {_BUILD_HINT}"
            )

    def _raise(self, code: Optional[int] = None):
        code = self._last_error_code() if code is None else code
        msg = (self._last_error() or b"").decode(errors="replace") or "spektrafilm error"
        if code == _SF_INVALID_ARGUMENT:
            raise ValueError(msg)
        if code == _SF_NOT_FOUND:
            raise FileNotFoundError(msg)
        raise RuntimeError(msg)

    def process_file(self, input, output, film, paper, scan_film, params, data_dir, backend):
        w, h = ctypes.c_uint32(), ctypes.c_uint32()
        code = self._process_file(
            _text(input), _text(output), _text(film), _text(paper),
            int(bool(scan_film)), _params_arg(params), _text(data_dir),
            _text(backend), ctypes.byref(w), ctypes.byref(h),
        )
        if code != 0:
            self._raise(code)
        return w.value, h.value

    def process_array(self, image, film, paper, scan_film, params, data_dir, backend, colorspace):
        import numpy as np

        if colorspace not in _COLORSPACE:
            raise ValueError(f"unknown colorspace {colorspace!r} (expected {', '.join(_COLORSPACE)})")
        arr = np.ascontiguousarray(image)
        if arr.dtype.name not in _DTYPE:
            raise ValueError("image must be a uint8, float32 or float64 array")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"expected an HxWx3 array, got shape {arr.shape}")
        h, w, _ = arr.shape

        handle = self._process_rgb(
            arr.ctypes.data, _DTYPE[arr.dtype.name], w, h, _text(film), _text(paper),
            int(bool(scan_film)), _params_arg(params), _text(data_dir),
            _text(backend), _COLORSPACE[colorspace],
        )
        if not handle:
            self._raise()
        try:
            oh, ow = self._image_height(handle), self._image_width(handle)
            ctype = ctypes.c_float if self._scalar_size() == 4 else ctypes.c_double
            ptr = ctypes.cast(self._image_data(handle), ctypes.POINTER(ctype))
            # Copy out: the buffer is owned by the library until sf_image_free.
            return np.ctypeslib.as_array(ptr, shape=(oh, ow, 3)).copy()
        finally:
            self._image_free(handle)

    def backend_name(self, backend):
        r = self._backend_name(_text(backend))
        if r is None:
            self._raise()
        return r.decode()

    def list_profiles(self, data_dir):
        r = self._list_profiles(_text(data_dir))
        if r is None:
            self._raise()
        return [n for n in r.decode().split("\n") if n]


def _engine(precision: Optional[str] = None) -> _Engine:
    p = _normalize(precision) if precision else get_precision()
    if p not in _engines:
        _engines[p] = _Engine(p)
    return _engines[p]


def _default_data_dir() -> Path:
    env = os.environ.get("SPEKTRAFILM_DATA_DIR")
    if env:
        return Path(env)
    cwd = Path("data")
    return cwd if cwd.is_dir() else _ROOT / "data"


def _data_dir(data_dir) -> str:
    return str(Path(data_dir) if data_dir else _default_data_dir())


def process(
    input: Union[str, "os.PathLike[str]"],
    output: Union[str, "os.PathLike[str]"],
    film: str,
    paper: Optional[str] = None,
    *,
    scan_film: bool = False,
    params: ParamsT = None,
    data_dir=None,
    precision: Optional[str] = None,
    backend: Optional[str] = None,
) -> tuple:
    """Process an image file (PNG/JPEG/TIFF/camera RAW in; PNG/TIFF/JPEG out).

    Same pipeline semantics as ``spektrafilm process``. ``params`` may be a
    dict, a JSON string, or a path to a JSON file. ``backend``: auto | gpu |
    metal | cpu (f64 is always CPU). Returns the output ``(width, height)``.
    """
    return _engine(precision).process_file(
        input, output, film, paper, scan_film, params, _data_dir(data_dir), backend
    )


def process_array(
    image,
    film: str,
    paper: Optional[str] = None,
    *,
    scan_film: bool = False,
    params: ParamsT = None,
    data_dir=None,
    precision: Optional[str] = None,
    backend: Optional[str] = None,
    colorspace: str = "srgb",
):
    """Process an HxWx3 numpy array (float32/float64 in [0,1], or uint8).

    ``colorspace``: 'srgb' (gamma-encoded, default), 'linear_srgb', or 'params'.
    Returns an HxWx3 array (float32 for f32, float64 for f64), display-encoded
    and not clipped. Requires numpy.
    """
    return _engine(precision).process_array(
        image, film, paper, scan_film, params, _data_dir(data_dir), backend, colorspace
    )


def list_profiles(data_dir=None, precision: Optional[str] = None) -> list:
    """Film/paper stock names available in the data directory."""
    return _engine(precision).list_profiles(_data_dir(data_dir))


def backend_name(precision: Optional[str] = None, backend: Optional[str] = None) -> str:
    """Resolved backend, e.g. 'wgpu (GPU) [Metal]' for an explicit GPU request."""
    return _engine(precision).backend_name(backend)


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="spectrafilm.py", description="Physically-based spectral film emulation"
    )
    sub = ap.add_subparsers(dest="command", required=True)

    pp = sub.add_parser("process", help="Process an image through the film pipeline")
    pp.add_argument("input")
    pp.add_argument("-o", "--output", required=True)
    pp.add_argument("--film", required=True)
    pp.add_argument("--paper")
    pp.add_argument("--scan-film", action="store_true")
    pp.add_argument("--params")
    pp.add_argument("--data-dir")
    pp.add_argument("--timings", action="store_true")

    ls = sub.add_parser("list-profiles", help="List available film and paper profiles")
    ls.add_argument("--data-dir")

    for s in (pp, ls):
        s.add_argument("--precision", choices=sorted(_STEMS))
    pp.add_argument("--backend", choices=["auto", "gpu", "metal", "cpu"])

    args = ap.parse_args(argv)
    if args.command == "list-profiles":
        print("\n".join(list_profiles(args.data_dir, args.precision)))
        return 0

    t = time.perf_counter()
    w, h = process(
        args.input,
        args.output,
        args.film,
        args.paper,
        scan_film=args.scan_film,
        params=args.params,
        data_dir=args.data_dir,
        precision=args.precision,
        backend=args.backend,
    )
    print(f"Saved: {args.output} ({w}x{h})", file=sys.stderr)
    if args.timings:
        eng = _engine(args.precision)
        print(
            f"Total: {(time.perf_counter() - t) * 1000:.0f} ms "
            f"[{eng.precision}, {eng.backend_name(args.backend)}]",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(_main())
