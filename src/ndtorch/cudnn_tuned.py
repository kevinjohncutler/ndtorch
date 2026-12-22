"""Measured plans (cuDNN or ndtorch's Triton kernel) for ndtorch's convolution passes on NVIDIA GPUs.

PyTorch never measures in deterministic mode: it runs cuDNN's first heuristic choice, and with
TF32 off that is usually a legacy kernel. cuDNN can build many more deterministic plans for the
same problem, and for Omnipose's layers the fastest is up to 6x faster.
Which plan wins depends on the GPU, so it has to be measured on the GPU it will run on.

For each pass (forward, input gradient, weight gradient) of a convolution, this times every
deterministic plan cuDNN builds for that exact problem through NVIDIA's cudnn-frontend, plus the
implementation ndtorch would otherwise run (the "baseline"), and keeps the fastest. For the fp32
forward and input gradient (exact or TF32) the candidates also include ndtorch's Triton kernel in a
few tile shapes (triton_forward.py), which on the RTX 5060 Ti runs exact fp32 3D forwards about
2x faster than cuDNN's best deterministic plan. A plan must
beat the baseline by 3% and match its result to the precision of the mode, or the baseline stays.
So a pass is never slower than without this module, apart from timing noise.

A choice is measured once per GPU and found, in order, in:
  1. the user cache, <cache dir>/ndtorch/cudnn_plans.json, written by the next two;
  2. the tables shipped in ndtorch/data/cudnn_plans.json for GPUs we measured (same GPU model
     and compute capability; a plan this cuDNN cannot build is measured again);
  3. a measurement at first use of a new shape (about a second per pass, once), saved to 1.
An entry is stamped with the candidate set it was measured against (kernels()); one from an older
set is measured again when measuring is allowed, so a new kernel reaches existing caches.
`python -m ndtorch.tune` (or the hook in setup.py for source installs) fills the cache for
Omnipose's layers ahead of time.

    NDTORCH_CUDNN=0     do not use this module (ndtorch's fixed choices, as before)
    NDTORCH_TUNE=0      never measure; a pass without a saved choice runs the baseline
    NDTORCH_CACHE_DIR   where the user cache lives

Modes: "exact" (fp32, TF32 off: plans with tensor-core or down-converting notes are excluded, as
PyTorch excludes them), "tf32" (fp32, TF32 on), "fp16" and "bf16" (fp32 accumulation). With
cuDNN deterministic (or torch.use_deterministic_algorithms), nondeterministic plans are excluded.
"""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import os
import statistics
import sys
import tempfile
import threading
from math import prod

import torch

PASSES = ("forward", "input_grad", "weight_grad")
_SHIPPED = os.path.join(os.path.dirname(__file__), "data", "cudnn_plans.json")
_TOLERANCE = {"exact": 1e-4, "tf32": 2e-2, "fp16": 2e-2, "bf16": 1e-1}   # relative to the baseline's result
_LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------
# Availability
@functools.cache
def _frontend():
    """The cudnn-frontend module, or None."""
    if os.environ.get("NDTORCH_CUDNN", "1") == "0" or not torch.cuda.is_available():
        return None
    if sys.platform.startswith("linux") and torch.version.cuda:
        # The frontend picks the newest libcudart it finds; use the one PyTorch was built against.
        os.environ.setdefault("CUDNN_FRONTEND_CUDART_LIB_NAME", f"libcudart.so.{torch.version.cuda.split('.')[0]}")
    try:
        import cudnn
        cudnn.backend_version()
        logging.getLogger("cudnn").setLevel(logging.WARNING)   # it logs every plan that fails to build at INFO
        return cudnn
    except Exception:
        return None


@getattr(torch.compiler, "assume_constant_result", lambda f: f)
def available() -> bool:
    """A trace-time constant under torch.compile: Dynamo cannot trace cudnn-frontend's nanobind
    functions, so calling _frontend() inside a compiled region would break the graph."""
    return _frontend() is not None


_ENABLED = [True]


@contextlib.contextmanager
def disabled():
    """Inside the block, convolutions use ndtorch's fixed choices (for comparisons)."""
    _ENABLED[0] = False
    try:
        yield
    finally:
        _ENABLED[0] = True


def _mode(dtype):
    if dtype == torch.float32:
        return "tf32" if torch.backends.cudnn.allow_tf32 else "exact"
    return {torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dtype)


def _deterministic():
    return bool(torch.backends.cudnn.deterministic or torch.are_deterministic_algorithms_enabled())


def _has_triton() -> bool:
    from . import triton_forward
    return triton_forward._has_triton()


def backends() -> bool:
    """Is anything to measure installed: the cuDNN frontend, or Triton (forward and input gradient)?"""
    return available() or _has_triton()


def eligible(spec) -> bool:
    """Can this convolution's passes run as measured plans (cuDNN or Triton)?"""
    return (spec.device == "cuda" and len(spec.cudnn) > 3 and spec.cudnn[3] and 2 <= spec.nd <= 3
            and _mode(spec.dtype) is not None and backends())


# ------------------------------------------------------------------------------------------
# Keys and the two tables (user cache, shipped)
@functools.cache
def device_info(index: int) -> dict:
    cudnn = _frontend()
    return {"gpu": torch.cuda.get_device_name(index), "capability": list(torch.cuda.get_device_capability(index)),
            "cudnn": cudnn.backend_version() if cudnn else None}


def _device_key(index):
    d = device_info(index)
    return f"{d['gpu']} sm_{d['capability'][0]}{d['capability'][1]} cudnn {d['cudnn']}"


def _gpu_prefix(index):
    d = device_info(index)
    return f"{d['gpu']} sm_{d['capability'][0]}{d['capability'][1]} "


def problem_key(pass_, mode, det, a_shape, b_shape, padding, dilation, cl=False):
    """One pass's problem as text: 'weight_grad exact det x8x32x226x226 g8x32x224x224 p0,0 d1,1'.
    a and b are the pass's two inputs: forward (x, weight), input_grad (grad_out, weight), weight_grad (x, grad_out).
    Channels-last problems (NHWC / NDHWC activations, KRSC filters) end in ' cl'."""
    n = {"forward": "xw", "input_grad": "gw", "weight_grad": "xg"}[pass_]
    sh = lambda s: "x".join(map(str, s))   # noqa: E731
    return (f"{pass_} {mode} {'det' if det else 'any'} {n[0]}{sh(a_shape)} {n[1]}{sh(b_shape)} "
            f"p{','.join(map(str, padding))} d{','.join(map(str, dilation))}" + (" cl" if cl else ""))


def cache_dir() -> str:
    if os.environ.get("NDTORCH_CACHE_DIR"):
        return os.environ["NDTORCH_CACHE_DIR"]
    if sys.platform == "win32":
        root = os.environ.get("LOCALAPPDATA", os.path.expanduser("~"))
    elif sys.platform == "darwin":
        root = os.path.expanduser("~/Library/Caches")
    else:
        root = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(root, "ndtorch")


def cache_path() -> str:
    return os.path.join(cache_dir(), "cudnn_plans.json")


def _read(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return data.get("devices", {}) if data.get("version") == 1 else {}
    except (OSError, ValueError):
        return {}


def _write_entries(path, device_key, entries: dict):
    """Merge entries into the file at path (re-read first, so concurrent processes keep each other's)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    devices = _read(path)
    devices.setdefault(device_key, {}).update(entries)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump({"version": 1, "devices": devices}, f, indent=0, sort_keys=True)
    os.replace(tmp, path)


_USER: dict = {}      # device index -> {problem key: entry}, loaded once
_SHIPPED_FOR: dict = {}


def _user(index):
    if index not in _USER:
        _USER[index] = dict(_read(cache_path()).get(_device_key(index), {}))
    return _USER[index]


def _shipped(index):
    """Shipped entries for this GPU model: the same cuDNN version first, then any other."""
    if index not in _SHIPPED_FOR:
        merged = {}
        devices = _read(_SHIPPED)
        exact, prefix = _device_key(index), _gpu_prefix(index)
        for key in sorted((k for k in devices if k.startswith(prefix)), key=lambda k: k == exact):
            merged.update(devices[key])
        _SHIPPED_FOR[index] = merged
    return _SHIPPED_FOR[index]


def kernels(pass_, mode, cl=False) -> int:
    """Generation of the candidate set measured for this pass and mode. 1: cuDNN plans only; 2: also the
    Triton forward (fp32 forward and input gradient). A saved entry from an older generation is measured
    again when tuning is allowed, so a new kernel reaches existing caches."""
    return 2 if not cl and pass_ != "weight_grad" and mode in _TRITON_PRECISION and _has_triton() else 1


def lookup(index, key, *, stale_ok=False):
    """The saved entry for this problem: the user cache, then the shipped table, skipping entries measured
    against an older candidate set (unless stale_ok and nothing current exists)."""
    pass_, mode = key.split()[:2]
    want = kernels(pass_, mode)
    found = [e for e in (_user(index).get(key), _shipped(index).get(key)) if e is not None]
    for e in found:
        if e.get("kernels", 1) >= want:
            return e
    return found[0] if found and stale_ok else None


def save(index, key, entry):
    _user(index)[key] = entry
    try:
        _write_entries(cache_path(), _device_key(index), {key: entry})
    except OSError:
        pass   # a read-only home: keep the choice for this process


# ------------------------------------------------------------------------------------------
# cudnn-frontend graphs
_HANDLES: dict = {}


def _handle(index):
    h = _HANDLES.get(index)
    if h is None:
        with torch.cuda.device(index):
            h = _HANDLES[index] = _frontend().create_handle()
    return h


_BOUND: dict = {}     # device index -> the stream its handle was last set to


def _bound_handle(index):
    """The device's handle, set to PyTorch's current stream (set_stream only when that changed)."""
    h = _handle(index)
    stream = torch._C._cuda_getCurrentRawStream(index)
    if _BOUND.get(index) != stream:
        _frontend().set_stream(handle=h, stream=stream)
        _BOUND[index] = stream
    return h, stream


def _dtype(dtype):
    dt = _frontend().data_type
    return {torch.float32: dt.FLOAT, torch.float16: dt.HALF, torch.bfloat16: dt.BFLOAT16}[dtype]


def is_channels_last(t) -> bool:
    """Is t a 4-D or 5-D tensor in channels-last order (NHWC / NDHWC, or KRSC for a filter)? A tensor with one
    channel or one spatial element (a 1x1 filter) is dense in both orders; there the strides PyTorch gives a
    channels-last tensor decide (ndtorch.to_channels_last, .to(memory_format=...)): channel stride 1 with one
    channel, last-dim stride C with one spatial element."""
    if t.dim() not in (4, 5):
        return False
    fmt = torch.channels_last if t.dim() == 4 else torch.channels_last_3d
    if not t.is_contiguous(memory_format=fmt):
        return False
    if not t.is_contiguous():
        return True
    if t.shape[1] > 1:                                  # one spatial element
        return t.stride(-1) == t.shape[1]
    return t.stride(1) == 1 and prod(t.shape[2:]) > 1  # one channel


def to_channels_last(t):
    """t in channels-last order with explicit channels-last strides (also for one channel, where
    .contiguous(memory_format=...) keeps channel-first strides because both orders are dense)."""
    if t.dim() not in (4, 5) or is_channels_last(t):
        return t
    fmt = torch.channels_last if t.dim() == 4 else torch.channels_last_3d
    return torch.empty_like(t, memory_format=fmt).copy_(t)


def _strides(shape, cl=False):
    if cl and len(shape) in (4, 5):
        out, s = [0] * len(shape), shape[1]
        out[1] = 1
        for i in range(len(shape) - 1, 1, -1):
            out[i] = s
            s *= shape[i]
        out[0] = s
        return out
    s, out = 1, []
    for n in reversed(shape):
        out.append(s)
        s *= n
    return out[::-1]


def out_shape(pass_, a_shape, b_shape, padding, dilation):
    if pass_ == "forward":
        return (a_shape[0], b_shape[0], *(s + 2 * p - d * (k - 1) for s, p, d, k in
                                           zip(a_shape[2:], padding, dilation, b_shape[2:])))
    if pass_ == "input_grad":       # in_size from grad_out: s_in = s_out - 2p + d(k-1)
        return (a_shape[0], b_shape[1], *(s - 2 * p + d * (k - 1) for s, p, d, k in
                                           zip(a_shape[2:], padding, dilation, b_shape[2:])))
    kernel = tuple((s + 2 * p - o) // d + 1 for s, p, o, d in zip(a_shape[2:], padding, b_shape[2:], dilation))
    return (b_shape[1], a_shape[1], *kernel)


def workspace_cap(index):
    """Largest workspace a plan may use: 5% of the GPU's memory, between 64 MiB and 1 GiB."""
    total = torch.cuda.get_device_properties(index).total_memory
    return int(min(max(0.05 * total, 64 << 20), 1 << 30))


def _graph(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, plan=None, cl=False):
    """A graph for one pass with either one saved plan (engine and knobs) or every plan the mode allows
    within the workspace cap. Returns (graph, A, B, Y)."""
    cudnn = _frontend()
    io = _dtype(dtype)
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT,
                      compute_data_type=cudnn.data_type.FLOAT, handle=_handle(index))
    A = g.tensor(dim=list(a_shape), stride=_strides(a_shape, cl), data_type=io)
    B = g.tensor(dim=list(b_shape), stride=_strides(b_shape, cl), data_type=io)
    conf = dict(padding=list(padding), stride=[1] * len(padding), dilation=list(dilation),
                compute_data_type=cudnn.data_type.FLOAT)
    if pass_ == "forward":
        Y = g.conv_fprop(image=A, weight=B, **conf)
    elif pass_ == "input_grad":
        Y = g.conv_dgrad(loss=A, filter=B, **conf)
    else:
        Y = g.conv_wgrad(image=A, loss=B, **conf)
    y_shape = out_shape(pass_, a_shape, b_shape, padding, dilation)
    Y.set_output(True).set_dim(list(y_shape)).set_stride(_strides(y_shape, cl)).set_data_type(io)
    g.validate()
    g.build_operation_graph()
    if plan is None:
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.B, cudnn.heur_mode.FALLBACK])
        note = cudnn.numerical_note
        deselect = [note.NONDETERMINISTIC] if det else []
        if mode == "exact":
            deselect += [note.TENSOR_CORE, note.DOWN_CONVERT_INPUTS, note.REDUCED_PRECISION_REDUCTION]
        if deselect:
            g.deselect_numeric_notes(deselect)
        g.deselect_workspace_greater_than(workspace_cap(index))
        g.check_support()
        g.build_plans(cudnn.build_plan_policy.ALL)
    else:
        kt = cudnn.knob_type
        g.create_execution_plan(int(plan["engine"]), {kt(int(k)): int(v) for k, v in plan["knobs"].items()})
        g.check_support()
        g.build_plans()
    return g, A, B, Y


def _plan_config(g, i):
    """The plan at index i as saved: cuDNN's engine number and every knob setting, plus its name."""
    engine, knobs = g.get_engine_and_knobs_at_index(i)
    return {"engine": int(engine), "knobs": {str(k.value): int(v) for k, v in knobs.items()},
            "name": g.get_plan_name_at_index(i)}


_WORKSPACE: dict = {}   # (device index, raw stream) -> the workspace every cuDNN runner on that stream shares


def _workspace(device, stream, size):
    """One workspace per device and stream, grown to the largest size any runner has needed. Work on one
    stream runs in order, so every runner on it can reuse the same buffer, and it saves an allocation per
    call. Growing frees the old buffer, which the caching allocator only hands out again in stream order."""
    key = (device.index, stream)
    buf = _WORKSPACE.get(key)
    if buf is None or buf.numel() < size:
        _WORKSPACE.pop(key, None)
        buf = _WORKSPACE[key] = torch.empty(size, device=device, dtype=torch.uint8)
    return buf


def _native_execute(graph, h):
    """The frontend's native ordered execute for this graph and handle, with everything it re-derives on every
    call resolved once: (handle, execute, schema, bindings, exec_handle, plan_index). graph.execute() spends ~30 us
    of Python per call on stream/context lookup, binding normalization, and plan resolution, which made eager
    ndtorch convolutions CPU-bound on short steps. False when this graph cannot take the shortcut (a Python engine,
    scalar operands, or a frontend without these internals): then every call uses graph.execute()."""
    try:
        if graph.selected_engine is not None or graph._unrecorded_scalar_uids:
            return False
        schema = graph._prepare_ordered_binding_schema()
        if schema is None:
            return False
        cfg = graph._materialize_backend_plan(graph._plan_index) if graph._plans else None
        cpp = -1 if cfg is None or cfg.cpp_index is None else cfg.cpp_index
        return (h, graph._lowered_graph._execute_ordered, schema, graph._data_bindings,
                graph._backend_exec_handle(h) or 0, cpp)
    except Exception:  # noqa: BLE001  (a frontend that changed its internals: keep the public path)
        return False


class _Runner:
    """A built cuDNN plan for one problem; its workspace is the shared one for the stream (_workspace)."""
    __slots__ = ("graph", "A", "B", "Y", "ws", "y_shape", "uids", "fmt", "fast")

    def __init__(self, graph=None, A=None, B=None, Y=None, y_shape=None, cl=False):
        self.graph, self.A, self.B, self.Y, self.y_shape = graph, A, B, Y, y_shape
        self.fmt = (torch.channels_last if len(y_shape) == 4 else torch.channels_last_3d) if cl else torch.contiguous_format
        self.ws = max(1, graph.get_workspace_size()) if graph is not None else 0
        self.uids = (A.get_uid(), B.get_uid(), Y.get_uid()) if graph is not None else None
        self.fast = None

    def __call__(self, a, b):
        h, stream = _bound_handle(a.device.index)
        ws = _workspace(a.device, stream, self.ws)
        out = torch.empty(self.y_shape, device=a.device, dtype=a.dtype, memory_format=self.fmt)
        f = self.fast
        if f and f[0] is h and a.device.index == torch.cuda.current_device():
            if f[1](f[2], (a, b, out), self.uids, f[3], ws, None, None, None, f[4], f[5]) is None:
                return out                       # launched; anything else falls through to the public path
        self.graph.execute((a, b, out), ws, handle=h, tensor_uids=self.uids)
        if f is None or (f and f[0] is not h):
            self.fast = _native_execute(self.graph, h)     # after a public call, so the plan is built
        return out


class _TritonRunner:
    """ndtorch's Triton forward (or input gradient, as a forward of grad_out) with one tile config."""
    __slots__ = ("pass_", "config", "padding", "dilation", "in_size", "precision")

    def __init__(self, pass_, config, padding, dilation, in_size, precision):
        self.pass_, self.config, self.padding, self.dilation = pass_, tuple(config), padding, dilation
        self.in_size, self.precision = in_size, precision

    def __call__(self, a, b):
        from . import triton_forward as tf
        if self.pass_ == "forward":
            return tf.forward(a, b, None, self.padding, self.dilation, self.config, self.precision)
        return tf.input_grad(a, b, self.in_size, self.padding, self.dilation, self.config, self.precision)


_TRITON_PRECISION = {"exact": "ieee", "tf32": "tf32"}


def triton_candidates(pass_, dtype, mode, a_shape, b_shape, padding=None, dilation=None, cl=False):
    """Tile configs of the Triton kernel worth timing for this problem (empty if it does not apply; the
    kernel reads channels-first tensors only)."""
    if cl or pass_ == "weight_grad" or dtype != torch.float32 or mode not in _TRITON_PRECISION or not _has_triton():
        return []
    from . import triton_forward as tf
    o = b_shape[0] if pass_ == "forward" else b_shape[1]
    nd = len(a_shape) - 2
    c = b_shape[1] if pass_ == "forward" else b_shape[0]
    if not 1 <= nd <= tf.MAX_ND:
        return []
    padding = tuple(padding) if padding is not None else (0,) * nd
    dilation = tuple(dilation) if dilation is not None else (1,) * nd
    # the kernel's input is a (forward: x, input gradient: grad_out); its output is the pass's output
    out_spatial = out_shape(pass_, a_shape, b_shape, padding, dilation)[2:]
    if not tf.offsets_fit(c, tuple(a_shape[2:]), out_spatial):
        return []
    return tf.candidates(o)


def _build(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, plan, cl=False):
    """The runner for a saved plan: Triton {'triton': config} or a cuDNN engine and knobs."""
    if "triton" in plan:
        if cl or not _has_triton():
            raise RuntimeError("Triton is not installed")
        return _TritonRunner(pass_, plan["triton"], padding, dilation,
                             out_shape(pass_, a_shape, b_shape, padding, dilation)[2:], _TRITON_PRECISION[mode])
    with torch.cuda.device(index):
        g, A, B, Y = _graph(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, plan, cl)
    return _Runner(g, A, B, Y, out_shape(pass_, a_shape, b_shape, padding, dilation), cl)


# ------------------------------------------------------------------------------------------
# Measuring
def _time_ms(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def _inputs(pass_, dtype, a_shape, b_shape, device, cl=False):
    g = torch.Generator(device=device).manual_seed(0)
    a = torch.randn(a_shape, device=device, dtype=torch.float32, generator=g).to(dtype)
    b = torch.randn(b_shape, device=device, dtype=torch.float32, generator=g).to(dtype)
    if pass_ != "weight_grad":     # the weight, scaled as an initialized layer's
        b /= (b_shape[1] * int(torch.tensor(b_shape[2:]).prod())) ** 0.5
    return (to_channels_last(a), to_channels_last(b)) if cl else (a, b)


def measure(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, baseline, cl=False):
    """Time every plan and the baseline; return the entry to save: {'plan': config or None, 'ms',
    'baseline_ms', 'plans'}. Running out of GPU memory (at first use, inside a training run) gives
    {'plan': None, 'error': 'out of memory', 'retry': True}: the baseline runs and nothing is saved."""
    try:
        return _measure(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, baseline, cl)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"plan": None, "error": "out of memory", "retry": True}


def _measure(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, baseline, cl=False):
    device = torch.device("cuda", index)
    with torch.cuda.device(index):
        a, b = _inputs(pass_, dtype, a_shape, b_shape, device, cl)
        ref = baseline(a, b)
        t_base = _time_ms(lambda: baseline(a, b), 5)
        entry = {"plan": None, "ms": round(t_base, 4), "baseline_ms": round(t_base, 4), "plans": 0,
                 "kernels": kernels(pass_, mode, cl)}
        cands = []      # (quick ms, plan to save, timed(reps) -> ms or None, result() -> tensor)

        try:
            g, A, B, Y = _graph(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, cl=cl)
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            g = None
        if g is not None:
            out = torch.empty_like(ref)
            h, _ = _bound_handle(index)
            feed = {A: a, B: b, Y: out}
            n = g.get_execution_plan_count()
            entry["plans"] = n

            def cudnn_timed(i):
                def timed(reps):
                    """Median ms of plan i, with its workspace held only while it runs; None if it cannot run."""
                    try:
                        ws = torch.empty(max(1, g.get_workspace_size_plan_at_index(i)), device=device, dtype=torch.uint8)
                        return _time_ms(lambda: g.execute_plan_at_index(feed, ws, i, handle=h), reps)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        return None
                    except Exception:
                        return None
                return timed

            for i in range(n):
                timed = cudnn_timed(i)
                t = timed(1)
                if t is not None and t < 3 * t_base:
                    t = min(t, timed(2) or t)
                if t is not None:
                    cands.append((t, lambda i=i: _plan_config(g, i), timed, lambda: out))

        configs = triton_candidates(pass_, dtype, mode, a_shape, b_shape, padding, dilation, cl)
        entry["triton_configs"] = len(configs)
        for cfg in configs:
            runner = _TritonRunner(pass_, cfg, padding, dilation, tuple(ref.shape[2:]), _TRITON_PRECISION[mode])

            def timed(reps, runner=runner):
                try:
                    return _time_ms(lambda: runner(a, b), reps)
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    return None
                except Exception:       # a tile that does not fit this GPU's registers or shared memory
                    return None

            t = timed(1)
            if t is not None and t < 3 * t_base:
                t = min(t, timed(2) or t)
            if t is not None:
                # the result is recomputed for the accuracy check (the kernel repeats bit for bit), so no
                # config's output stays alive while the others are timed
                cands.append((t, lambda cfg=cfg: {"triton": list(cfg)}, timed, lambda runner=runner: runner(a, b)))

        cands.sort(key=lambda c: c[0])
        best = None
        norm = ref.float().norm().item() or 1.0
        for _, plan, timed, result in cands[:4]:
            t = timed(9)
            if t is None:
                continue
            err = (result().float() - ref.float()).norm().item() / norm
            if err <= _TOLERANCE[mode] and (best is None or t < best[0]):
                best = (t, plan, err)
        t_base = min(t_base, _time_ms(lambda: baseline(a, b), 9))
        entry.update(ms=round(t_base, 4), baseline_ms=round(t_base, 4))
        if best is not None and best[0] < 0.97 * t_base:
            entry.update(plan=best[1](), ms=round(best[0], 4), rel_diff=float(f"{best[2]:.2e}"))
        return entry


# ------------------------------------------------------------------------------------------
# Running
_RUNNERS: dict = {}     # (index, dtype, problem key) -> _Runner, or None for the baseline


def tuning_allowed() -> bool:
    return os.environ.get("NDTORCH_TUNE", "1") != "0"


def resolve(index, pass_, dtype, a_shape, b_shape, padding, dilation, baseline, *, force=False, may_measure=True,
            cl=False):
    """The runner for this problem (None = run the baseline), measuring if there is no saved choice."""
    mode, det = _mode(dtype), _deterministic()
    key = problem_key(pass_, mode, det, a_shape, b_shape, padding, dilation, cl)
    rkey = (index, key)
    if not force and rkey in _RUNNERS:
        return _RUNNERS[rkey]
    with _LOCK:
        stale_ok = not (may_measure and tuning_allowed())
        entry = None if force else lookup(index, key, stale_ok=stale_ok)
        measured = False
        runner = None
        if entry is not None and entry.get("plan"):
            try:
                runner = _build(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, entry["plan"], cl)
            except Exception:
                entry = None            # this cuDNN (or a missing Triton) cannot build the saved plan: measure again
        if entry is None and may_measure and (force or tuning_allowed()):
            entry = measure(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, baseline, cl)
            measured = True
            if entry.get("plan"):
                try:
                    runner = _build(index, pass_, dtype, mode, det, a_shape, b_shape, padding, dilation, entry["plan"], cl)
                except Exception as exc:     # measured but cannot be rebuilt by engine and knobs: keep the baseline
                    entry.update(plan=None, ms=entry["baseline_ms"], rebuild_error=f"{type(exc).__name__}: {str(exc)[:120]}")
            if not entry.get("retry"):
                save(index, key, entry)
        # Cache only a final choice. A stale entry (older candidate set) or a miss found without measuring
        # (may_measure=False, from forward_if_known) would otherwise stop a later gradient pass from measuring.
        current = entry is not None and entry.get("kernels", 1) >= kernels(pass_, mode, cl)
        if measured or current or not tuning_allowed():
            _RUNNERS[rkey] = runner
        return runner


def _baseline(pass_, spec_args, cl=False):
    """ndtorch's fixed choice for this pass (rules.conv_plan), as a function of the pass's two inputs. Channels-last:
    PyTorch's own pass (cuDNN through ATen), which takes that order as it is; the result in channels-last order."""
    from . import conv, rules
    spec, extra = spec_args
    if cl:
        fn = (conv.forward_torch, conv.input_grad_torch, conv.weight_grad_torch)[PASSES.index(pass_)]
        if pass_ == "forward":
            return lambda a, b: to_channels_last(fn(a, b, None, *extra).contiguous(memory_format=_cl_format(a)))
        return lambda a, b: to_channels_last(fn(a, b, *extra).contiguous(memory_format=_cl_format(a)))
    name = rules.conv_plan(spec)[PASSES.index(pass_)]
    op = (conv.conv_forward, conv.conv_input_grad, conv.conv_weight_grad)[PASSES.index(pass_)]
    fn = op.impls[name][0]
    if pass_ == "forward":
        return lambda a, b: fn(a, b, None, *extra)
    return lambda a, b: fn(a, b, *extra)


def _spec(dev_tensor, batch, c_in, c_out, in_size, kernel_size, padding, dilation, dtype):
    from .conv import ConvSpec, _cudnn_flags
    from . import _platform
    return ConvSpec("cuda", _platform.cuda_capability(dev_tensor.device), dtype, batch, c_in, c_out, tuple(in_size),
                    tuple(kernel_size), tuple(padding), tuple(dilation), _cudnn_flags())


_CALL: dict = {}     # hot path: (index, pass, dtype, tf32, deterministic, shapes, padding, dilation) -> callable(a, b)


def _cl_format(t):
    return torch.channels_last if t.dim() == 4 else torch.channels_last_3d


def _run(pass_, a, b, padding, dilation, spec_args, cl=False):
    index = a.device.index if a.device.index is not None else torch.cuda.current_device()
    hot = (index, pass_, a.dtype, torch.backends.cudnn.allow_tf32, _deterministic(), a.shape, b.shape,
           tuple(padding), tuple(dilation), cl)
    fn = _CALL.get(hot)
    if fn is None:
        base = _baseline(pass_, spec_args(), cl)
        runner = resolve(index, pass_, a.dtype, tuple(a.shape), tuple(b.shape), tuple(padding), tuple(dilation), base,
                         cl=cl)
        fn = _CALL[hot] = runner or base
        _KNOWN_MISS.discard(hot)
        _NOGRAD_CALL.pop(hot, None)
    if cl:
        return fn(to_channels_last(a), to_channels_last(b))
    return fn(a.contiguous(), b.contiguous())


_KNOWN_MISS: set = set()   # no-gradient forwards with no saved choice (until one is measured)
_NOGRAD_CALL: dict = {}    # no-gradient forwards through a stale saved choice (never used by gradient passes)


@getattr(torch.compiler, "assume_constant_result", lambda f: f)
def has_known_plan(index, dtype, allow_tf32, deterministic, x_shape, w_shape, padding, dilation) -> bool:
    """For traced (torch.compile) callers: is a measured plan, not the baseline, saved for this forward? Evaluated
    once at trace time from plain values, so it never breaks the graph; the traced code then calls the opaque
    ndtorch::conv_forward op, which finds the same saved plan at run time and never measures."""
    if not (_ENABLED[0] and torch.backends.cudnn.enabled) or not backends():
        return False
    mode = ("tf32" if allow_tf32 else "exact") if dtype == torch.float32 else {torch.float16: "fp16", torch.bfloat16: "bf16"}.get(dtype)
    if mode is None or not 2 <= len(x_shape) - 2 <= 3:
        return False
    entry = lookup(index, problem_key("forward", mode, deterministic, tuple(x_shape), tuple(w_shape),
                                      tuple(padding), tuple(dilation)))
    return bool(entry and entry.get("plan"))


def forward_if_known(x, weight, bias, padding, dilation):
    """A no-gradient forward through the measured plan, if one is already known for this exact problem
    (built in this process, or saved in the user cache or the shipped table); otherwise None and the
    caller runs PyTorch's. Never measures, so inference on new sizes costs nothing. In training the
    gradient forward has measured the shape first, so the no-gradient forwards of the same step
    (Omnipose's symmetry passes) run the same kernel and give the same result."""
    if not (_ENABLED[0] and torch.backends.cudnn.enabled) or torch.compiler.is_compiling():
        return None
    mode = _mode(x.dtype)
    if mode is None or not 2 <= x.dim() - 2 <= 3 or x.dtype != weight.dtype or not backends():
        return None
    if is_channels_last(x) or is_channels_last(weight):
        return None
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    det = _deterministic()
    hot = (index, "forward", x.dtype, torch.backends.cudnn.allow_tf32, det, x.shape, weight.shape,
           tuple(padding), tuple(dilation))
    fn = _CALL.get(hot) or _NOGRAD_CALL.get(hot)
    if fn is None:
        if hot in _KNOWN_MISS:
            return None
        key = problem_key("forward", mode, det, x.shape, weight.shape, padding, dilation)
        entry = lookup(index, key, stale_ok=True)
        if entry is None:
            _KNOWN_MISS.add(hot)
            return None
        if not entry.get("plan"):
            return None                       # saved choice is the baseline: PyTorch's forward
        runner = resolve(index, "forward", x.dtype, tuple(x.shape), tuple(weight.shape), tuple(padding),
                         tuple(dilation), None, may_measure=False)
        if runner is None:
            _KNOWN_MISS.add(hot)
            return None
        # A current entry is the choice a gradient forward would make, so it goes in the shared cache; a stale
        # one only serves no-gradient forwards until a gradient forward measures this problem again.
        current = entry.get("kernels", 1) >= kernels("forward", mode)
        fn = runner
        if current:
            _CALL[hot] = runner
        else:
            _NOGRAD_CALL[hot] = runner
    y = fn(x.contiguous(), weight.contiguous())
    if bias is not None:
        y += bias.view(1, -1, *(1,) * (y.dim() - 2)).to(y.dtype)
    return y


def clear():
    """Forget every built plan and loaded table in this process (the files stay)."""
    _CALL.clear(); _RUNNERS.clear(); _BOUND.clear(); _USER.clear(); _SHIPPED_FOR.clear(); _KNOWN_MISS.clear()
    _NOGRAD_CALL.clear(); _WORKSPACE.clear()


def forward(x, weight, bias, padding, dilation, cl=False):
    y = _run("forward", x, weight, padding, dilation, lambda: (_spec(
        x, x.shape[0], x.shape[1], weight.shape[0], x.shape[2:], weight.shape[2:], padding, dilation, x.dtype),
        (padding, dilation)), cl)
    if bias is not None:
        y += bias.view(1, -1, *(1,) * (y.dim() - 2)).to(y.dtype)
    return y


def input_grad(grad_out, weight, in_size, padding, dilation, cl=False):
    return _run("input_grad", grad_out, weight, padding, dilation, lambda: (_spec(
        grad_out, grad_out.shape[0], weight.shape[1], weight.shape[0], in_size, weight.shape[2:], padding, dilation,
        grad_out.dtype), (in_size, padding, dilation)), cl)


def weight_grad(x, grad_out, kernel_size, padding, dilation, cl=False):
    return _run("weight_grad", x, grad_out, padding, dilation, lambda: (_spec(
        x, x.shape[0], x.shape[1], grad_out.shape[1], x.shape[2:], kernel_size, padding, dilation, x.dtype),
        (kernel_size, padding, dilation)), cl)
