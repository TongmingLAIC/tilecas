"""TileCas cross-layer CUDA / PTX / SASS bridge for single-file run(*args) kernels.

Reuses TileCas's Hopper driver and SASS patching backend in:
  kernelopt/backends/cuda/layer_runtime.py
  kernelopt/backends/cuda/sass_edit.py

Allows any solution.py to:
  1. Inspect/export generated CUDA, PTX, and SASS from a compiled TileLang kernel.
  2. Compile and launch custom or edited CUDA C++ kernels via nvcc + ptxas + CUDA Driver.
  3. Assemble and launch custom or edited PTX kernels via ptxas + CUDA Driver.
  4. Apply verified Hopper SASS patches to a cubin and launch via CUDA Driver.
  5. List scalar and packed PTX sites and assemble cache priority variants for one entry.

Compilation and inspection work offline. Driver initialization is lazy.
"""
from collections import Counter
import ctypes as C
import hashlib
import json
import operator
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading
from typing import Any, Optional, Sequence, Tuple, Union

_CUDA_BACKEND_DIR = Path(__file__).resolve().parent / "kernelopt" / "backends" / "cuda"
if str(_CUDA_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_CUDA_BACKEND_DIR))

from tiled_map import TensorMap  # noqa: E402
import layer_runtime  # noqa: E402
import ptx_cache  # noqa: E402
import sass_edit  # noqa: E402

_DRIVER = None
_KERNEL_CACHE = {}

# Convenient ctypes scalar wrappers for kernel arguments
i32 = C.c_int32
i64 = C.c_int64
u32 = C.c_uint32
u64 = C.c_uint64
f32 = C.c_float
f64 = C.c_double


def _get_driver():
    global _DRIVER
    if _DRIVER is None:
        import torch
        # Ensure PyTorch has initialized the current primary CUDA context.
        torch.empty(1, device="cuda")
        _DRIVER = layer_runtime.Driver()
    return _DRIVER


def tensor_map(tensor, box, *, swizzle=0, promotion=0):
    """Build a by-value CUDA tiled map for the current tensor storage.

    Supply box extents in tensor order, in elements, and swizzle / L2
    promotion in bytes. Hardware coordinates are innermost first.
    Rebuild per invocation. Pass the result directly to CudaKernel.launch
    for a const __grid_constant__ CUtensorMap argument.
    """
    return TensorMap(_get_driver(), tensor, box, swizzle, promotion)


def _tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    return layer_runtime.tool(name)


def _cache_root(cache_dir: Optional[Union[str, Path]] = None) -> Path:
    if cache_dir is not None:
        p = Path(cache_dir)
    else:
        base = os.environ.get("TILELANG_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or ".cache"
        p = Path(base) / "tilecas_cuda"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _run_checked(cmd: Sequence[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        if "C7602" in msg:
            msg += ("\nCheck minimum CTAs in __launch_bounds__, register caps and live WGMMA "
                    "accumulators. Try smaller N slices or fewer outstanding groups.")
        if "too much shared data" in msg:
            msg += ("\nMove large static arrays to aligned extern __shared__ storage. "
                    "Pass its total size as shared_bytes at launch. Dynamic opt-in cannot enlarge static space.")
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{msg[-2000:]}")
    return (proc.stderr or "") + (proc.stdout or "")


def _parse_ptxas_stats(log_text: str) -> dict:
    stats = {"raw": log_text.strip()}
    notes = [line.strip() for line in log_text.splitlines()
             if re.search(r"\(C\d{4}\)|ptxas warning|serialized|potential performance loss", line, re.I)]
    if notes:
        stats["diagnostics"] = notes
    m_reg = re.search(r"Used\s+(\d+)\s+registers", log_text)
    if m_reg:
        stats["registers"] = int(m_reg.group(1))
    for field, pattern in (("stack_bytes", r"(\d+) bytes stack frame"),
                           ("barriers", r"used (\d+) barriers?")):
        m = re.search(pattern, log_text)
        if m:
            stats[field] = int(m[1])
    m_smem = re.search(r"(\d+)\s+bytes\s+smem", log_text)
    if m_smem:
        stats["static_smem_bytes"] = int(m_smem.group(1))
    m_spill = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads", log_text)
    if m_spill:
        stats["spill_store_bytes"] = int(m_spill.group(1))
        stats["spill_load_bytes"] = int(m_spill.group(2))
    return stats


def _entry_stats(path, entry):
    if not path.is_file():
        return {}
    stats = json.loads(path.read_text())
    sections = re.split(r"Compiling entry function '([^']+)'", stats.get("raw", ""))
    if len(sections) == 1:
        return stats
    for name, body in zip(sections[1::2], sections[2::2]):
        if name == entry:
            # Serialization notices often precede all entry resource sections.
            preface = "\n".join(line for line in sections[0].splitlines()
                                if f"function '{entry}'" in line)
            return _parse_ptxas_stats(f"{preface}\nCompiling entry function '{name}'{body}")
    return {}


def _include_dirs():
    root = Path(__file__).resolve().parents[1] / "tilelang"
    cutlass = Path(os.environ.get("TL_CUTLASS_PATH") or root / "3rdparty/cutlass/include")
    templates = Path(os.environ.get("TL_TEMPLATE_PATH") or root / "src")
    if cutlass.is_dir() and templates.is_dir():
        return [str(cutlass), str(templates)]
    try:
        from tilelang.env import CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH
    except ImportError:
        return []
    return [str(d) for d in (CUTLASS_INCLUDE_DIR, TILELANG_TEMPLATE_PATH) if d]


def _template_stamp(dirs):
    # Track local codegen headers without importing the Python compiler.
    if not dirs:
        return []
    root = Path(dirs[-1]) / "tl_templates/cuda"
    headers = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            info = path.stat()
            headers.append((str(path.relative_to(root)), info.st_mtime_ns, info.st_size))
    return headers


def _atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_text(text)
    tmp.replace(path)


def _atomic_write_bytes(path: Path, data: bytes):
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    tmp.replace(path)


def _detect_cuda_entry(source: str) -> str:
    attrs = r"(?:(?:__launch_bounds__|__cluster_dims__)\s*\((?:[^()]|\([^()]*\))*\)\s*)*"
    m = re.search(r"__global__\s+" + attrs + r"void\s+" + attrs + r"([A-Za-z_]\w*)\s*\(", source)
    if not m or m[1] in ("__launch_bounds__", "__cluster_dims__"):
        raise ValueError("Could not detect __global__ kernel entry name; pass entry='...' explicitly.")
    return m.group(1)


def _detect_ptx_entry(ptx: str) -> str:
    m = re.search(r"\.visible\s+\.entry\s+([A-Za-z_$.][\w$.]*)\s*\(", ptx)
    if not m:
        m = re.search(r"\.entry\s+([A-Za-z_$.][\w$.]*)\s*\(", ptx)
    if not m:
        raise ValueError("Could not detect .entry name in PTX; pass entry='...' explicitly.")
    return m.group(1)


class CudaKernel:
    """Loaded CUDA driver kernel compiled from CUDA C++, PTX, or patched Hopper cubin."""

    def __init__(
        self,
        cubin_path: Path,
        entry: str,
        *,
        ptx_path: Optional[Path] = None,
        cu_path: Optional[Path] = None,
        arch: str = "sm_90a",
        shared_bytes: int = 0,
        ptxas_stats: Optional[dict] = None,
        ptxas_flags: Sequence[str] = (),
    ):
        self.cubin_path = Path(cubin_path)
        self.ptx_path = Path(ptx_path) if ptx_path else None
        self.cu_path = Path(cu_path) if cu_path else None
        self.entry = entry
        self.arch = arch
        self.shared_bytes = int(shared_bytes)
        self.ptxas_flags = tuple(ptxas_flags)
        self.ptxas_stats = ptxas_stats or {}
        self._driver = None
        self._module = None
        self._func = None
        self._max_dynamic_smem = 0
        self._map_slots = ()
        self._arg_count = None
        self._arg_bytes = ()
        self._signatures = None
        self._directives = None
        self._constraints = {}
        self._coop_limits = {}
        self._module_owner = None
        self._static_smem = None

    @property
    def signatures(self):
        """Device declarations by symbol. No GPU load required."""
        owner = self._module_owner or self
        if owner._signatures is None:
            ptx = owner.ptx
            owner._directives = ptx_cache.launch_directives(ptx)
            owner._signatures = ptx_cache.module_parameters(ptx)
        return owner._signatures.copy()

    @property
    def launch_directives(self):
        """PTX thread bounds, cluster dimensions and hints for this entry."""
        owner = self._module_owner or self
        if owner._directives is None:
            _ = self.signatures
        return owner._directives.get(self.entry, {}).copy()

    def module_report(self):
        """Offline entry ABI and resource summary without SASS disassembly."""
        path = self.cubin_path.parent / "ptxas.json"
        entries = {}
        for name, params in self.signatures.items():
            stats = _entry_stats(path, name)
            entries[name] = dict(launch=(self._module_owner or self)._directives.get(name, {}).copy(),
                                 parameters=params, argument_bytes=ptx_cache.storage_sizes(params),
                                 resources={k: v for k, v in stats.items() if k != "raw"})
        return entries

    def _ensure_loaded(self):
        if self._func is not None:
            return
        if self.ptx_path:
            params = self.signatures.get(self.entry)
            if params is None:
                raise ValueError(f"Missing PTX entry {self.entry!r}")
            self._constraints = self.launch_directives
            self._arg_bytes = ptx_cache.storage_sizes(params)
            self._arg_count = len(params)
            self._map_slots = ptx_cache.map_slots(params)
        self._driver = _get_driver()
        module, func = C.c_void_p(), C.c_void_p()
        if self._module_owner is None:
            self._driver.module_load(C.byref(module), os.fsencode(self.cubin_path))
        else:
            self._module_owner._ensure_loaded()
            module = self._module_owner._module
        try:
            self._driver.get_function(C.byref(func), module, self.entry.encode())
        except Exception:
            if self._module_owner is None:
                self._driver.module_unload(module)
            raise
        self._module, self._func = module, func

    def for_entry(self, entry, *, shared_bytes=0):
        """Select another function in this exact module. Cache the returned handle."""
        if not isinstance(entry, str) or not entry:
            raise ValueError("Expected an entry name")
        if self.ptx_path and entry not in self.signatures:
            raise ValueError(f"Missing PTX entry {entry!r}")
        stats = _entry_stats(self.cubin_path.parent / "ptxas.json", entry)
        result = CudaKernel(self.cubin_path, entry, ptx_path=self.ptx_path, cu_path=self.cu_path,
                            arch=self.arch, shared_bytes=shared_bytes, ptxas_stats=stats,
                            ptxas_flags=self.ptxas_flags)
        result._module_owner = self._module_owner or self
        return result

    def set_max_dynamic_shared_bytes(self, nbytes: int):
        self._ensure_loaded()
        nbytes = int(nbytes)
        if nbytes > self._max_dynamic_smem:
            # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
            self._driver.attribute(self._func, 8, nbytes)
            self._max_dynamic_smem = nbytes
            self._coop_limits.clear()

    @property
    def ptx(self) -> str:
        if self.ptx_path and self.ptx_path.is_file():
            return self.ptx_path.read_text()
        return ""

    def vector_sites(self, *, width=128) -> dict:
        """List eligible PTX load and store sites for this entry."""
        return ptx_cache.vector_sites(self.ptx, self.entry, width=width)

    def async_sites(self, *, width=128) -> list:
        """Eligible cp.async global sources. Width is the full transfer size in bits."""
        return ptx_cache.async_sites(self.ptx, self.entry, width=width)

    def bulk_sites(self) -> dict:
        """Hopper raw bulk and tiled copies. Rank zero denotes a raw byte transfer."""
        return ptx_cache.bulk_sites(self.ptx, self.entry)

    def pack_sites(self) -> list:
        """Candidate vector accesses before packing. Verify alignment independently."""
        return ptx_cache.pack_sites(self.ptx, self.entry)

    def with_min_blocks_per_sm(self, count):
        """Retarget this PTX entry without changing the launch or other symbols.

        Zero removes the optional .minnctapersm target. Check spill counts
        and measure. This is a compiler hint, not a runtime residency check.
        """
        if not self.ptx_path:
            raise ValueError("Occupancy tuning requires CUDA or PTX input")
        ptx = ptx_cache.retune_min_blocks(self.ptx, self.entry, count)
        return compile_ptx_kernel(ptx, entry=self.entry, arch=self.arch,
                                  shared_bytes=self.shared_bytes, ptxas_flags=self.ptxas_flags,
                                  cache_dir=self.cubin_path.parent.parent)

    def with_l2(self, **hints):
        """Assemble a variant of this entry, retaining launch defaults and flags.

        Pass 'evict_last' or 'evict_first' per direction, or a dict mapping
        zero-based vector_sites() indices to priorities. Unselected sites
        retain their exact PTX. Start every trial from the unedited kernel.
        The default width is 128 bits. Use by_width={bits: selectors} for
        mixed accesses. Inside by_param, indices restart per ABI slot or
        sorted tuple of slots. width="all" combines widths in PTX order.
        by_entry maps distinct symbols to selectors for one assembly.
        Inspect vector_sites(width=bits) first. pack_aligned=[...] asserts
        natural alignment and race freedom for selected pack_sites() indices.
        Cache selectors apply to the resulting instructions.
        bulk=dict(loads=..., stores=..., by_param=...) selects raw bulk
        and tiled copies, independently of width. "default" removes hints.
        """
        if not self.ptx_path:
            raise ValueError("L2 editing requires CUDA or PTX input")
        ptx = ptx_cache.annotate(self.ptx, self.entry, **hints)
        return compile_ptx_kernel(ptx, entry=self.entry, arch=self.arch,
                                  shared_bytes=self.shared_bytes, ptxas_flags=self.ptxas_flags,
                                  cache_dir=self.cubin_path.parent.parent)

    def sass(self) -> str:
        return layer_runtime.disassemble(self.cubin_path)

    def sass_instructions(self) -> dict:
        return sass_edit.instructions(self.sass(), self.entry)

    def compare(self, parent):
        """Offline comparison with the parent entry, including control fields."""
        if self.arch != parent.arch:
            raise ValueError("Compare entries compiled for the same architecture")
        result = sass_edit.compare_instructions(parent.sass_instructions(), self.sass_instructions(), self.arch)
        for name, kernel in (("parent", parent), ("candidate", self)):
            result[name] = dict(entry=kernel.entry, shared_bytes=kernel.shared_bytes,
                                launch=kernel.launch_directives,
                                resources={k: v for k, v in kernel.ptxas_stats.items() if k != "raw"})
        return result

    def inspect(self, *, summary=False, threads=None, shared_bytes=None) -> dict:
        """Static single-entry report. Hopper residency ceilings omit placement limits."""
        ptx = self.ptx
        sites = ptx_cache.access_sites(ptx, self.entry, combined=summary) if ptx else {}
        opcodes = Counter()
        decoded = self.sass_instructions()
        for instruction, *_ in decoded.values():
            words = instruction.split()
            op = words[int(words[0].startswith("@"))]
            if not summary or "MMA" in op or "BAR" in op or op.startswith((
                "LD", "ST", "UTMA", "TMA", "UBLKCP", "BLKCP", "ELECT", "FENCE.", "SYNCS", "SHFL", "REDUX", "MUFU", "BRA",
                "HFMA", "HMUL", "HADD", "HMNMX", "PRMT", "MOVM", "F2F", "CALL", "WARPGROUP", "FMNMX", "ISETP", "FFMA", "FADD")):
                opcodes[op] += 1
        stats = {k: v for k, v in self.ptxas_stats.items() if k != "raw"}
        params = self.signatures.get(self.entry) if ptx else None
        info = dict(entry=self.entry, cubin=str(self.cubin_path), resources=stats,
                    instructions=len(decoded), opcodes=dict(opcodes.most_common()),
                    parameters=params, map_slots=ptx_cache.map_slots(params) if ptx else None,
                    **sass_edit.memory_schedule(decoded, self.arch))
        if ptx:
            info["launch"] = self.launch_directives
        if "cp.async.bulk." in ptx:
            bulk = self.bulk_sites()
            if summary:
                counts = Counter((direction, x["rank"], tuple(x["params"]), x["hinted"])
                                 for direction, records in bulk.items() for x in records)
                info["bulk_counts"] = [dict(direction=d, rank=r, params=list(p), hinted=h, count=n)
                                       for (d, r, p, h), n in counts.items()]
            else:
                info["bulk_sites"] = bulk
        if "cp.async." in ptx:
            copies = self.async_sites(width="all")
            if summary:
                counts = Counter((x["width"], tuple(x["params"])) for x in copies)
                info["eligible_async"] = [dict(width=w, params=list(p), count=n)
                                          for (w, p), n in counts.items()]
            else:
                info["async_sites"] = copies
        if summary:
            del info["global_accesses"]
            counts = Counter((direction, x["width"], tuple(x["params"]))
                             for direction, items in sites.get("all", {}).items() for x in items)
            info["eligible_ptx"] = [
                dict(direction=d, width=w, params=list(params), count=count)
                for (d, w, params), count in counts.items()
            ]
        else:
            info["vector_sites"] = sites.pop(128, None)
            info["smaller_sites"] = {w: v for w, v in sites.items() if any(v.values())}
        if threads is not None and self.arch in ("sm_90", "sm_90a"):
            dynamic = self.shared_bytes if shared_bytes is None else shared_bytes
            if type(threads) is not int or not 1 <= threads <= 1024 or type(dynamic) is not int or dynamic < 0:
                raise ValueError("Use 1..1024 threads and nonnegative dynamic shared bytes")
            warps = (threads + 31) // 32
            limits = dict(ctas=32, warps=64 // warps)
            if regs := stats.get("registers"):
                limits["registers"] = 65536 // (warps * ((regs + 7) // 8) * 256)
            if stats:
                total = dynamic + stats.get("static_smem_bytes", 0)
                limits["shared"] = 228 * 1024 // (total + 1024)
            info["hopper_bounds"] = dict(threads=threads, dynamic_smem_bytes=dynamic,
                ctas_by_limit=limits, max_resident_warps=warps * min(limits.values()),
                needs_smem_opt_in=total > 48 * 1024 if stats else None)
            # Optimistic budgets, ignoring scheduler partitioning, barriers
            # and register reallocation. Include the next occupancy step.
            resident = min(limits.values())
            info["hopper_bounds"]["limiting"] = [k for k, v in limits.items() if v == resident]
            if resident < min(limits["ctas"], limits["warps"]):
                goal = resident + 1
                info["hopper_bounds"]["next_cta_budget"] = dict(
                    ctas=goal, registers_per_thread=min(255, 8 * (65536 // (goal * warps * 256))),
                    total_shared_bytes_per_cta=(228 * 1024 // goal) - 1024)
        return info

    def _prepare_shared(self, shared_bytes):
        smem = self.shared_bytes if shared_bytes is None else operator.index(shared_bytes)
        if not 0 <= smem < 2**31:
            raise ValueError("Expected a nonnegative int32 dynamic shared memory size")
        self._ensure_loaded()
        if smem > self._max_dynamic_smem:
            if self._static_smem is None:
                # CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES. Works without ptxas logs.
                size = C.c_int()
                self._driver.get_attribute(C.byref(size), 1, self._func)
                self._static_smem = size.value
            if smem + self._static_smem > 48 * 1024:
                self.set_max_dynamic_shared_bytes(smem)

        return smem

    @staticmethod
    def _dimensions(shape):
        if not 1 <= len(shape) <= 3:
            raise ValueError(f"Expected one to three launch dimensions, got {shape}")
        return (tuple(map(operator.index, shape)) + (1, 1))[:3]

    def _block(self, block):
        bx, by, bz = self._dimensions(block)
        threads = bx * by * bz
        if not (bx > 0 and by > 0 and 0 < bz <= 64 and threads <= 1024):
            raise ValueError(f"{self.entry} invalid block {block}. Check dimensions and total threads.")
        required = self._constraints.get("reqntid")
        if required and required != (bx, by, bz):
            raise ValueError(f"{self.entry} requires block {required}, got {block}")
        limit = self._constraints.get("maxntid")
        if limit and threads > limit[0] * limit[1] * limit[2]:
            raise ValueError(f"{self.entry} block {block} exceeds .maxntid {limit}")
        return bx, by, bz

    def cooperative_capacity(self, block, *, shared_bytes=None):
        """Maximum resident CTAs for grid sync, queried in the current CUDA context.

        This loads the kernel and configures dynamic shared memory. Call only
        at runtime, in the same context used for launch. A zero result means
        the device cannot run this configuration. Cluster launches are separate.
        """
        smem = self._prepare_shared(shared_bytes)
        return self._cooperative_limit(self._block(block), smem)

    def _cooperative_limit(self, dims, smem):
        if self._constraints.get("explicitcluster") or "reqnctapercluster" in self._constraints:
            raise ValueError("Cooperative capacity requires a non-cluster kernel")
        bx, by, bz = dims
        threads = bx * by * bz
        key = (threads, smem)
        if key not in self._coop_limits:
            self._coop_limits[key] = self._driver.cooperative_limit(self._func, threads, smem)
        return self._coop_limits[key]

    def launch(
        self,
        grid: Tuple[int, int, int],
        block: Tuple[int, int, int],
        args: Sequence[Any],
        *,
        shared_bytes: Optional[int] = None,
        stream=None,
        cooperative: bool = False,
    ):
        """Launch on the current or provided stream with optional grid sync support.

        For a cooperative kernel set cooperative=True and launch a grid no
        larger than cooperative_capacity(). No grid dimensions are adjusted.
        """
        import torch

        if type(cooperative) is not bool:
            raise TypeError("cooperative must be a boolean")
        smem = self._prepare_shared(shared_bytes)
        gx, gy, gz = self._dimensions(grid)
        bx, by, bz = self._block(block)

        if not (0 < gx < 2**31 and 0 < gy <= 65535 and 0 < gz <= 65535):
            raise ValueError(f"{self.entry} invalid grid {grid}. Flatten large y/z ranges onto x.")
        cluster = self._constraints.get("reqnctapercluster")
        if cluster and (gx % cluster[0] or gy % cluster[1] or gz % cluster[2]):
            raise ValueError(f"{self.entry} grid {grid} must be divisible by cluster {cluster}")
        if cooperative:
            capacity = self._cooperative_limit((bx, by, bz), smem)
            if gx * gy * gz > capacity:
                raise ValueError(f"{self.entry} cooperative grid {grid} exceeds {capacity} resident CTAs. "
                                 "Use a smaller grid with full input coverage or a multi-launch reduction.")

        if self._arg_count is not None and len(args) != self._arg_count:
            raise TypeError(f"{self.entry} expects {self._arg_count} arguments, got {len(args)}. "
                            "See inspect()['parameters'] for the device ABI.")
        c_vals = []
        for slot, a in enumerate(args):
            if isinstance(a, TensorMap):
                if self.ptx_path and slot not in self._map_slots:
                    raise TypeError(f"{self.entry} argument {slot} is not an aligned by-value tensor map")
                c_vals.append(a.value)
            elif isinstance(a, torch.Tensor):
                c_vals.append(C.c_void_p(a.data_ptr()))
            elif isinstance(a, C._SimpleCData):
                c_vals.append(a)
            elif isinstance(a, bool):
                c_vals.append(C.c_uint8(int(a)))
            elif isinstance(a, int):
                c_vals.append(C.c_int32(a))
            elif isinstance(a, float):
                c_vals.append(C.c_float(a))
            else:
                raise TypeError(f"Unsupported kernel argument type: {type(a)}")

            # cuLaunchKernel reads the declared slot width from each address.
            need = self._arg_bytes[slot] if self._arg_bytes else None
            if need and C.sizeof(c_vals[-1]) < need:
                raise TypeError(f"{self.entry} argument {slot} needs {need} bytes. "
                                "Use explicit ctypes widths and check kernel.signatures.")
        if self._map_slots and any(i >= len(c_vals) or C.sizeof(c_vals[i]) != 128 for i in self._map_slots):
            raise TypeError(f"{self.entry} requires 128-byte values at ABI slots {self._map_slots}")
        ptrs = (C.c_void_p * len(c_vals))(*(C.addressof(v) for v in c_vals))
        cu_stream = torch.cuda.current_stream().cuda_stream if stream is None else int(stream)
        if cooperative:
            self._driver.launch_cooperative(self._func, int(gx), int(gy), int(gz), int(bx), int(by), int(bz),
                                            smem, cu_stream, ptrs)
            return
        self._driver.launch(self._func, int(gx), int(gy), int(gz), int(bx), int(by), int(bz),
                            smem, cu_stream, ptrs, None)

    __call__ = launch


def compile_cuda_kernel(
    source: Union[str, Path],
    entry: Optional[str] = None,
    *,
    arch: str = "sm_90a",
    compile_flags: Sequence[str] = (),
    ptxas_flags: Sequence[str] = (),
    fast_math: bool = False,
    include_tilelang: bool = True,
    shared_bytes: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    cache_hints: Optional[dict] = None,
) -> CudaKernel:
    """Compile CUDA C++ to PTX and CUBIN. Load via the CUDA driver on launch.

    cache_hints accepts the same selectors as CudaKernel.with_l2 and
    assembles only the edited version. Raw PTX is shared across variants.
    """
    src_text = Path(source).read_text() if isinstance(source, Path) else str(source)
    kernel_entry = entry or _detect_cuda_entry(src_text)
    flags = [compile_flags] if isinstance(compile_flags, str) else list(compile_flags)
    pflags = shlex.split(ptxas_flags) if isinstance(ptxas_flags, str) else list(ptxas_flags)
    dirs = _include_dirs() if include_tilelang else []
    stamp = _template_stamp(dirs) if "#include" in src_text and "tl_templates" in src_text else []
    standard = "-std=c++20" if stamp else "-std=c++17"
    key_obj = dict(kind="cuda", standard=standard, src=src_text, includes=dirs, headers=stamp, arch=arch,
                   flags=flags, fast_math=bool(fast_math),
                   include_tilelang=bool(include_tilelang))
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:20]
    root = _cache_root(cache_dir).resolve()
    mem_key = (root, digest, kernel_entry, int(shared_bytes), tuple(pflags), repr(cache_hints))
    if mem_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[mem_key]

    croot = root / f"cu_{digest}"
    croot.mkdir(parents=True, exist_ok=True)
    cu_path = croot / "kernel.cu"
    ptx_path = croot / "kernel.ptx"
    cubin_path = croot / "kernel.cubin"
    stats_path = croot / "ptxas.json"

    if not ptx_path.is_file():
        _atomic_write_text(cu_path, src_text)
        nvcc_cmd = [_tool("nvcc"), standard, f"-arch={arch}", "--ptx", "-lineinfo", "-w"]
        for directory in dirs:
            nvcc_cmd.extend(["-I", directory])
        if fast_math:
            nvcc_cmd.append("--use_fast_math")
        for opt in flags:
            nvcc_cmd.extend(shlex.split(opt))
        tmp_ptx = croot / f"kernel.{os.getpid()}.{threading.get_ident()}.ptx"
        nvcc_cmd.extend([str(cu_path), "-o", str(tmp_ptx)])
        _run_checked(nvcc_cmd)
        tmp_ptx.replace(ptx_path)

    # Share nvcc output across assembler flag and policy sweeps.
    if cache_hints is not None or pflags:
        k = compile_ptx_kernel(ptx_path, entry=kernel_entry, arch=arch, ptxas_flags=pflags,
                               shared_bytes=shared_bytes, cache_dir=root, cache_hints=cache_hints)
        result = CudaKernel(k.cubin_path, kernel_entry, ptx_path=k.ptx_path, cu_path=cu_path,
                            arch=arch, shared_bytes=shared_bytes, ptxas_stats=k.ptxas_stats, ptxas_flags=pflags)
        _KERNEL_CACHE[mem_key] = result
        return result

    if not cubin_path.is_file():
        tmp_cubin = croot / f"kernel.{os.getpid()}.{threading.get_ident()}.cubin"
        ptxas_cmd = [_tool("ptxas"), f"-arch={arch}", "-v", *pflags, str(ptx_path), "-o", str(tmp_cubin)]
        plog = _run_checked(ptxas_cmd)
        _atomic_write_text(stats_path, json.dumps(_parse_ptxas_stats(plog), indent=2))
        tmp_cubin.replace(cubin_path)

    stats = _entry_stats(stats_path, kernel_entry)
    k = CudaKernel(cubin_path, kernel_entry, ptx_path=ptx_path, cu_path=cu_path,
                   arch=arch, shared_bytes=shared_bytes, ptxas_stats=stats, ptxas_flags=pflags)
    _KERNEL_CACHE[mem_key] = k
    return k


def compile_cuda_family(body: str, variants: dict, *, preamble: str = "", shared_bytes=0, **options):
    """Compile a small family of named CUDA specializations into one module.

    Put includes and common declarations in preamble. Each copy of body
    gets its own namespace. Use extern "C" and @entry@ for the device
    symbol, @NAME@ for each integer parameter. variants maps symbol names
    to parameter dicts. shared_bytes may be a scalar or a dict by symbol.
    Cache the returned handles at the caller, keyed by static configuration.
    """
    if not isinstance(variants, dict) or not variants:
        raise ValueError("Provide a nonempty mapping of CUDA symbols to parameters")
    if re.search(r"^\s*#\s*include\b", body, re.M):
        raise ValueError("Put all includes in the shared preamble")
    marker = re.compile(r"@([A-Za-z_][A-Za-z_0-9]*)@")
    keys = set(marker.findall(body))
    if "entry" not in keys:
        raise ValueError('Use extern "C" __global__ void @entry@(...) in body')
    keys.remove("entry")
    sizes = shared_bytes if isinstance(shared_bytes, dict) else dict.fromkeys(variants, shared_bytes)
    if sizes.keys() != variants.keys() or any(type(n) is not int or n < 0 for n in sizes.values()):
        raise ValueError("Expected nonnegative dynamic shared bytes for every symbol")
    hints = options.get("cache_hints")
    if hints is not None and (not isinstance(hints, dict) or set(hints) != {"by_entry"} or
                              not isinstance(hints["by_entry"], dict) or hints["by_entry"].keys() - variants.keys()):
        raise ValueError("Use cache_hints=dict(by_entry=...) with family symbols")
    units = [preamble]
    for symbol, values in variants.items():
        if not isinstance(symbol, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol):
            raise ValueError(f"Invalid CUDA family symbol {symbol!r}")
        if not isinstance(values, dict) or values.keys() != keys or any(type(v) is not int for v in values.values()):
            raise ValueError(f"Expected integer values for {sorted(keys)} in {symbol}")
        fields = dict(values, entry=symbol)
        code = marker.sub(lambda m: str(fields[m[1]]), body)
        units.append(f"namespace tilecas_variant_{symbol} {{\n{code}\n}}")
    first = next(iter(variants))
    base = compile_cuda_kernel("\n".join(units), entry=first, shared_bytes=sizes[first], **options)
    missing = variants.keys() - base.signatures.keys()
    if missing:
        raise ValueError(f"Missing family entries {sorted(missing)}. Check extern C linkage.")
    return {name: base if name == first else base.for_entry(name, shared_bytes=sizes[name]) for name in variants}


def compile_ptx_kernel(
    ptx_source: Union[str, Path],
    entry: Optional[str] = None,
    *,
    arch: str = "sm_90a",
    ptxas_flags: Sequence[str] = (),
    shared_bytes: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    cache_hints: Optional[dict] = None,
) -> CudaKernel:
    """Assemble PTX via ptxas with optional CudaKernel.with_l2 selectors."""
    ptx_text = Path(ptx_source).read_text() if isinstance(ptx_source, Path) else str(ptx_source)
    kernel_entry = entry or _detect_ptx_entry(ptx_text)
    pflags = shlex.split(ptxas_flags) if isinstance(ptxas_flags, str) else list(ptxas_flags)
    if cache_hints is not None:
        ptx_text = ptx_cache.annotate(ptx_text, kernel_entry, **cache_hints)
    key_obj = dict(kind="ptx", ptx=ptx_text, arch=arch, pflags=pflags)
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:20]
    root = _cache_root(cache_dir).resolve()
    mem_key = (root, digest, kernel_entry, int(shared_bytes))
    if mem_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[mem_key]

    croot = root / f"ptx_{digest}"
    croot.mkdir(parents=True, exist_ok=True)
    ptx_path = croot / "kernel.ptx"
    cubin_path = croot / "kernel.cubin"
    stats_path = croot / "ptxas.json"

    if not cubin_path.is_file():
        _atomic_write_text(ptx_path, ptx_text)
        tmp_cubin = croot / f"kernel.{os.getpid()}.{threading.get_ident()}.cubin"
        ptxas_cmd = [_tool("ptxas"), f"-arch={arch}", "-v", *pflags, str(ptx_path), "-o", str(tmp_cubin)]
        plog = _run_checked(ptxas_cmd)
        _atomic_write_text(stats_path, json.dumps(_parse_ptxas_stats(plog), indent=2))
        tmp_cubin.replace(cubin_path)

    stats = _entry_stats(stats_path, kernel_entry)
    k = CudaKernel(cubin_path, kernel_entry, ptx_path=ptx_path, arch=arch,
                   shared_bytes=shared_bytes, ptxas_stats=stats, ptxas_flags=pflags)
    _KERNEL_CACHE[mem_key] = k
    return k


def patch_sass_kernel(
    parent_cubin: Union[str, Path],
    entry: str,
    edits: Sequence[dict],
    *,
    arch: str = "sm_90a",
    shared_bytes: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
) -> CudaKernel:
    """Apply verified Hopper SASS edits (swap/stall) to a parent cubin and load via CUDA Driver."""
    parent = Path(parent_cubin)
    pbytes = parent.read_bytes()
    key_obj = dict(kind="sass", parent_sha=hashlib.sha256(pbytes).hexdigest(),
                   entry=entry, edits=list(edits), arch=arch)
    digest = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:20]
    root = _cache_root(cache_dir).resolve()
    mem_key = (root, digest, entry, int(shared_bytes))
    if mem_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[mem_key]

    croot = root / f"sass_{digest}"
    croot.mkdir(parents=True, exist_ok=True)
    out_cubin = croot / "kernel.patched.cubin"
    if not out_cubin.is_file():
        tmp_cubin = croot / f"kernel.{os.getpid()}.{threading.get_ident()}.cubin"
        sass_edit.patch(parent, tmp_cubin, entry, arch, list(edits), layer_runtime.disassemble)
        tmp_cubin.replace(out_cubin)

    k = CudaKernel(out_cubin, entry, arch=arch, shared_bytes=shared_bytes)
    _KERNEL_CACHE[mem_key] = k
    return k


def compile_tilelang_kernel(
    tl_kernel,
    *,
    entry: Optional[str] = None,
    arch: str = "sm_90a",
    fast_math: Optional[bool] = None,
    compile_flags: Optional[Sequence[str]] = None,
    ptxas_flags: Optional[Sequence[str]] = None,
    shared_bytes: int = 0,
    cache_dir: Optional[Union[str, Path]] = None,
    cache_hints: Optional[dict] = None,
) -> CudaKernel:
    """Build a launchable device entry directly, skipping disassembly.

    Supply the device ABI, launch dimensions and shared memory explicitly.
    This does not execute the JIT host wrapper or its preprocessing.
    """
    cuda_src = tl_kernel.get_kernel_source()
    entry = entry or _detect_cuda_entry(cuda_src)
    options = layer_runtime.jit_options(tl_kernel)
    if fast_math is not None:
        options["fast_math"] = fast_math
    if compile_flags is not None:
        options["compile_flags"] = compile_flags
    if ptxas_flags is not None:
        options["ptxas_flags"] = ptxas_flags
    k = compile_cuda_kernel(cuda_src, entry=entry, arch=arch, include_tilelang=True,
                            shared_bytes=shared_bytes, cache_dir=cache_dir,
                            cache_hints=cache_hints, **options)
    if not re.search(r"\.entry\s+" + re.escape(entry) + r"\s*\(", k.ptx):
        raise ValueError(f"Missing exported PTX entry {entry!r}")
    return k


def export_tilelang_kernel(
    tl_kernel,
    *,
    entry: Optional[str] = None,
    arch: str = "sm_90a",
    fast_math: Optional[bool] = None,
    compile_flags: Optional[Sequence[str]] = None,
    out_dir: Optional[Union[str, Path]] = None,
) -> dict:
    """Recompile a named or first detected TileLang entry for CUDA/PTX/SASS inspection.

    Unless overridden, use the JIT's math setting and device compile flags.
    """
    k = compile_tilelang_kernel(tl_kernel, entry=entry, arch=arch, fast_math=fast_math,
                                compile_flags=compile_flags)
    entry = k.entry
    cuda_src = k.cu_path.read_text()
    sass_text = k.sass()
    prototype = re.search(r"\b" + re.escape(entry) + r"\s*\(([^()]*)\)\s*[;{]", cuda_src)
    abi = dict(cuda_parameters=prototype[1].strip() if prototype else None,
               ptx_parameters=ptx_cache.parameter_decls(k.ptx, entry), launch=k.launch_directives)
    info = dict(
        **abi,
        entry=entry,
        cuda_source=cuda_src,
        ptx_source=k.ptx,
        sass_source=sass_text,
        cu_path=str(k.cu_path),
        ptx_path=str(k.ptx_path),
        cubin_path=str(k.cubin_path),
        ptxas_stats=k.ptxas_stats,
    )
    if out_dir is not None:
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "kernel.cu").write_text(cuda_src)
        (od / "kernel.ptx").write_text(k.ptx)
        (od / "kernel.sass").write_text(sass_text)
        shutil.copyfile(k.cubin_path, od / "kernel.cubin")
        (od / "meta.json").write_text(json.dumps({
            "entry": entry, "arch": arch, "ptxas_stats": k.ptxas_stats, **abi
        }, indent=2) + "\n")
    return info


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a CUDA or PTX entry offline without launching")
    parser.add_argument("source", type=Path, help="CUDA C++ (.cu) or PTX (.ptx)")
    parser.add_argument("--entry", help="symbol name, required for macro-generated entries")
    parser.add_argument("--arch", default="sm_90a")
    parser.add_argument("--cache-dir", type=Path)

    def _index_keys(obj):
        result = {}
        for key, value in obj:
            if re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))*", key):
                key = tuple(map(int, key.split(","))) if "," in key else int(key)
            if key in result:
                raise ValueError(f"Duplicate cache selector {key!r}")
            result[key] = value
        return result

    parser.add_argument("--cache-hints", type=lambda s: json.loads(s, object_pairs_hook=_index_keys),
                        help="PTX cache selectors as JSON, use comma-separated slots for pointer joins")
    parser.add_argument("--min-blocks-per-sm", type=int,
                        help="set this entry's PTX residency hint, 0 removes the hint")
    parser.add_argument("--threads", type=int, help="total threads per block for Hopper resource ceilings")
    parser.add_argument("--shared-bytes", type=int, default=0, help="dynamic shared bytes per block")
    parser.add_argument("--fast-math", action="store_true", help="match nvcc --use_fast_math")
    parser.add_argument("--ptxas-flag", action="append", default=[], help="repeat as needed, e.g. --ptxas-flag=-O2")
    parser.add_argument("--parent-entry", help="parent symbol for --compare, defaults to candidate entry")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", type=Path, help="compare entry instruction words with parent CUDA or PTX")
    mode.add_argument("--async-sites", choices=("all", "32", "64", "128"), help="cp.async global sources")
    mode.add_argument("--bulk-sites", action="store_true", help="raw bulk and tiled copies by direction")
    mode.add_argument("--packs", action="store_true", help="adjacent scalar groups eligible for aligned packing")
    mode.add_argument("--module", action="store_true", help="show all PTX entry ABIs and ptxas resources")
    mode.add_argument("--summary", action="store_true", help="compact opcodes and PTX site counts")
    mode.add_argument("--sites", choices=("all", "8", "16", "32", "64", "128"), help="eligible PTX loads and stores")
    opts = parser.parse_args()
    if opts.parent_entry and not opts.compare:
        parser.error("--parent-entry requires --compare")
    if opts.cache_hints is not None and not isinstance(opts.cache_hints, dict):
        parser.error("--cache-hints requires a JSON object")
    compile_source = compile_ptx_kernel if opts.source.suffix == ".ptx" else compile_cuda_kernel
    if opts.fast_math and compile_source is compile_ptx_kernel:
        parser.error("--fast-math only applies to CUDA C++")
    flags = dict(fast_math=True) if opts.fast_math else {}
    kernel = compile_source(opts.source, entry=opts.entry, arch=opts.arch, cache_dir=opts.cache_dir,
                            cache_hints=opts.cache_hints, shared_bytes=opts.shared_bytes,
                            ptxas_flags=opts.ptxas_flag, **flags)
    if opts.min_blocks_per_sm is not None:
        kernel = kernel.with_min_blocks_per_sm(opts.min_blocks_per_sm)
    if opts.compare:
        build_parent = compile_ptx_kernel if opts.compare.suffix == ".ptx" else compile_cuda_kernel
        parent = build_parent(opts.compare, entry=opts.parent_entry or kernel.entry, arch=opts.arch,
                              cache_dir=opts.cache_dir, shared_bytes=opts.shared_bytes,
                              ptxas_flags=opts.ptxas_flag, **(flags if build_parent is compile_cuda_kernel else {}))
        report = kernel.compare(parent)
    elif opts.module:
        report = kernel.module_report()
    elif opts.async_sites:
        report = kernel.async_sites(width="all" if opts.async_sites == "all" else int(opts.async_sites))
    elif opts.bulk_sites:
        report = kernel.bulk_sites()
    elif opts.packs:
        report = kernel.pack_sites()
    elif opts.sites:
        report = kernel.vector_sites(width="all" if opts.sites == "all" else int(opts.sites))
    else:
        report = kernel.inspect(summary=opts.summary, threads=opts.threads)
    print(json.dumps(report, indent=2))
