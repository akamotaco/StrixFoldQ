#!/usr/bin/env python3
"""Zero-dependency unit accuracy & speedup test for gfx1151 Vision WMMA kernels.

Compares scalar reference kernels (tf_ds_vision_linear, tf_ds_vision_attention) against
RDNA3.5 BF16 WMMA kernels (tf_ds_vision_linear_wmma, tf_ds_vision_attention_wmma) compiled
from zig/kernels/hip/dsv41/vision.hip using exact StrixFold build flags.

Uses ONLY Python 3 standard library + ROCm /opt/rocm/lib/libamdhip64.so (no numpy/torch).

Usage:
  # 1) CPU-only compile + ISA/VGPR/LDS/spill/bit_cast static audit (zero GPU touch; safe while LLM runs):
  python3 tools/dsv41-hip/test_vision_wmma.py --compile-only

  # 2) Full GPU accuracy + determinism + speedup benchmark (run when LLM cluster is stopped):
  python3 tools/dsv41-hip/test_vision_wmma.py
  python3 tools/dsv41-hip/test_vision_wmma.py --small-only
"""
from __future__ import annotations

import argparse
import ctypes
import glob
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
KERNEL_DIR = REPO / "zig" / "kernels" / "hip" / "dsv41"
VISION_HIP = KERNEL_DIR / "vision.hip"

HIP_FLAGS = [
    "--offload-arch=gfx1151",
    "--offload-device-only",
    "--no-gpu-bundle-output",
    "-O3",
    "-std=c++20",
    "-fno-gpu-rdc",
    "-mno-wavefrontsize64",
    "-ffp-contract=off",
    "-fno-fast-math",
    "-fdenormal-fp-math=ieee",
    "-D__HIP_PLATFORM_AMD__",
]

_C_STATS_SRC = r"""
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return (uint16_t)(u >> 16u);
}

void fill_bf16_normal(uint16_t* out, size_t n, uint64_t seed, float scale) {
    uint64_t s = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < n; i += 2) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint64_t x1 = s * 0x2545F4914F6CDD1DULL;
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        uint64_t x2 = s * 0x2545F4914F6CDD1DULL;
        double u1 = ((x1 >> 11) * (1.0 / 9007199254740992.0));
        double u2 = ((x2 >> 11) * (1.0 / 9007199254740992.0));
        if (u1 < 1e-12) u1 = 1e-12;
        double r = sqrt(-2.0 * log(u1)) * (double)scale;
        double th = 6.2831853071795864769 * u2;
        out[i] = f32_to_bf16((float)(r * cos(th)));
        if (i + 1 < n) out[i + 1] = f32_to_bf16((float)(r * sin(th)));
    }
}

void compare_bf16(const uint16_t* ref, const uint16_t* got, size_t n,
                  double* out_max, double* out_rmse, double* out_cos, uint64_t* out_bad) {
    double max_abs = 0.0, sq = 0.0, dot = 0.0, nr = 0.0, ng = 0.0;
    uint64_t bad = 0;
    for (size_t i = 0; i < n; ++i) {
        double r = (double)bf16_to_f32(ref[i]);
        double g = (double)bf16_to_f32(got[i]);
        if (!isfinite(g)) { bad++; continue; }
        double d = fabs(r - g);
        if (d > max_abs) max_abs = d;
        sq += d * d;
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    *out_max = max_abs;
    *out_rmse = n ? sqrt(sq / (double)n) : 0.0;
    *out_cos = (nr > 0.0 && ng > 0.0) ? (dot / (sqrt(nr) * sqrt(ng))) : 1.0;
    *out_bad = bad;
}
"""


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    for cand in (f"/opt/rocm/lib/llvm/bin/{name}", f"/opt/rocm/bin/{name}", f"/usr/bin/{name}"):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError(f"Tool not found: {name}")


def compile_and_audit(hsaco_out: Path) -> None:
    src = VISION_HIP.read_text(encoding="utf-8")
    for lineno, line in enumerate(src.splitlines(), 1):
        if ("__builtin_bit_cast" in line or "bit_cast<" in line) and "bitcast-ok:" not in line:
            raise AssertionError(f"{VISION_HIP}:{lineno}: unreviewed bit_cast: {line.strip()}")

    env = os.environ.copy()
    env.pop("HIPCC_COMPILE_FLAGS_APPEND", None)
    env.pop("HIPCC_LINK_FLAGS_APPEND", None)
    hipcc = find_tool("hipcc")
    cmd = [hipcc, *HIP_FLAGS, f"-I{KERNEL_DIR}", "-c", str(VISION_HIP), "-o", str(hsaco_out)]
    subprocess.run(cmd, check=True, env=env)

    objdump = find_tool("llvm-objdump")
    readobj = find_tool("llvm-readobj")
    dis = subprocess.check_output([objdump, "-d", str(hsaco_out)], text=True)
    notes = subprocess.check_output([readobj, "--notes", str(hsaco_out)], text=True)

    meta: dict[str, dict[str, int]] = {}
    cur: dict[str, int] = {}
    cur_name = ""
    for line in notes.splitlines():
        s = line.strip()
        if s.startswith("- ."):
            if cur_name:
                meta[cur_name] = cur
            cur = {}
            cur_name = ""
            s = s[2:].strip()
        if s.startswith(".name:"):
            cur_name = s.split(":", 1)[1].strip()
        else:
            for key in (
                ".vgpr_count",
                ".sgpr_count",
                ".vgpr_spill_count",
                ".sgpr_spill_count",
                ".group_segment_fixed_size",
                ".private_segment_fixed_size",
                ".max_flat_workgroup_size",
                ".wavefront_size",
            ):
                if s.startswith(f"{key}:"):
                    cur[key] = int(s.split(":", 1)[1].strip())
    if cur_name:
        meta[cur_name] = cur

    print(f"[OK] Compiled {VISION_HIP.name} -> {hsaco_out} ({hsaco_out.stat().st_size // 1024} KiB)")
    print("=== Static ISA & Register Audit ===")
    audit_names = (
        "tf_ds_vision_linear_wmma",
        "tf_ds_vision_linear_add_wmma",
        "tf_ds_vision_attention_wmma",
        "tf_ds_vision_linear_w8a8",
        "tf_ds_vision_linear_add_w8a8",
        "tf_ds_vision_attention_i8qk",
        "tf_ds_vision_quant_rht128_row",
        "tf_ds_vision_quant_rht128_1024",
        "tf_ds_vision_rms_norm_rht128_q8",
        "tf_ds_vision_silu_mul_rht128_q8",
        "tf_ds_vision_rope_q8",
        "tf_ds_vision_linear",
        "tf_ds_vision_attention",
    )
    for name in audit_names:
        m = re.search(rf"<{name}>:(.*?)(?=\n[0-9a-f]+ <|\Z)", dis, re.S)
        assert m, f"Missing symbol in HSACO: {name}"
        body = m.group(1)
        km = meta.get(name, {})
        wmma_bf16 = len(re.findall(r"\bv_wmma_f32_16x16x16_bf16\b", body))
        wmma_iu8 = len(re.findall(r"\bv_wmma_i32_16x16x16_iu8\b", body))
        vexp = len(re.findall(r"\bv_exp_f32\w*\b", body))
        mix = len(re.findall(r"\bv_(?:fma|mad)_mix(?:lo|hi)?_f16\b", body))
        scr = len(re.findall(r"\bscratch_(?:load|store)", body))
        bperm = len(re.findall(r"\bds_bpermute\w*\b", body))
        xmask = len(re.findall(r"\brow_xmask\b", body))
        bar = len(re.findall(r"\bs_barrier\b", body))
        flat = len(re.findall(r"\bflat_(?:load|store)\w*\b", body))
        print(
            f"  {name:32s}: vgpr={km.get('.vgpr_count', -1):3d} sgpr={km.get('.sgpr_count', -1):2d} "
            f"lds={km.get('.group_segment_fixed_size', -1):5d}B spill={km.get('.private_segment_fixed_size', -1)} "
            f"bf16={wmma_bf16:2d} iu8={wmma_iu8:2d} v_exp={vexp:2d} xmask={xmask:2d} bperm={bperm:2d} bar={bar} flat={flat} fma_mix={mix}"
        )
        assert mix == 0, f"{name}: isa-lint failed (v_fma_mix*_f16={mix})"
        if any(tag in name for tag in ("wmma", "w8a8", "i8qk", "rht128", "rope_q8")):
            assert km.get(".private_segment_fixed_size", 1) == 0 and scr == 0, f"{name}: unexpected scratch spill"
            assert km.get(".wavefront_size", 0) == 32, f"{name}: expected wave32"
            assert flat == 0, f"{name}: unexpected flat memory ops"
        if "wmma" in name:
            assert wmma_bf16 > 0, f"{name}: expected BF16 WMMA instructions"
        if "w8a8" in name:
            assert wmma_iu8 > 0, f"{name}: expected INT8 WMMA instructions"
            assert km.get(".vgpr_count", 999) <= 120, f"{name}: vgpr={km.get('.vgpr_count')} > 120 (breaks 12 waves/SIMD)"
        if name == "tf_ds_vision_attention_wmma":
            assert vexp == 40 and bperm == 0 and xmask == 96, f"{name}: unexpected softmax/epilogue ISA (xmask={xmask})"
            assert km.get(".vgpr_count", 999) <= 192, f"{name}: vgpr={km.get('.vgpr_count')} > 192 (breaks 8 waves/SIMD)"
        if name == "tf_ds_vision_attention_i8qk":
            assert wmma_iu8 > 0 and wmma_bf16 > 0, f"{name}: expected INT8 QK + BF16 PV WMMA"
            assert vexp == 40 and bperm == 0 and xmask == 96, f"{name}: unexpected softmax/epilogue ISA (xmask={xmask})"
            assert km.get(".vgpr_count", 999) <= 192, f"{name}: vgpr={km.get('.vgpr_count')} > 192 (breaks 8 waves/SIMD)"
    print("[PASS] Static ISA, bit_cast, spill=0, and fma_mix=0 audit passed!")


def build_c_helper(td: Path) -> ctypes.CDLL:
    c_path = td / "bf16_stats.c"
    so_path = td / "bf16_stats.so"
    c_path.write_text(_C_STATS_SRC, encoding="utf-8")
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise FileNotFoundError("No C compiler (cc/gcc/clang) found for bf16 helper")
    subprocess.run([cc, "-O3", "-shared", "-fPIC", str(c_path), "-lm", "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.fill_bf16_normal.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64, ctypes.c_float]
    lib.compare_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64),
    ]
    return lib


def check_gpu_safety(allow_llm: bool) -> None:
    running = subprocess.run(["pgrep", "-x", "tf-dsv41-lanes"], stdout=subprocess.DEVNULL).returncode == 0
    running |= subprocess.run(["pgrep", "-x", "tensorfold-nati"], stdout=subprocess.DEVNULL).returncode == 0
    busy_vals = []
    for p in glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"):
        try:
            busy_vals.append(int(Path(p).read_text().strip()))
        except Exception:
            pass
    gpu_busy = max(busy_vals) if busy_vals else 0
    if running and not allow_llm:
        raise SystemExit(
            "Refusing to run GPU test while StrixFold LLM process is active "
            "(stop LLM first, or pass --allow-llm-running when idle if you accept GPU fault risk)."
        )
    if gpu_busy > 0 and not allow_llm:
        raise SystemExit(f"Refusing to run GPU test while gpu_busy_percent={gpu_busy}% > 0.")


class HipRuntime:
    """Minimal zero-dependency ctypes wrapper over libamdhip64.so."""

    def __init__(self) -> None:
        lib_path = os.environ.get("TF_HIP_LIB", "/opt/rocm/lib/libamdhip64.so")
        self.lib = ctypes.CDLL(lib_path)
        self.lib.hipGetErrorString.restype = ctypes.c_char_p
        self.check(self.lib.hipInit(0), "hipInit")
        self.check(self.lib.hipSetDevice(0), "hipSetDevice")

    def check(self, err: int, what: str) -> None:
        if err != 0:
            msg = self.lib.hipGetErrorString(err)
            raise RuntimeError(f"HIP error {err} ({msg.decode() if msg else '?'}) in {what}")

    def device_name(self) -> str:
        buf = ctypes.create_string_buffer(256)
        self.check(self.lib.hipDeviceGetName(buf, 256, 0), "hipDeviceGetName")
        return buf.value.decode()

    def sync(self) -> None:
        self.check(self.lib.hipDeviceSynchronize(), "hipDeviceSynchronize")

    def malloc(self, nbytes: int) -> int:
        p = ctypes.c_void_p()
        self.check(self.lib.hipMalloc(ctypes.byref(p), ctypes.c_size_t(max(1, nbytes))), f"hipMalloc({nbytes})")
        return int(p.value)

    def free(self, ptr: int) -> None:
        if ptr:
            self.lib.hipFree(ctypes.c_void_p(ptr))

    def upload(self, ptr: int, buf: ctypes.Array) -> None:
        self.check(self.lib.hipMemcpy(ctypes.c_void_p(ptr), ctypes.byref(buf), ctypes.c_size_t(ctypes.sizeof(buf)), 1), "H2D")
        self.sync()

    def download(self, ptr: int, nbytes: int) -> ctypes.Array:
        out = (ctypes.c_ubyte * nbytes)()
        self.sync()
        self.check(self.lib.hipMemcpy(ctypes.byref(out), ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), 2), "D2H")
        return out

    def load_module(self, hsaco: bytes) -> tuple[ctypes.c_void_p, ctypes.Array]:
        img = ctypes.create_string_buffer(hsaco, len(hsaco))
        m = ctypes.c_void_p()
        self.check(self.lib.hipModuleLoadData(ctypes.byref(m), img), "hipModuleLoadData")
        return m, img

    def get_func(self, mod: ctypes.c_void_p, name: str) -> ctypes.c_void_p:
        f = ctypes.c_void_p()
        self.check(self.lib.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()), f"hipModuleGetFunction({name})")
        return f

    def launch(self, func: ctypes.c_void_p, grid: tuple[int, int, int], block: tuple[int, int, int], packed: list) -> None:
        holders = [ctypes.pointer(v) for v in packed]
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(h, ctypes.c_void_p) for h in holders])
        self.check(
            self.lib.hipModuleLaunchKernel(
                func,
                ctypes.c_uint(grid[0]), ctypes.c_uint(grid[1]), ctypes.c_uint(grid[2]),
                ctypes.c_uint(block[0]), ctypes.c_uint(block[1]), ctypes.c_uint(block[2]),
                ctypes.c_uint(0), ctypes.c_void_p(None), arr, ctypes.c_void_p(None),
            ),
            "hipModuleLaunchKernel",
        )

    def time_kernel(self, fn, reps: int) -> float:
        fn()
        self.sync()
        e0, e1 = ctypes.c_void_p(), ctypes.c_void_p()
        self.check(self.lib.hipEventCreate(ctypes.byref(e0)), "hipEventCreate")
        self.check(self.lib.hipEventCreate(ctypes.byref(e1)), "hipEventCreate")
        try:
            self.check(self.lib.hipEventRecord(e0, ctypes.c_void_p(None)), "hipEventRecord")
            for _ in range(reps):
                fn()
            self.check(self.lib.hipEventRecord(e1, ctypes.c_void_p(None)), "hipEventRecord")
            self.sync()
            ms = ctypes.c_float()
            self.check(self.lib.hipEventElapsedTime(ctypes.byref(ms), e0, e1), "hipEventElapsedTime")
            return float(ms.value) / reps
        finally:
            self.lib.hipEventDestroy(e0)
            self.lib.hipEventDestroy(e1)


def run_gpu_tests(hsaco_path: Path, helper: ctypes.CDLL, small_only: bool, iters: int) -> None:
    hip = HipRuntime()
    print(f"\n=== GPU Device: {hip.device_name()} ===")
    mod, _img = hip.load_module(hsaco_path.read_bytes())
    f_lin_ref = hip.get_func(mod, "tf_ds_vision_linear")
    f_lin_wmma = hip.get_func(mod, "tf_ds_vision_linear_wmma")
    f_lin_add_wmma = hip.get_func(mod, "tf_ds_vision_linear_add_wmma")
    f_add_ref = hip.get_func(mod, "tf_ds_vision_add")
    f_att_ref = hip.get_func(mod, "tf_ds_vision_attention")
    f_att_wmma = hip.get_func(mod, "tf_ds_vision_attention_wmma")
    f_q_rht = hip.get_func(mod, "tf_ds_vision_quant_rht128_row")
    f_lin_w8 = hip.get_func(mod, "tf_ds_vision_linear_w8a8")
    f_lin_add_w8 = hip.get_func(mod, "tf_ds_vision_linear_add_w8a8")
    f_rope_ref = hip.get_func(mod, "tf_ds_vision_rope")
    f_rope_q8 = hip.get_func(mod, "tf_ds_vision_rope_q8")
    f_att_i8 = hip.get_func(mod, "tf_ds_vision_attention_i8qk")

    def make_bf16(n: int, seed: int, scale: float) -> ctypes.Array:
        buf = (ctypes.c_uint16 * n)()
        helper.fill_bf16_normal(ctypes.byref(buf), n, seed, scale)
        return buf

    def cmp_bf16(a: ctypes.Array, b: ctypes.Array, n: int) -> tuple[float, float, float, int]:
        mx, rmse, cos = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        bad = ctypes.c_uint64()
        helper.compare_bf16(ctypes.byref(a), ctypes.byref(b), n, ctypes.byref(mx), ctypes.byref(rmse), ctypes.byref(cos), ctypes.byref(bad))
        return float(mx.value), float(rmse.value), float(cos.value), int(bad.value)

    # 1. Linear WMMA vs Scalar Reference
    print("\n--- [1] tf_ds_vision_linear_wmma vs scalar ---")
    lin_cases = [
        ("edge-m1",    1,    128,  32,   True,  1),
        ("edge-m17",   17,   256,  64,   False, 1),
        ("edge-m129",  129,  1024, 1024, True,  2),
        ("small-wqkv", 1518, 3072, 1024, True,  3),
    ]
    if not small_only:
        lin_cases += [
            ("vit-wqkv",   8424, 3072, 1024, True,  iters),
            ("vit-wo",     8424, 1024, 1024, True,  iters),
            ("vit-w1",     8424, 5632, 1024, False, iters),
            ("vit-w2",     8424, 1024, 2816, False, iters),
            ("align-w1",   936,  5120, 9216, True,  iters),
            ("align-w2",   936,  5120, 5120, True,  iters),
        ]

    lin_ms_ref: dict[str, float] = {}
    lin_ms_wmma: dict[str, float] = {}
    for idx, (label, M, O, K, use_bias, reps) in enumerate(lin_cases):
        scale = 1.0 / math.sqrt(K)
        hx = make_bf16(M * K, 100 + idx * 3, scale)
        hw = make_bf16(O * K, 101 + idx * 3, scale)
        hb = make_bf16(O, 102 + idx * 3, 0.1) if use_bias else None

        px = hip.malloc(M * K * 2)
        pw = hip.malloc(O * K * 2)
        pb = hip.malloc(O * 2) if hb is not None else 0
        py_ref = hip.malloc(M * O * 2)
        py_wmma = hip.malloc(M * O * 2)
        py_wmma2 = hip.malloc(M * O * 2)
        try:
            hip.upload(px, hx)
            hip.upload(pw, hw)
            if hb is not None:
                hip.upload(pb, hb)

            def make_args(y_ptr: int) -> list:
                return [
                    ctypes.c_uint64(px), ctypes.c_uint64(pw), ctypes.c_uint64(pb), ctypes.c_uint64(y_ptr),
                    ctypes.c_int32(M), ctypes.c_int32(O), ctypes.c_int32(K),
                ]

            g_ref = ((O + 127) // 128, (M + 127) // 128, 1)
            g_wmma = (((M + 127) // 128) * ((O + 127) // 128), 1, 1)

            t_ref = hip.time_kernel(lambda: hip.launch(f_lin_ref, g_ref, (256, 1, 1), make_args(py_ref)), reps)
            t_wmma = hip.time_kernel(lambda: hip.launch(f_lin_wmma, g_wmma, (256, 1, 1), make_args(py_wmma)), reps)
            hip.launch(f_lin_wmma, g_wmma, (256, 1, 1), make_args(py_wmma2))
            hip.sync()

            ref_b = hip.download(py_ref, M * O * 2)
            wmma_b = hip.download(py_wmma, M * O * 2)
            wmma_b2 = hip.download(py_wmma2, M * O * 2)
            det = bytes(wmma_b) == bytes(wmma_b2)
            max_abs, rmse, cos, bad = cmp_bf16(ref_b, wmma_b, M * O)
            flops = 2.0 * M * O * K
            tf_ref = flops / (t_ref * 1e9)
            tf_wmma = flops / (t_wmma * 1e9)
            lin_ms_ref[label] = t_ref
            lin_ms_wmma[label] = t_wmma
            print(
                f"  {label:11s} [{M:4d}x{O:4d}x{K:4d} bias={int(use_bias)}]: "
                f"ref={t_ref:6.2f}ms ({tf_ref:4.1f}TF) -> wmma={t_wmma:6.2f}ms ({tf_wmma:4.1f}TF) "
                f"[{t_ref/t_wmma:4.2f}x] cos={cos:.6f} max={max_abs:.4g} rmse={rmse:.4g} det={det} bad={bad}"
            )
            assert bad == 0 and det and cos >= 0.9998, f"Linear check failed on {label}"
        finally:
            for p in (px, pw, pb, py_ref, py_wmma, py_wmma2):
                hip.free(p)

    # 1b. Fused Linear+Add WMMA vs Linear+Add reference
    print("\n--- [1b] tf_ds_vision_linear_add_wmma vs linear + add ---")
    add_cases = [("edge-m17", 17, 256, 64, False, 1)]
    if not small_only:
        add_cases += [
            ("vit-wo+add", 8424, 1024, 1024, True, iters),
            ("vit-w2+add", 8424, 1024, 2816, False, iters),
        ]
    for idx, (label, M, O, K, use_bias, reps) in enumerate(add_cases):
        scale = 1.0 / math.sqrt(K)
        hx = make_bf16(M * K, 300 + idx * 4, scale)
        hw = make_bf16(O * K, 301 + idx * 4, scale)
        hb = make_bf16(O, 302 + idx * 4, 0.1) if use_bias else None
        hy0 = make_bf16(M * O, 303 + idx * 4, 0.5)
        px = hip.malloc(M * K * 2)
        pw = hip.malloc(O * K * 2)
        pb = hip.malloc(O * 2) if hb is not None else 0
        ptmp = hip.malloc(M * O * 2)
        py_ref = hip.malloc(M * O * 2)
        py_fus = hip.malloc(M * O * 2)
        py_fus2 = hip.malloc(M * O * 2)
        try:
            hip.upload(px, hx)
            hip.upload(pw, hw)
            if hb is not None:
                hip.upload(pb, hb)
            hip.upload(py_ref, hy0)
            hip.upload(py_fus, hy0)
            hip.upload(py_fus2, hy0)
            g_wmma = (((M + 127) // 128) * ((O + 127) // 128), 1, 1)
            g_add = ((M * O + 255) // 256, 1, 1)

            def lin_args(y_ptr: int) -> list:
                return [
                    ctypes.c_uint64(px), ctypes.c_uint64(pw), ctypes.c_uint64(pb), ctypes.c_uint64(y_ptr),
                    ctypes.c_int32(M), ctypes.c_int32(O), ctypes.c_int32(K),
                ]

            def add_args(x_ptr: int, y_ptr: int) -> list:
                return [ctypes.c_uint64(x_ptr), ctypes.c_uint64(y_ptr), ctypes.c_int64(M * O)]

            # Correctness & determinism (single clean pass from identical initial y0)
            hip.launch(f_lin_wmma, g_wmma, (256, 1, 1), lin_args(ptmp))
            hip.launch(f_add_ref, g_add, (256, 1, 1), add_args(py_ref, ptmp))
            hip.launch(f_lin_add_wmma, g_wmma, (256, 1, 1), lin_args(py_fus))
            hip.launch(f_lin_add_wmma, g_wmma, (256, 1, 1), lin_args(py_fus2))
            hip.sync()
            ref_b = hip.download(py_ref, M * O * 2)
            fus_b = hip.download(py_fus, M * O * 2)
            fus_b2 = hip.download(py_fus2, M * O * 2)
            det = bytes(fus_b) == bytes(fus_b2)
            max_abs, rmse, cos, bad = cmp_bf16(ref_b, fus_b, M * O)

            # Timing: unfused (linear_wmma + add) vs fused (linear_add_wmma)
            def run_unfused() -> None:
                hip.launch(f_lin_wmma, g_wmma, (256, 1, 1), lin_args(ptmp))
                hip.launch(f_add_ref, g_add, (256, 1, 1), add_args(py_ref, ptmp))

            t_unf = hip.time_kernel(run_unfused, reps)
            t_fus = hip.time_kernel(lambda: hip.launch(f_lin_add_wmma, g_wmma, (256, 1, 1), lin_args(py_fus)), reps)
            print(
                f"  {label:11s} [{M:4d}x{O:4d}x{K:4d} bias={int(use_bias)}]: "
                f"unfused={t_unf:5.2f}ms -> fused={t_fus:5.2f}ms [{t_unf/t_fus:4.2f}x] "
                f"cos={cos:.6f} max={max_abs:.4g} rmse={rmse:.4g} det={det} bad={bad}"
            )
            assert bad == 0 and det and cos >= 0.9999 and max_abs == 0.0, f"Fused linear+add mismatch on {label}"
        finally:
            for p in (px, pw, pb, ptmp, py_ref, py_fus, py_fus2):
                hip.free(p)

    # 2. Attention WMMA vs Scalar Reference
    print("\n--- [2] tf_ds_vision_attention_wmma vs scalar ---")
    D = 1024
    HEADS = 16
    att_cases = [
        ("edge-n1",   1,    1),
        ("edge-n17",  17,   1),
        ("edge-n63",  63,   1),
        ("edge-n64",  64,   2),
        ("edge-n65",  65,   2),
        ("edge-n130", 130,  2),
        ("small-512", 512,  3),
        ("mid-1518",  1518, 3),
    ]
    if not small_only:
        att_cases += [
            ("vit-8424", 8424, iters),
            ("vit-9189", 9189, max(1, iters - 1)),
        ]

    att_ms_ref: dict[str, float] = {}
    att_ms_wmma: dict[str, float] = {}
    for idx, (label, N, reps) in enumerate(att_cases):
        hqkv = make_bf16(N * 3 * D, 500 + idx, 0.5)
        pqkv = hip.malloc(N * 3 * D * 2)
        po_ref = hip.malloc(N * D * 2)
        po_wmma = hip.malloc(N * D * 2)
        po_wmma2 = hip.malloc(N * D * 2)
        try:
            hip.upload(pqkv, hqkv)

            def make_att_args(out_ptr: int) -> list:
                return [ctypes.c_uint64(pqkv), ctypes.c_uint64(out_ptr), ctypes.c_int32(N), ctypes.c_int32(D)]

            grid_ref = ((N + 63) // 64, HEADS, 1)
            grid_wmma = ((N + 127) // 128, HEADS, 1)
            t_ref = hip.time_kernel(lambda: hip.launch(f_att_ref, grid_ref, (256, 1, 1), make_att_args(po_ref)), reps)
            t_wmma = hip.time_kernel(lambda: hip.launch(f_att_wmma, grid_wmma, (256, 1, 1), make_att_args(po_wmma)), reps)
            hip.launch(f_att_wmma, grid_wmma, (256, 1, 1), make_att_args(po_wmma2))
            hip.sync()

            ref_b = hip.download(po_ref, N * D * 2)
            wmma_b = hip.download(po_wmma, N * D * 2)
            wmma_b2 = hip.download(po_wmma2, N * D * 2)
            det = bytes(wmma_b) == bytes(wmma_b2)
            max_abs, rmse, cos, bad = cmp_bf16(ref_b, wmma_b, N * D)
            flops = 4.0 * HEADS * N * N * (D // HEADS)
            tf_ref = flops / (t_ref * 1e9)
            tf_wmma = flops / (t_wmma * 1e9)
            att_ms_ref[label] = t_ref
            att_ms_wmma[label] = t_wmma
            print(
                f"  {label:11s} [N={N:4d} H={HEADS} HD=64]: "
                f"ref={t_ref:6.2f}ms ({tf_ref:4.1f}TF) -> wmma={t_wmma:6.2f}ms ({tf_wmma:4.1f}TF) "
                f"[{t_ref/t_wmma:4.2f}x] cos={cos:.6f} max={max_abs:.4g} rmse={rmse:.4g} det={det} bad={bad}"
            )
            assert bad == 0 and det and cos >= 0.9998, f"Attention check failed on {label}"
        finally:
            for p in (pqkv, po_ref, po_wmma, po_wmma2):
                hip.free(p)

    if not small_only and "vit-8424" in att_ms_wmma:
        def proj(lmap: dict[str, float], amap: dict[str, float]) -> tuple[float, float, float]:
            lin = 32.0 * (lmap["vit-wqkv"] + lmap["vit-wo"] + lmap["vit-w1"] + lmap["vit-w2"]) + lmap["align-w1"] + lmap["align-w2"]
            att = 32.0 * amap["vit-8424"]
            return lin, att, lin + att

        r_lin, r_att, r_tot = proj(lin_ms_ref, att_ms_ref)
        w_lin, w_att, w_tot = proj(lin_ms_wmma, att_ms_wmma)
        print("\n=== Projected 1680x1050 (8424 patches, 32 layers + aligner) GPU Compute ===")
        print(f"  Scalar : linear={r_lin:7.1f}ms + attn={r_att:7.1f}ms = {r_tot:7.1f}ms/img  (70 imgs: {r_tot*70/1000:.1f}s)")
        print(f"  WMMA   : linear={w_lin:7.1f}ms + attn={w_att:7.1f}ms = {w_tot:7.1f}ms/img  (70 imgs: {w_tot*70/1000:.1f}s)")
        print(f"  Speedup: linear={r_lin/w_lin:.2f}x | attn={r_att/w_att:.2f}x | total={r_tot/w_tot:.2f}x")

    # 3. W8A8 RHT-128 Linear & Linear+Add vs BF16 WMMA (incl. non-multiple-of-16 tail)
    print("\n--- [3] tf_ds_vision_linear_w8a8 (+ add) vs BF16 WMMA ---")
    w8_cases = [
        ("edge-m1-130", 1,    130,  128,  True,  1),
        ("edge-m17",    17,   256,  128,  False, 1),
        ("small-wqkv",  1518, 3072, 1024, True,  3),
    ]
    if not small_only:
        w8_cases += [
            ("vit-wqkv", 8424, 3072, 1024, True,  iters),
            ("vit-w1",   8424, 5632, 1024, False, iters),
            ("vit-w2",   8424, 1024, 2816, False, iters),
            ("align-w1", 936,  5120, 9216, True,  iters),
        ]
    for idx, (label, M, O, K, use_bias, reps) in enumerate(w8_cases):
        scale = 1.0 / math.sqrt(K)
        hx = make_bf16(M * K, 700 + idx * 4, scale)
        hw = make_bf16(O * K, 701 + idx * 4, scale)
        hb = make_bf16(O, 702 + idx * 4, 0.1) if use_bias else None
        hy0 = make_bf16(M * O, 703 + idx * 4, 0.25)
        px, pw = hip.malloc(M * K * 2), hip.malloc(O * K * 2)
        pb = hip.malloc(O * 2) if hb is not None else 0
        pxi, pxs, pwi, pws = hip.malloc(M * K), hip.malloc(M * 4), hip.malloc(O * K), hip.malloc(O * 4)
        py_bf, py_w8, py_w8_2 = hip.malloc(M * O * 2), hip.malloc(M * O * 2), hip.malloc(M * O * 2)
        py_add_bf, py_add_w8 = hip.malloc(M * O * 2), hip.malloc(M * O * 2)
        try:
            hip.upload(px, hx); hip.upload(pw, hw)
            if hb is not None: hip.upload(pb, hb)
            hip.upload(py_add_bf, hy0); hip.upload(py_add_w8, hy0)
            hip.launch(f_q_rht, (M, 1, 1), (256, 1, 1), [ctypes.c_uint64(px), ctypes.c_uint64(pxi), ctypes.c_uint64(pxs), ctypes.c_int32(M), ctypes.c_int32(K)])
            hip.launch(f_q_rht, (O, 1, 1), (256, 1, 1), [ctypes.c_uint64(pw), ctypes.c_uint64(pwi), ctypes.c_uint64(pws), ctypes.c_int32(O), ctypes.c_int32(K)])
            hip.sync()
            g128 = (((M + 127) // 128) * ((O + 127) // 128), 1, 1)
            bf_args = lambda yp: [ctypes.c_uint64(px), ctypes.c_uint64(pw), ctypes.c_uint64(pb), ctypes.c_uint64(yp), ctypes.c_int32(M), ctypes.c_int32(O), ctypes.c_int32(K)]
            w8_args = lambda yp: [ctypes.c_uint64(pxi), ctypes.c_uint64(pwi), ctypes.c_uint64(pxs), ctypes.c_uint64(pws), ctypes.c_uint64(pb), ctypes.c_uint64(yp), ctypes.c_int32(M), ctypes.c_int32(O), ctypes.c_int32(K)]
            t_bf = hip.time_kernel(lambda: hip.launch(f_lin_wmma, g128, (256, 1, 1), bf_args(py_bf)), reps)
            t_w8 = hip.time_kernel(lambda: hip.launch(f_lin_w8, g128, (256, 1, 1), w8_args(py_w8)), reps)
            hip.launch(f_lin_w8, g128, (256, 1, 1), w8_args(py_w8_2))
            hip.launch(f_lin_add_wmma, g128, (256, 1, 1), bf_args(py_add_bf))
            hip.launch(f_lin_add_w8, g128, (256, 1, 1), w8_args(py_add_w8))
            hip.sync()
            bf_b, w8_b, w8_b2 = hip.download(py_bf, M * O * 2), hip.download(py_w8, M * O * 2), hip.download(py_w8_2, M * O * 2)
            ab_b, aw_b = hip.download(py_add_bf, M * O * 2), hip.download(py_add_w8, M * O * 2)
            det = bytes(w8_b) == bytes(w8_b2)
            mx, rmse, cos, bad = cmp_bf16(bf_b, w8_b, M * O)
            _, _, cos_add, bad_add = cmp_bf16(ab_b, aw_b, M * O)
            tops = (2.0 * M * O * K) / (t_w8 * 1e9)
            print(
                f"  {label:11s} [{M:4d}x{O:4d}x{K:4d}]: bf16={t_bf:5.2f}ms -> w8a8={t_w8:5.2f}ms ({tops:4.1f}TOPS) "
                f"[{t_bf/t_w8:4.2f}x] cos={cos:.6f} add_cos={cos_add:.6f} rmse={rmse:.4g} det={det} bad={bad+bad_add}"
            )
            assert bad == 0 and bad_add == 0 and det and cos >= 0.999 and cos_add >= 0.999, f"W8A8 linear failed on {label}"
        finally:
            for p in (px, pw, pb, pxi, pxs, pwi, pws, py_bf, py_w8, py_w8_2, py_add_bf, py_add_w8):
                hip.free(p)

    # 4. Fused RoPE+Q8 + INT8-QK Attention vs BF16 RoPE + BF16 WMMA Attention
    print("\n--- [4] tf_ds_vision_rope_q8 + tf_ds_vision_attention_i8qk vs BF16 ---")
    i8a_cases = [("edge-n1", 1, 1), ("edge-n65", 65, 2), ("mid-1518", 1518, 3)]
    if not small_only:
        i8a_cases.append(("vit-8424", 8424, iters))
    for idx, (label, N, reps) in enumerate(i8a_cases):
        hqkv = make_bf16(N * 3 * D, 900 + idx, 0.5)
        hcos = (ctypes.c_float * (N * 32))(*[math.cos((i % 32) * 0.1 + (i // 32) * 0.01) for i in range(N * 32)])
        hsin = (ctypes.c_float * (N * 32))(*[math.sin((i % 32) * 0.1 + (i // 32) * 0.01) for i in range(N * 32)])
        pqkv_bf, pqkv_i8 = hip.malloc(N * 3 * D * 2), hip.malloc(N * 3 * D * 2)
        pcos, psin = hip.malloc(N * 32 * 4), hip.malloc(N * 32 * 4)
        pqi, pki, psq, psk = hip.malloc(N * D), hip.malloc(N * D), hip.malloc(N * HEADS * 4), hip.malloc(N * HEADS * 4)
        po_bf, po_i8, po_i8_2 = hip.malloc(N * D * 2), hip.malloc(N * D * 2), hip.malloc(N * D * 2)
        try:
            hip.upload(pqkv_bf, hqkv); hip.upload(pqkv_i8, hqkv); hip.upload(pcos, hcos); hip.upload(psin, hsin)
            g_att = ((N + 127) // 128, HEADS, 1)
            hip.launch(f_rope_ref, ((N * 2 * HEADS * 32 + 1023) // 1024, 1, 1), (256, 1, 1),
                       [ctypes.c_uint64(pqkv_bf), ctypes.c_uint64(pcos), ctypes.c_uint64(psin), ctypes.c_int32(N), ctypes.c_int32(D), ctypes.c_int32(HEADS), ctypes.c_int32(64)])
            hip.launch(f_rope_q8, ((N * 32 + 7) // 8, 1, 1), (256, 1, 1),
                       [ctypes.c_uint64(pqkv_i8), ctypes.c_uint64(pcos), ctypes.c_uint64(psin), ctypes.c_uint64(pqi), ctypes.c_uint64(pki), ctypes.c_uint64(psq), ctypes.c_uint64(psk), ctypes.c_int32(N), ctypes.c_int32(D)])
            hip.sync()
            t_bf = hip.time_kernel(lambda: hip.launch(f_att_wmma, g_att, (256, 1, 1), [ctypes.c_uint64(pqkv_bf), ctypes.c_uint64(po_bf), ctypes.c_int32(N), ctypes.c_int32(D)]), reps)
            i8_args = lambda op: [ctypes.c_uint64(pqi), ctypes.c_uint64(pki), ctypes.c_uint64(pqkv_i8), ctypes.c_uint64(psq), ctypes.c_uint64(psk), ctypes.c_uint64(op), ctypes.c_int32(N), ctypes.c_int32(D)]
            t_i8 = hip.time_kernel(lambda: hip.launch(f_att_i8, g_att, (256, 1, 1), i8_args(po_i8)), reps)
            hip.launch(f_att_i8, g_att, (256, 1, 1), i8_args(po_i8_2))
            hip.sync()
            bf_b, i8_b, i8_b2 = hip.download(po_bf, N * D * 2), hip.download(po_i8, N * D * 2), hip.download(po_i8_2, N * D * 2)
            det = bytes(i8_b) == bytes(i8_b2)
            mx, rmse, cos, bad = cmp_bf16(bf_b, i8_b, N * D)
            print(f"  {label:11s} [N={N:4d}]: bf16={t_bf:6.2f}ms -> i8qk={t_i8:6.2f}ms [{t_bf/t_i8:4.2f}x] cos={cos:.6f} max={mx:.4g} rmse={rmse:.4g} det={det} bad={bad}")
            assert bad == 0 and det and cos >= 0.999, f"I8QK attention failed on {label}"
        finally:
            for p in (pqkv_bf, pqkv_i8, pcos, psin, pqi, pki, psq, psk, po_bf, po_i8, po_i8_2):
                hip.free(p)

    print("\nALL VISION WMMA TESTS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compile-only", action="store_true", help="Compile HSACO and run CPU-only static ISA/spill audit")
    ap.add_argument("--small-only", action="store_true", help="Run only edge + small GPU shapes (<30 MiB)")
    ap.add_argument("--allow-llm-running", action="store_true", help="Override safety block when StrixFold LLM is active")
    ap.add_argument("--iters", type=int, default=3, help="Benchmark repetitions for large shapes (default: 3)")
    ap.add_argument("--hsaco", default="", help="Optional path to keep/reuse compiled HSACO")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        hsaco = Path(args.hsaco) if args.hsaco else (td / "vision.hsaco")
        compile_and_audit(hsaco)
        helper = build_c_helper(td)
        # Quick CPU-only self-test of bf16 helper (zero GPU touch)
        a = (ctypes.c_uint16 * 128)()
        helper.fill_bf16_normal(ctypes.byref(a), 128, 7, 1.0)
        mx, rmse, cos, bad = ctypes.c_double(), ctypes.c_double(), ctypes.c_double(), ctypes.c_uint64()
        helper.compare_bf16(ctypes.byref(a), ctypes.byref(a), 128, ctypes.byref(mx), ctypes.byref(rmse), ctypes.byref(cos), ctypes.byref(bad))
        assert bad.value == 0 and mx.value == 0.0 and abs(cos.value - 1.0) < 1e-12
        print("[PASS] C bf16 stats helper self-test passed (zero external dependencies)!")
        if not args.compile_only:
            check_gpu_safety(args.allow_llm_running)
            run_gpu_tests(hsaco, helper, args.small_only, args.iters)


if __name__ == "__main__":
    main()
