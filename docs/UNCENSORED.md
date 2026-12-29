# Uncensored DeepSeek-V4.1-Flash-1214 (Pure FITQ 2.0 `3.25 bpw` Sidecar — 0% Speed Loss)

StrixFoldQ supports running [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) directly on top of your Pure FITQ 2.0 `3.25 bpw` (`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`) rank caches via **`TF_DS_WEIGHT_OVERRIDE`** (`WEIGHT_OVERRIDE` in `serve.conf`).

Instead of storing a duplicate 216 GiB cache or falling back to slower formats, [`tools/dsv41-hip/build_fitq2_unbound_sidecar.py`](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py) re-quantizes only the modified Unbound v2 tensors back into each layer's **exact FITQ 2.0 Block-128 code** (`fq6` / `plain8` for `wo_b`, `fq4` for `shared_experts.w2`, exact per-expert `fq2p5..fq4` for 29×64 routed experts + `gate.bias`) using Two-Sided Kronecker LDLQ (`beta=2000`), producing a compact **`5.03 GiB`/node sidecar**.

| Property | Value |
| --- | --- |
| **Base Checkpoint** | [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) (untouched on disk) |
| **Pre-built Sidecar (Recommended)** | [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold) (`unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin`) |
| **Unbound Source** | [`nokeepai/DeepSeek-V4.1-Flash-1214-Unbound`](https://huggingface.co/nokeepai/DeepSeek-V4.1-Flash-1214-Unbound) |
| **Sidecar Size** | **`5.03 GiB` per node** (`568` entries: `29` `gate.bias`, `27` `wo_b`, `29` `shared_experts.w2`, and `29 × 64` sparse routed-expert patches) |
| **Decode / Prefill Overhead** | **`0.00%`** (identical FITQ 2.0 codes, word offsets, and kernels) |
| **Extra VRAM / GTT** | **`0 MiB`** (patches tensors in place via variable-offset byte ranges during rank-cache upload) |
| **Mode Switching** | Instant config toggle (`WEIGHT_OVERRIDE=...` on/off; `sf-disk` prefix caches auto-isolate by `override=<id>`) |

---

## Option 1: Download Pre-Built Sidecars (No CUDA GPU Needed)

```bash
hf download akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold \
    --local-dir ~/models/fitq2-325-companion \
    --include "unbound_v2/*" "SHA256SUMS"

# Place inside $BUNDLE/sidecars/ (NEVER inside rank-cache/!):
# On node0 (rank 0):
mkdir -p ~/models/tf-port/fitq2-325/sidecars
cp ~/models/fitq2-325-companion/unbound_v2/rank0of2-fitq2-325-unbound.bin ~/models/tf-port/fitq2-325/sidecars/

# On node1 (rank 1):
mkdir -p ~/models/tf-port/fitq2-325/sidecars
cp ~/models/fitq2-325-companion/unbound_v2/rank1of2-fitq2-325-unbound.bin ~/models/tf-port/fitq2-325/sidecars/
```

> **Important**: Never put extra `rank*of2-*.bin` files inside `rank$RANK/rank-cache/` (`serve_lib.sh` enforces a single cache file there). Always keep sidecars in `$BUNDLE/sidecars/`.

---

## Option 2: Build From Scratch (CUDA Workstation GPU)

[`tools/dsv41-hip/build_fitq2_unbound_sidecar.py`](../tools/dsv41-hip/build_fitq2_unbound_sidecar.py) runs in two steps (~24 minutes on an RTX PRO 6000):

1. **`extract` (on `node0` & `node1`)**: streams only the touched base slices (~4.8 GiB/rank) from Stock `rank{0,1}of2-fitq2-325.bin`.
2. **`build` (on CUDA GPU with `fitq2`)**: applies Stage-1 & Stage-2 Unbound v2 edits with Two-Sided Kronecker LDLQ (`beta=2000`), preserving each routed expert's exact `dn_code`, `down_sign_in`, `down_out_signs`, and `dn_word_off`, and emits variable-offset byte-range patches (`down_streams|patch_offs`, `patch_lens`, `patch_data`) consumed natively by [`weights.zig`](../zig/src/families/dsv41/weights.zig).

*(Because Unbound v2 only patches `layers.*` and never touches `mtp.*`, the sidecar works identically on both legacy Q4-MTP and FITQ 2.0 `fq2`-MTP repacked base caches.)*

---

## Serving Stock vs Unbound v2

In your `serve.conf` on both nodes (keep `BUNDLE` pointing to the same base `fitq2-325` bundle):

```bash
SERVE_NAME=dsv41-fitq2-325-unbound
WEIGHT_OVERRIDE='$BUNDLE/sidecars/rank${RANK}of2-fitq2-325-unbound.bin'
```

Or launch directly with [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh):

```bash
~/llm.sh start 524k --fitq2-unbound   # Pure FITQ 2.0 Unbound v2 sidecar enabled
~/llm.sh start 524k --fitq2           # Unmodified Pure FITQ 2.0 Stock model
```

Both ranks verify `568/568` sidecar entries at startup and include its hash in the `sf-disk` prefix cache namespace, so Stock and Unbound prefix states never collide.
