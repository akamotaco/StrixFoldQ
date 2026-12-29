# DeepSeek-V4.1-Flash-1214 (Pure FITQ 2.0 `3.25 bpw`) Setup Guide

This branch (`feat/dsv41-fitq2`) runs **DeepSeek-V4.1-Flash-1214** exclusively on **Pure FITQ 2.0 (`3.25 bpw`)** with **100% native AMD HIP kernels** (`202` kernels, `0` active Triton, `0` active FP8, `0` register spills):

- **Base Quantized Checkpoint**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) (sharded safetensors `model-00001..00055` + Engram `00064..00065`)
- **StrixFold Companion Pack**: [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold)
  - Pure FITQ 2.0 DSpark MTP (`mtp_fq2/rank{0,1}of2-mtp-full-fq2.bin`, `1.89 GiB × 2`, `278` entries, `0` FP8 keys: `fq2` MoE + `fq4` linears)
  - Ready-to-serve Vision tower (`vision/vision.safetensors` `0.90 GiB` + `vision/gate_bias_vl.safetensors`)
  - Optional Pure FITQ 2.0 Unbound v2 sidecar (`unbound_v2/rank{0,1}of2-fitq2-325-unbound.bin`, `5.03 GiB × 2`, see [UNCENSORED.md](UNCENSORED.md))

> Legacy FITQ 1.0 (`model.fitq`) and FITQ 1.5 Pro setups are archived on branches `fitq-1.0` and `fitq-1.5`.

---

## 1. Download Base Shards & Companion Pack (`node1`)

```bash
# 1) Base FITQ 2.0 3.25bpw shards (skip unused BF16 MTP & packed Vision shards 00056..00063, saving 27 GiB)
hf download AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --local-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --exclude "model-00056-*" "model-00057-*" "model-00058-*" "model-00059-*" \
              "model-00060-*" "model-00061-*" "model-00062-*" "model-00063-*"

# 2) Companion Pack (MTP fq2+fq4 + Vision + optional Unbound v2)
hf download akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold \
    --local-dir ~/models/fitq2-325-companion
(cd ~/models/fitq2-325-companion && sha256sum -c SHA256SUMS)
```

---

## 2. Build Native Pure FITQ 2.0 HIP Engine (`node1`)

```bash
# Build the Triton AOT kit once (required by the kit bundler even though 0 Triton kernels launch at runtime)
(cd tools/dsv41-hip/tri && ~/venvs/triton/bin/python aot_build.py \
    ../../../zig/src/families/dsv41/fixtures/launches.json ~/tfp/tri/kit/gfx1151 \
    --extra ../../../zig/src/families/dsv41/fixtures/derived_launches.json --jobs 8)

# Build native HIP binaries + 202-kernel Pure FITQ 2.0 kit
tools/dsv41-hip/zig_build.sh native-hip -Dhip-triton-kit=$HOME/tfp/tri/kit/gfx1151 -Doptimize=ReleaseFast
```

---

## 3. Build TP=2 Rank Caches & Engram Metadata (`node1`)

```bash
BUNDLE=~/models/tf-port/fitq2-325
mkdir -p "$BUNDLE/rank0/rank-cache" "$BUNDLE/rank1/rank-cache" "$BUNDLE/engram" "$BUNDLE/sidecars" "$BUNDLE/vision"

python3 tools/dsv41-hip/build_fitq2_cache.py \
    --in-dir ~/models/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw \
    --out-rank0 "$BUNDLE/rank0/rank-cache/rank0of2-fitq2-325.bin" \
    --out-rank1 "$BUNDLE/rank1/rank-cache/rank1of2-fitq2-325.bin" \
    --mtp-rank0 ~/models/fitq2-325-companion/mtp_fq2/rank0of2-mtp-full-fq2.bin \
    --mtp-rank1 ~/models/fitq2-325-companion/mtp_fq2/rank1of2-mtp-full-fq2.bin \
    --write-engram-json "$BUNDLE/engram/engram_fitq.json"
```

Generate the token map and 524K / 1M RoPE tables (`tools/dsv41-hip/make_rope_tables.py` into `$BUNDLE/ds-kit`):

> Use `524352` rows for `CONTEXT=524288`, or `1048640` rows for `CONTEXT=1048576` (`CONTEXT <= rows - 49`).

---

## 4. Install Multimodal Vision & Optional Unbound v2 Sidecars

```bash
# Vision sidecar (used on node0 for MODALITIES=text_image)
cp ~/models/fitq2-325-companion/vision/vision.safetensors \
   ~/models/fitq2-325-companion/vision/model.safetensors.index.json \
   ~/models/fitq2-325-companion/vision/SHA256SUMS "$BUNDLE/vision/"
mkdir -p "$BUNDLE/ds-kit/vision"
cp ~/models/fitq2-325-companion/vision/gate_bias_vl.safetensors "$BUNDLE/ds-kit/vision/"

# Optional Pure FITQ 2.0 Unbound v2 sidecars (NEVER place inside rank-cache/)
cp ~/models/fitq2-325-companion/unbound_v2/rank0of2-fitq2-325-unbound.bin "$BUNDLE/sidecars/"
cp ~/models/fitq2-325-companion/unbound_v2/rank1of2-fitq2-325-unbound.bin "$BUNDLE/sidecars/"
```

Install Pillow on `node0` (`sudo apt install python3-pil`) so JPEG/WebP/BMP uploads decode alongside PNG.

---

## 5. Sync to `node0` & Deploy

Sync `rank0`, `model`, `ds-kit`, `vision`, `engram`, `sidecars/rank0of2-fitq2-325-unbound.bin`, and `dsv41_token_map.json` to `node0`:

```bash
rsync -a --exclude rank1/ --exclude 'sidecars/rank1*' "$BUNDLE/" node0-lan:models/tf-port/fitq2-325/

C=$(git rev-parse HEAD)
tools/dsv41-hip/deploy_rank0.sh --host local --native zig-out/native-hip --bin-commit "$C" --ds-kit "$BUNDLE/ds-kit"
tools/dsv41-hip/deploy_rank0.sh --host node0-lan --native zig-out/native-hip --bin-commit "$C" --ds-kit "$BUNDLE/ds-kit"
```

---

## 6. Recommended Production `serve.conf` Settings (Pure FITQ 2.0, `524K` / `1M` Pool)

On Linux 7.0+, ensure **`kho=off`** is active in GRUB on both nodes (`CmaFree: 0 kB` in `/proc/meminfo`).

```bash
CONTEXT=524288
POOL=1048576
STREAMS=4
PARALLEL=4
ROUND_ROWS=16
CHUNK_ROWS=2048
PREFILL_CHUNK=8192
DRAFTS=1
GRAPHS=1
PREFILL_SPLIT=256
PREFILL_SPLIT_LARGE=1
MOE_PREFILL_BF16=1
INDEX_APPROX=3
DECODE_DIRECT=1
AUX=hip
HC_INLINE=1
VERIFY_REPORT=0
SPAWN_UNIT=1
MODALITIES=text_image
MAX_IMAGES=1024
MAX_IMAGE_TOKENS=32768
MAX_IMAGE_PIXELS=4294967296
IMAGE_MEMO=4096
IMAGE_ROWS_CACHE_MIB=512
IMAGE_ROWS_BUDGET_MIB=1408
FILL_CUT_IN=8192
FILL_IMAGES=1
HTTP_BODY_LIMIT_MIB=512
THINKING=0
MEMORY_LIMIT_GB=118
MEMORY_RESERVE_GIB=3
PEAK_GIB=110
ENGRAM_AIO=1
ENGRAM_PIN_SCALES=1
ENGRAM_ROW_CACHE_MIB_R0=384
ENGRAM_ROW_CACHE_MIB_R1=512
ENGRAM_APST_KEEP=1
L2_PREFETCH=1

# Agent-safe sampling
TEMPERATURE=0.6
MAX_TOKENS=65536
TOP_K_MAX=56
SEED_RANDOM=1
DRAFT_TEMPERATURE=1.0
LOOP_GUARD=1
SSE_KEEPALIVE=15

# Persistent prefix cache
PROMPT_CACHE_GIB=1.0
PROMPT_DISK_GIB=64
PROMPT_DISK_FLOOR_GIB=32
PROMPT_DISK_QUEUE_MIB=512
PROMPT_DISK_MIN_TOKENS=8192
```

- **Launch shortcuts in `llm.sh`**:
  - `~/llm.sh start 524k --fitq2` (Stock) or `~/llm.sh start 524k --fitq2-unbound` (Unbound v2 sidecar)
  - See [SERVER-OPTIONS.md](SERVER-OPTIONS.md) for all flags and tradeoffs.
- **Why `TEMPERATURE=0.6` + `TOP_K_MAX=56` + `SEED_RANDOM=1` + `DRAFT_TEMPERATURE=1.0`?**
  See [AGENTS.md](AGENTS.md): greedy decoding (`TEMPERATURE=0`) can trigger post-thinking coding/tool-call loops, while `TOP_K_MAX=56` ensures standard OpenAI clients omitting `top_k` auto-default to `20` instead of receiving `HTTP 400`, and `DRAFT_TEMPERATURE=1.0` recovers speculative acceptance (~77% under concurrent load) without altering output tokens.

### 6.1 API-Key HTTP / HTTPS Proxy Setup on `node0` (Once)

Run once from `node1` to install the API-Key reverse proxy (`HTTP :8080` + `TLS 1.3 HTTPS :8443` → `127.0.0.1:18080`) on `node0`:

```bash
# 1. Generate a strong API key and copy it to both node1 and node0
mkdir -p ~/.config/strixfold
[ -s ~/.config/strixfold/api_key ] || python3 -c "import secrets; print('sk-sf-' + secrets.token_urlsafe(32))" > ~/.config/strixfold/api_key
chmod 600 ~/.config/strixfold/api_key
ssh node0-lan "mkdir -p ~/.config/strixfold ~/tfp/bin ~/tfp/tls ~/.config/systemd/user"
scp ~/.config/strixfold/api_key node0-lan:~/.config/strixfold/api_key
scp tools/dsv41-hip/strixfold_https_proxy.py node0-lan:~/tfp/bin/

# 2. Generate a local CA + server certificate (re-signable later via ~/set_node0_ip.sh)
mkdir -p ~/ai/serving
openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=StrixFold-Local-CA" \
    -keyout ~/ai/serving/ca.key -out ~/ai/serving/ca.crt
NODE0_IP=$(ssh -G node0-lan | awk '/^hostname / {print $2; exit}')
openssl req -newkey rsa:2048 -nodes -subj "/CN=${NODE0_IP}" \
    -keyout /tmp/server.key -out /tmp/server.csr
openssl x509 -req -in /tmp/server.csr -CA ~/ai/serving/ca.crt -CAkey ~/ai/serving/ca.key -CAcreateserial \
    -out /tmp/server.crt -days 825 -extfile <(printf "subjectAltName=IP:%s,IP:127.0.0.1,IP:10.42.0.1\n" "$NODE0_IP")
scp /tmp/server.crt /tmp/server.key node0-lan:~/tfp/tls/ && rm -f /tmp/server.crt /tmp/server.key /tmp/server.csr

# 3. Install & start systemd user service on node0 (requires Linger=yes on node0!)
ssh node0-lan 'cat > ~/.config/systemd/user/strixfold-https-proxy.service <<EOF
[Unit]
Description=StrixFold API Key Reverse Proxy (HTTP 8080 + HTTPS 8443 -> 127.0.0.1:18080)
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 %h/tfp/bin/strixfold_https_proxy.py --listen-host 0.0.0.0 --listen-port 8443 --http-port 8080 --upstream-host 127.0.0.1 --upstream-port 18080 --cert %h/tfp/tls/server.crt --key %h/tfp/tls/server.key --api-key-file %h/.config/strixfold/api_key
Restart=always
RestartSec=2

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload && systemctl --user enable --now strixfold-https-proxy.service'
```

Now launch/manage the cluster from `node1` with [`tools/dsv41-hip/llm.sh`](../tools/dsv41-hip/llm.sh) (`~/llm.sh`).

---

## 7. Benchmarks & Credits

- See **[`BENCHMARKS.md`](BENCHMARKS.md)** and **[`FITQ2-ENGINEERING-REPORT.md`](FITQ2-ENGINEERING-REPORT.md)** for full Pure FITQ 2.0 (`3.25 bpw`) verified throughput, latency, memory footprint, and `rocprofv3` kernel profiles.
- **Base model**: [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT)
- **FITQ 2.0 checkpoint**: [`AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw`](https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw) (MIT)
- **StrixFold Companion Pack**: [`akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold`](https://huggingface.co/akamotaco/DeepSeek-V4.1-Flash-1214-FITQ2-3.25bpw-StrixFold)
- **Quantizer**: [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)
