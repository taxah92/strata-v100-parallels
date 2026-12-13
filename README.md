# strata-v100-parallels

A lean, headless **Linux + NVIDIA CUDA** fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (upstream `v0.2.23` / commit `8db8753d5`, engine `0.1.70`, plus cherry-picked Flash-Next / Volta / CUDA / `serve` / `vision` fixes and optimizations from `v0.2.24`–`v0.2.30`), tailored for **NVIDIA Volta (`sm_70`, Tesla V100)** and **parallel multi-replica serving** of `Qwen3.8-Flash-Next` (1M context, MoE, MTP / DFlash2 speculative decoding, Vision).

Everything not required for a Linux/CUDA server deployment — Desktop GUI (`app/`), Intel SYCL, Apple Metal, AMD HIP, Windows packaging, `Inkling-2-Mini`, `Hy4-Flash`, `strata-split`, and `strata-llama` — has been stripped out so the tree stays compact, fast to build, and easy to maintain.

---

## What This Fork Adds Over Upstream Strata

### 1. Parallel Multi-Replica Serving on Heterogeneous GPUs (e.g. V100 32 GB + V100 16 GB)
- **Pull-based replica scheduler (`replica_pull`)**: incoming requests wait for the first free replica instead of being pinned to a busy card on arrival, with configurable priority routing (`priority`), idle preference (`replica_prefer_idle_s`), and starvation protection (`replica_starve_s`).
- **Shared parent RAM conversation parking (`ParentParkingStore`)**: a single RAM parking pool in the parent server (`replica_parent_parking`) owns parked KV/conversation snapshots across all replicas via zero-copy Linux `memfd` + `mmap` with parallel IPC, prefix-hash supersede, and seamless cross-replica handoff (`peer_reads` exposed in `/metrics` and the web Monitor UI).
- **Shared read-only expert arena (`replica_shared_arena`) + 2 MiB THP shmem**: multiple replicas share one pinned host-RAM expert arena (`memfd` aligned to 2 MiB Transparent Huge Pages, `MADV_HUGEPAGE`), cutting `dTLB` load misses by ~2–3.5× and roughly halving startup time.
- **Dynamic CPU `ExpertPool` borrowing (`replica_dynamic_pool`)**: replicas dynamically borrow idle host CPU workers via a shared memory budget file descriptor instead of statically starving under single-request load.
- **Per-replica elastic VRAM & `standby` mode**: `POST /v1/vram` supports targeting individual replicas with pause/drain and `standby: true` (parks the active conversation to parent RAM and removes the replica from routing while freeing VRAM for external workloads).
- **Elastic GPU vision on a single replica**: `strata-vision` shrinks/regrows only the encoder replica and skips re-encoding when the vision turn is already cached in KV.

### 2. NVIDIA Volta (`sm_70`) Tensor Core (`mma.m8n8k4`) Kernel Suite
All custom `sm_70` kernels are verified with `compute-sanitizer` (`memcheck`/`synccheck`/`initcheck`/`racecheck`) and compiled with zero local/stack spills (`STACK:0 LOCAL:0`), each guarded by an environment kill-switch:
- **Dense & Expert Matmuls**:
  - `Q8_0` Volta TC (`mma.m8n8k4`) prefill GEMM, segmented decode, and `NB=20` `ffn_down_shexp` (`STRATA_SH_DOWN_V70`)
  - `Q6_K` Volta TC (`mma.m8n8k4`) segmented decode & fused W6A16 prefill (`STRATA_DEC_Q6K_V70`, `STRATA_PF_Q6K_V70`)
  - `IQ4_NL` Volta burst `uint4` + `dp4a`/`mma.m8n8k4` down projections
  - Bank-aware `IQ2_S`/`IQ3_XXS` PRMT + persistent Weight-Major MoE (`moe_volta_v70.cu`)
  - Volta TC LM head without VRAM duplication (`vhead_bitplane.cu`)
  - Volta `Q8_0` Hyper-Connections (`fused_gr.cu`)
  - Volta FP16 TC router + top-10 with zero extra weight VRAM (`router_volta_tc.cu`, `STRATA_ROUTER_V70_TC`)
- **Attention, GDN, and KV Streaming**:
  - Volta shared-key `mma.m8n8k4` QSA indexer scorer, 2-pass FP16-bucket compact & multi-CTA QSA top-k (`>135K` context)
  - Volta grouped `8q/CTA` QSA prefill attention & TC decode attention
  - Zero-spill `kv_stream` + QSA/resolve overlap on side streams
  - Register-resident chunked GDN (`gdn_tc.cuh`) & bank-free `BM=32` `i8h_volta.cuh`
- **Speculative Decoding, Batching, and Runtime**:
  - Volta fused `Q4_0` MTP draft head + top-4 and dual `k+v` projections (`mtp_volta_v70.cu`, `STRATA_MTP_V70`) + Zero-D2H adaptive beam tree
  - Volta TC DFlash2 attention/GEMM + pipelined DFlash2 (`STRATA_PIPED_DF2`) + `O(1)` epoch-reset `SuffixDrafter`
  - Volta batch fast-graph unlock (`STRATA_BATCH_FAST_GRAPH`) & dynamic shared VMM `idx_pooled` + lazy 64K-chunk host KV (`--slot-kv-pool-tokens`, `STRATA_SLOT_LAZY_KV`)
  - Zero-overhead control vector (`cvec`) CUDA Graph specialization (`STRATA_VERIFY_CVEC_FUSE`) — `cvec_kernel` is omitted from captured decode graphs on normal requests and re-enabled automatically when `experimental_speed_projection: true` is requested
  - Host-free DMA completion device flag (`raise_flag_dev`, `STRATA_DMA_DEVICE_FLAG`) for `--pcie-mode dma`

---

## Repository Layout

```text
engine/                 CUDA + CPU C++ engine (`strata`) and unit/parity tests
terminal/
  serve/                HTTP OpenAI/Anthropic API server, web Monitor UI, multi-replica scheduler, ParentParkingStore
  strata_control/       Server runtime & GPU/drafting management helpers
  strata_cli/           CLI helpers imported by the server
  tools/vision/         Standalone CUDA/CPU vision encoder (`strata-vision`, zero llama.cpp dependency)
  tools/                Tokenizer (`strata_tokenizer.py`), GGUF helpers, batch/A-B test scripts
  data/                 Draft vocabularies, expert profiles, model fingerprints, settings register
deploy/                 Sanitized 2xV100 config template, systemd units, THP sysctl/tmpfiles, ESP proxy
scripts/build.sh        One-command Release build for `strata` and `strata-vision`
notices/                Third-party notices
LICENSE                 MIT License
```

---

## Requirements

- **OS**: Linux x86_64
- **GPU**: NVIDIA CUDA GPU (tuned for Volta `sm_70` / Tesla V100; other CUDA architectures can be passed via `--arch`)
- **Build toolchain**: CUDA Toolkit 12+, CMake >= 3.24, GCC/G++ (note: on distros with GCC 15 + CUDA 12, install `g++-13` — `scripts/build.sh` auto-detects it)
- **Runtime**: Python 3.10+ (`pip install -r terminal/requirements.txt`)

---

## Quick Start

### 1. Build `strata` and `strata-vision`

```bash
# Default: NVIDIA Volta sm_70 (Tesla V100)
./scripts/build.sh

# Or target another CUDA architecture (e.g. Ampere sm_80 / Ada sm_89 / native):
./scripts/build.sh --arch native
```

Built binaries are placed in `./bin/strata` and `./bin/strata-vision`.

### 2. Install Python Dependencies

```bash
python3 -m pip install -r terminal/requirements.txt
```

### 3. Enable 2 MiB Transparent Huge Pages for `memfd` (Recommended for Multi-Replica)

```bash
sudo cp deploy/strata-thp.conf /etc/tmpfiles.d/strata-thp.conf
sudo systemd-tmpfiles --create /etc/tmpfiles.d/strata-thp.conf
```

### 4. Configure & Run

Copy `deploy/strata-replicas-parent.example.json`, update model/pack/MTP/vision paths and `api_key`, then launch:

```bash
cd terminal
python3 -m serve.server --engine strata --config /path/to/strata-replicas-parent.json --host 127.0.0.1 --port 8079
```

Systemd unit templates are provided in `deploy/strata.service.example` and `deploy/strata-esp-inject.service.example` (optional per-route proxy that injects `"experimental_speed_projection": true` on a separate port).

---

## Running Tests

### C++ CPU / Unit Tests (no GPU required)

```bash
ctest --test-dir build-engine --output-on-failure -R "conversation_|pool_budget|suffix_drafter|arch_defaults|draft_policy|pinned_shared"
```

### Python Server & Multi-Replica / Parent Parking Tests

```bash
cd terminal
python3 -m unittest discover -s serve -p "test_*.py"
```

### GPU Parity Tests (requires free VRAM)

```bash
cmake --build build-engine --target q8_volta_tc_parity q6k_volta_tc_parity router_volta_tc_parity mtp_volta_v70_parity verify_tree_parity -j "$(nproc)"
ctest --test-dir build-engine --output-on-failure -R "volta_tc_parity|mtp_volta_v70_parity|verify_tree_parity"
```

---

## Upstream Attribution & License

This project is derived from [Niko1221/Strata](https://github.com/Niko1221/Strata) (upstream `v0.2.23` `8db8753d5` + selective backports through `v0.2.30` `68d642db`) and is distributed under the **MIT License** (see [`LICENSE`](LICENSE) and [`notices/`](notices/)).
