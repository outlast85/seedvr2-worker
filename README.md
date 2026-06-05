# SeedVR2 Upscale Worker

A production-tuned Python worker that polls a job-manager API for video
upscale jobs, runs [SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
on an RTX 5090, muxes the original audio back in, and uploads the result to
Vercel Blob.

Built for a generative-video SaaS — pulls 480p AI-generated clips and turns
them into clean 1080p deliverables in **~4m 29s per 10s clip**.

- Single GPU (RTX 5090, 32 GB Blackwell)
- CLI-per-job architecture (no persistent inference server)
- Resilient against manager outages: retry-until-success registration,
  background heartbeat, exponential-backoff completion reports
- Two modes: `api` (poll loop) and `manual` (one-shot local file)

---

## The production config, in one sentence

**FP8-mixed 7B + batch=61 + tile=1024 + SageAttention 2.** Everything else
in this README explains why that exact stack — and not the slightly faster
variants — is what runs in production.

The flags are baked into [`seedvr2-worker.py`](./seedvr2-worker.py) inside
`run_seedvr2()`. A standalone CLI version with the same flags lives in
[`configs/example-call.sh`](./configs/example-call.sh) for benchmarking
without the worker loop.

---

## Why these specific numbers — the measurements

Everything below is measured on the same rig (RTX 5090, 32 GB Blackwell
`sm_120`, PyTorch 2.11+cu130, Python 3.12, Linux). Not projections, not
vendor claims. Actual wall-clock runs.

### 480p → 1080p, 10-second clip

| Config                                                          | Time      |
| --------------------------------------------------------------- | --------- |
| **Production worker (FP8-mixed 7B, batch=61, SA2, tile=1024)**  | **4m 29s**|
| Same but `--vae_decode_tile_size 1536`                          | 4m 23s    |
| Same but SageAttention 3 instead of SA2                         | 4m 27s    |
| Same + `compile_vae` (first run, includes autotune)             | 6m 29s    |
| Same + `compile_vae` (cache hit)                                | 6m 29s    |
| FP16 7B + `compile_dit` + `compile_vae` (cached)                | 5m 24s    |
| Persistent ComfyUI server pattern, same lean config             | 4m 21s    |

The production winner is ~6 seconds slower than the speed-record (`tile=1536`)
config. That trade is intentional. See the next section.

### 480p → 4K, 10-second clip

| Config                                                | Time   | Peak VRAM | Notes                          |
| ----------------------------------------------------- | ------ | --------- | ------------------------------ |
| `--resolution 2160 --batch_size 9`, tile=1024         | ~17 min| ~27.7 GB  | Assembly step can OOM in CPU RAM, not VRAM — kill idle ComfyUI servers and verify swap headroom before launching |

---

## Why `tile=1024` and not `tile=1536` (the headroom math)

The 5090 has **32,607 MiB total VRAM**. At `batch_size=61, 1080p` output,
peak VRAM during VAE decode is:

| Phase             | `tile=1024` | `tile=1536`             |
| ----------------- | ----------- | ----------------------- |
| VAE encoding      | 16.7 GB     | 16.7 GB                 |
| DiT diffusion     | 30.0 GB     | 30.0 GB                 |
| **VAE decoding (peak)** | **30.1 GB** | **32.0 GB ← right at the cliff** |

`tile=1536` saves ~6 seconds (2.3 %) and leaves **~600 MB** of headroom.
`tile=1024` saves nothing on the clock but leaves **~2.5 GB** of headroom.

For a long-running worker that processes thousands of clips with varied
content, that headroom buys:
- protection against content variance (some clips bias decoder activations
  higher than synthetic benchmarks suggest)
- protection against driver drift (Blackwell drivers have shipped regressions
  that pushed VRAM use up by hundreds of MB without warning)
- one extra OOM-restart-cost amortized across ~250 successful jobs

6 seconds × 1000 jobs = 100 minutes saved per day on the fast tile.
One OOM restart costs ~5 minutes of clean shutdown + warmup + replay.
Twenty OOMs a day and the speed config loses.

In production: pick the safer tile.

---

## Why `batch_size=61` and not `121` (the OOM cliff)

Community guides for SeedVR2 on the 4090 frequently cite `batch_size=121`.
Those numbers are from the **GGUF Q4 model**, not FP8-mixed.

`batch=121` on FP8-mixed 7B **OOMs at 30.49 GB during decode**, even with
tiled VAE. The CLI exits non-zero, the worker reports failure, and the
job goes back to the queue.

`batch=61` is the largest batch size that fits the 32 GB ceiling for
FP8-mixed 7B at 1080p output with all offloads disabled — and it's a valid
SeedVR2 batch (the CLI enforces the `4n+1` rule: 1, 5, 9, 13, ... 61, 121).

The next valid step down (`57`) would mean more batch transitions
end-to-end, costing ~10 % wall-clock time.

---

## Why FP8-mixed 7B and not FP16 7B (compile can't save it)

FP16 7B looks attractive: it's the "higher-quality" model, and PyTorch's
`compile_dit` flag is supposed to speed up the diffusion loop. We measured
the full compile-cache-warm pipeline:

- FP16 forces `batch=21` instead of `batch=61` → 12 batch transitions vs 4.
- `compile_dit` first run: ~10 minutes of autotune even with
  `mode=default` + `dynamic=False`.
- `compile_dit` cache hit: still 5m 24s end-to-end.

FP8-mixed 7B (batch=61, no compile) hits 4m 23s without any of that warmup.
The compile speedup cannot make up for 3× more batch transitions.

Two extra traps we hit so you don't have to:
- `compile_mode=max-autotune` spiked VRAM past 30 GB during autotune → OOM.
  Use `default` or `max-autotune-no-cudagraphs` if you ever turn compile on.
- `compile_dynamic=True` exploded compile time to **30+ minutes** for FP16
  DiT. Use `False` since our shapes are fixed.

FP16 only wins on quality, not speed. For AIGC sources, FP8-mixed quality
is indistinguishable to the eye.

There's also a model-naming gotcha: **pure FP8 7B** (without `_mixed_block35_fp16`
in the name) has known artifacts. The variant that fixes this keeps block 35
in FP16. Don't drop the `mixed_block35_fp16` suffix.

---

## Why CLI-per-job and not a persistent inference server

The persistent-server pattern saves about **2–5 seconds per job** (1.5 %)
versus spawning the CLI fresh each time. We measured 4m 21s on a persistent
server vs 4m 23s on a one-shot CLI invocation.

That 1.5 % is not worth the operational tax:

- **Fresh CUDA context each run** = no fragmentation accumulation across
  long-running processes. SeedVR2's memory pattern in particular has slow
  fragmentation that the persistent variant has to be restarted periodically
  to clear anyway.
- **Persistent inductor cache** via `TORCHINDUCTOR_CACHE_DIR` still gives
  the ~3–5 s compile reuse, even without keeping the process alive.
- **Crash isolation**: a bad input can't poison the next job. With the
  persistent server, a single corrupt source can leave the process in a
  state where it OOMs on every subsequent call until restarted.
- **Trivial to operate**: the worker is a single Python process under
  systemd. No watchdog, no `cache_model` state machine, no restart-on-leak
  logic.
- **Trivial multi-GPU**: spawn a second worker bound to `cuda:1`. Done.

The persistent-server pattern only starts to win when:
- daily throughput exceeds ~1000 clips (5 s × 1000 = 1.5 hr/day matters)
- `compile_dit` is enabled (the long autotune amortizes only in a
  long-running process)

Neither is true here.

---

## What we tested and rejected (don't waste time re-trying)

Real measurements, not vibes:

- **SageAttention 3** — only 2 s faster than SA2 for this workload. SA3
  helps attention compute, but VAE decode dominates and bypasses SeedVR2's
  attention dispatcher (uses diffusers' vanilla SDPA).
- **`compile_vae`** — adds 90+ seconds first-run autotune, **zero** end-to-end
  win in single-clip CLI mode. Cache hit gave **identical** time
  (Run 1 = Run 2 = 6:29). Only helps inside a persistent server.
- **`compile_dit` on FP8-mixed** — plastic-look regression. Do not enable.
- **Untiled VAE decode at batch=61** — needs 5 GB more than the 32 GB
  ceiling. Tiled with `tile=1024` fits comfortably; `tile=2048` OOMs.
- **`uniform_batch_size`** — adds compute on the padded last batch with
  no measurable quality win at 1080p output.
- **`input_noise_scale` / `latent_noise_scale > 0`** — buffer overhead;
  only useful for sources with severe compression-grid artifacts.
- **`wavelet_adaptive` color** — heavier than `lab` for marginal quality
  on AIGC sources.
- **GGUF Q4_K_M** — community claims it's faster on the 4090; on Blackwell
  it's generally slower (FP8 hits native tensor cores, GGUF dequantizes
  per-block). Driver 580 has a 23× GGUF regression on the 5090.

---

## Common mistakes to avoid

- **`batch_size=1`** → broken frames (violates the 4n+1 rule in spirit).
  If you need a small batch, use 5.
- **`batch_size=8`** or any non-(4n+1) — the CLI rejects with
  *"must follow 4n+1: 1, 5, 9, 13, 17, 21, ..."*. A lot of internet advice
  wrongly suggests 8.
- **Using the FP8 7B model** (without `_mixed_block35_fp16`) → known
  artifacts. The mixed variant fixes this.
- **`cache_model=True` with `offload_device=none`** → invalid combo;
  `cache_model` requires CPU offload. For one-shot CLI, use
  `cache_model=False` + `offload=none`.
- **Audio loss surprise** — `inference_cli.py` decodes to frames and
  re-encodes from frames, with zero audio handling. The worker mux step
  uses `-map 1:a:0?` so silent inputs still produce a valid output instead
  of failing the whole job. Don't drop the `?`.

---

## Architecture

```
                          ┌─────────────────────────┐
                          │   Job Manager API       │
                          │   (Vercel-hosted)       │
                          └────────┬────────────────┘
                                   │ poll, register,
                                   │ heartbeat, complete
                                   ▼
┌──────────────────────────────────────────────────────────────┐
│  seedvr2-worker.py (this repo)                               │
│                                                              │
│   1. Poll /api/videogen/pending                              │
│   2. Download source video (Vercel Blob URL)                 │
│   3. Spawn SeedVR2 inference_cli.py with production flags    │
│   4. ffmpeg mux original audio onto upscaled video           │
│   5. PUT result to Vercel Blob                               │
│   6. PATCH /api/videogen/{id}/complete                       │
│                                                              │
│   Background: heartbeat thread (every 15s) prevents the      │
│   manager from marking the worker dead during a job.         │
└──────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
                          ┌─────────────────────────┐
                          │   Vercel Blob           │
                          │   upscale/output/{id}   │
                          └─────────────────────────┘
```

### Resilience features

- **Retry-until-success registration** — the manager's seedvr2 endpoint
  may not exist when the worker first boots. Exponential backoff up to
  60 s, never crashes the process.
- **Background heartbeat thread** — POSTs every 15 s while a job is being
  processed. Prevents the manager from re-queueing the job on a "stuck
  worker" timeout.
- **Job-level timeout (12 min)** — checked before upscale and before
  upload. If the rig hangs, the job fails fast rather than disappearing.
- **3-retry completion report** — exponential backoff on the final
  PATCH. An orphaned successful upload that fails to report is the
  worst failure mode; we make it loud.
- **Download size cap (200 MB)** — checked both via `Content-Length`
  and streamed bytes. Prevents disk-fill from a misbehaving manager.
- **Pre-flight checks** — refuse to start if the SeedVR2 CLI, the model
  weights, or the Python binary are missing. Fail fast = systemd doesn't
  burn its restart counter.

---

## Setup

### Prerequisites

- NVIDIA RTX 5090 (32 GB) with CUDA 13.x driver (we use `nvidia-driver-590-open`)
- PyTorch 2.11 + cu130 in a conda or virtualenv environment
- [SeedVR2 VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler)
  cloned with the FP8-mixed 7B weights downloaded
- ffmpeg with libx264
- SageAttention 2 installed (`pip install sageattention`)

### Install

```bash
git clone https://github.com/outlast85/seedvr2-worker.git
cd seedvr2-worker
pip install -r requirements.txt
cp .env.example .env
# Fill in MANAGER_URL, VIDEOGEN_WORKER_SECRET, BLOB_READ_WRITE_TOKEN
```

### Run (API mode)

```bash
set -a; source .env; set +a
python seedvr2-worker.py
```

### Run (manual mode)

```bash
python seedvr2-worker.py manual /path/to/input.mp4 -o /path/to/output.mp4
```

### systemd

A generic unit file is in [`systemd/seedvr2-worker.service`](./systemd/seedvr2-worker.service).
Edit the paths for your install, then:

```bash
cp systemd/seedvr2-worker.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now seedvr2-worker
journalctl --user -u seedvr2-worker -f
```

---

## Manager API contract

The worker speaks an opinionated job-manager protocol. If you're adapting
this to your own backend, you need these five endpoints:

| Method | Path                                            | Body / Params                                | Response                                    |
| ------ | ----------------------------------------------- | -------------------------------------------- | ------------------------------------------- |
| POST   | `/api/videogen/register`                        | `{type, gpu, model}`                         | `{workerId}`                                |
| GET    | `/api/videogen/pending?workerId=X&model=seedvr2`| —                                            | `{job:{id, stageData:{inputVideoUrl}}}` or `{job:null}` |
| POST   | `/api/videogen/heartbeat`                       | `{workerId}`                                 | 200 OK                                      |
| PATCH  | `/api/videogen/{id}/complete`                   | `{workerId, videoUrl}` or `{workerId, error}`| 200 OK                                      |

All requests carry `x-videogen-secret: <shared secret>`.

Result blob path: `upscale/output/{jobId}.mp4`, uploaded via
`PUT https://blob.vercel-storage.com/upscale/output/{jobId}.mp4` with
`Authorization: Bearer <BLOB_READ_WRITE_TOKEN>`.

---

## File layout

```
seedvr2-worker/
├── seedvr2-worker.py          # the worker itself
├── README.md                  # this file
├── .env.example               # placeholder env vars
├── .gitignore
├── requirements.txt           # just `requests`
├── configs/
│   └── example-call.sh        # standalone CLI invocation, no manager
└── systemd/
    └── seedvr2-worker.service # generic user unit
```

---

## License

MIT — see [`LICENSE`](./LICENSE).

## Author

Gal Cohen — [github.com/outlast85](https://github.com/outlast85)
