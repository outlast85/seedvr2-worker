#!/usr/bin/env python3
"""SeedVR2 Upscale Worker.

Two modes:

  API mode (default): poll a job-manager API for pending upscale jobs, run
  SeedVR2 on the RTX 5090, mux the source's audio back in, upload to Vercel
  Blob, report done.

      python seedvr2-worker.py            # poll the manager
      python seedvr2-worker.py api        # explicit

  Manual mode: upscale one local file end-to-end. Useful for smoke tests
  before the manager side is wired up.

      python seedvr2-worker.py manual /path/in.mp4 [-o /path/out.mp4]

Pipeline (both modes): 480p -> 1080p, ~4m 30s for a 10s clip on the 5090.
  1. SeedVR2 inference_cli.py (FP8-mixed 7B, batch=61, SA2, tile=1024).
  2. ffmpeg remuxes the original audio onto the silent upscaled video
     (`-c copy` + `-map 1:a:0?` so silent inputs still produce a valid output).

Manager contract (API mode):
  POST  /api/videogen/register      {type:'local', gpu:'5090', model:'seedvr2'}
                                     -> {workerId}
  GET   /api/videogen/pending?workerId=X&model=seedvr2
                                     -> {job:{id, stageData:{inputVideoUrl}}}
                                        | {job:null}
  POST  /api/videogen/heartbeat     {workerId}             (every 15s while busy)
  PATCH /api/videogen/{id}/complete
          success: {workerId, videoUrl}
          failure: {workerId, error}
  Output blob path: upscale/output/{jobId}.mp4

Header for all requests: x-videogen-secret: $VIDEOGEN_WORKER_SECRET

Required env:
  MANAGER_URL                  base URL of the job-manager API
  VIDEOGEN_WORKER_SECRET       shared secret sent on every request
  BLOB_READ_WRITE_TOKEN        Vercel Blob write token

Optional env:
  POLL_INTERVAL                seconds between polls when idle (default 5)
  SEEDVR2_INFERENCE_DIR        path to ComfyUI-SeedVR2_VideoUpscaler/
  SEEDVR2_MODEL_DIR            path to SEEDVR2 model directory
  SEEDVR2_DIT_MODEL            DiT model filename
  SEEDVR2_PYTHON               python binary (must have PyTorch + SeedVR2 deps)
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import requests

# ── Paths (overridable via env) ────────────────────────────────────────────

SEEDVR2_DIR = Path(os.environ.get(
    'SEEDVR2_INFERENCE_DIR',
    str(Path.home() / 'ComfyUI' / 'custom_nodes' / 'ComfyUI-SeedVR2_VideoUpscaler'),
))
INFERENCE_CLI = SEEDVR2_DIR / 'inference_cli.py'

MODEL_DIR = Path(os.environ.get(
    'SEEDVR2_MODEL_DIR',
    str(Path.home() / 'ComfyUI' / 'models' / 'SEEDVR2'),
))

# Production: FP8-mixed 7B with block 35 kept in FP16 (artifact fix).
# Pure FP8 7B has known artifacts; do not switch back without retesting.
DIT_MODEL = os.environ.get(
    'SEEDVR2_DIT_MODEL',
    'seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors',
)

PYTHON = Path(os.environ.get('SEEDVR2_PYTHON', sys.executable))

# Persistent caches across runs (saves ~3-5s of compile reuse per run).
UPSCALE_ENV = {
    'CUDA_VISIBLE_DEVICES': '0',
    'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
    'TORCHINDUCTOR_CACHE_DIR': str(Path.home() / '.cache' / 'torchinductor_seedvr2'),
    'TORCHINDUCTOR_FX_GRAPH_CACHE': '1',
    'TORCHINDUCTOR_AUTOGRAD_CACHE': '1',
    'TRITON_CACHE_DIR': str(Path.home() / '.triton' / 'cache_seedvr2'),
}

# ── Logging ────────────────────────────────────────────────────────────────

def log(msg: str) -> None:
    ts = datetime.now().strftime('%H:%M:%S')
    print(f"[{ts}] {msg}", flush=True)

# ── SeedVR2 + mux primitives (shared by both modes) ────────────────────────

def run_seedvr2(input_path: Path, output_path: Path) -> None:
    """Invoke SeedVR2's inference_cli.py with the production-tuned flags.

    Every numeric value here was chosen empirically — see README's measured
    config table. Touch with care; small changes (batch 61 -> 121, tile
    1024 -> 1536, SA2 -> SA3) either OOM or fail to improve wall-clock time.
    """
    cmd = [
        str(PYTHON), str(INFERENCE_CLI),
        str(input_path),
        '--output', str(output_path),
        '--output_format', 'mp4', '--video_backend', 'ffmpeg',
        '--model_dir', str(MODEL_DIR),
        '--dit_model', DIT_MODEL,
        '--resolution', '1080', '--max_resolution', '0',
        '--batch_size', '61', '--seed', '42',
        '--chunk_size', '0', '--temporal_overlap', '0',
        '--color_correction', 'lab',
        '--input_noise_scale', '0.0', '--latent_noise_scale', '0.0',
        '--attention_mode', 'sageattn_2', '--cuda_device', '0',
        '--dit_offload_device', 'none',
        '--vae_offload_device', 'none',
        '--tensor_offload_device', 'none',
        '--blocks_to_swap', '0',
        '--vae_encode_tiled', '--vae_encode_tile_size', '1024', '--vae_encode_tile_overlap', '128',
        '--vae_decode_tiled', '--vae_decode_tile_size', '1024', '--vae_decode_tile_overlap', '192',
    ]
    env = {**os.environ, **UPSCALE_ENV}
    subprocess.run(cmd, cwd=SEEDVR2_DIR, env=env, check=True)


def mux_audio(upscaled_video: Path, original_video: Path, final_output: Path) -> None:
    """Copy the upscaled video stream and the original audio stream into one mp4.

    `inference_cli.py` decodes to frames and re-encodes without audio, so the
    upscaled file is silent. `-map 1:a:0?` makes the audio mapping optional —
    silent inputs still produce a valid output instead of failing.
    """
    cmd = [
        'ffmpeg', '-y',
        '-i', str(upscaled_video),
        '-i', str(original_video),
        '-map', '0:v:0', '-map', '1:a:0?',
        '-c', 'copy',
        '-shortest',
        str(final_output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg mux failed:\n{result.stderr[-1000:]}")


def upscale_with_audio(input_path: Path, output_path: Path) -> None:
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    tmp_silent = output_path.with_name(f"{output_path.stem}.silent.mp4")
    try:
        run_seedvr2(input_path, tmp_silent)
        mux_audio(tmp_silent, input_path, output_path)
    finally:
        if tmp_silent.exists():
            tmp_silent.unlink()

# ── API mode ───────────────────────────────────────────────────────────────

# 4m 30s (10s clip) + worst-case 15s clip + download + upload + headroom = 12 min.
JOB_TIMEOUT = 12 * 60

MAX_DOWNLOAD_SIZE = 200 * 1024 * 1024  # 200 MB — generous; upscale sources are mp4

running = True
worker_id: str | None = None
_heartbeat_stop = threading.Event()


def _heartbeat_loop(manager_url: str, headers: dict) -> None:
    while not _heartbeat_stop.is_set():
        try:
            requests.post(
                f"{manager_url}/api/videogen/heartbeat",
                headers=headers,
                json={"workerId": worker_id},
                timeout=10,
            )
        except Exception:
            pass
        _heartbeat_stop.wait(15)


def start_heartbeat(manager_url: str, headers: dict) -> threading.Thread:
    _heartbeat_stop.clear()
    t = threading.Thread(target=_heartbeat_loop, args=(manager_url, headers), daemon=True)
    t.start()
    return t


def stop_heartbeat(t: threading.Thread) -> None:
    _heartbeat_stop.set()
    t.join(timeout=5)


def register(manager_url: str, headers: dict) -> str:
    """Retry-until-success registration.

    The manager's seedvr2 endpoint may not exist yet when the worker first
    comes up — log cleanly and back off instead of crashing the process
    (and the systemd restart counter).
    """
    global worker_id
    delay = 5
    while running:
        try:
            resp = requests.post(
                f"{manager_url}/api/videogen/register",
                headers=headers,
                json={"type": "local", "gpu": "5090", "model": "seedvr2"},
                timeout=10,
            )
            if resp.status_code == 200:
                worker_id = resp.json()["workerId"]
                log(f"Registered as worker {worker_id}")
                return worker_id
            log(f"Register failed: HTTP {resp.status_code} {resp.text[:120]} — retry in {delay}s")
        except Exception as e:
            log(f"Register failed: {e.__class__.__name__} — retry in {delay}s")
        time.sleep(delay)
        delay = min(delay * 2, 60)
    raise SystemExit(0)


def poll_for_job(manager_url: str, headers: dict) -> dict | None:
    try:
        resp = requests.get(
            f"{manager_url}/api/videogen/pending",
            headers=headers,
            params={"workerId": worker_id, "model": "seedvr2"},
            timeout=10,
        )
        if resp.status_code != 200:
            log(f"Poll error: HTTP {resp.status_code}")
            return None
        return resp.json().get('job')
    except Exception as e:
        log(f"Poll error: {e}")
        return None


def download_video(url: str, dest: Path) -> None:
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    content_length = resp.headers.get('content-length')
    if content_length and int(content_length) > MAX_DOWNLOAD_SIZE:
        raise ValueError(
            f"Video too large: {int(content_length) / 1024 / 1024:.0f} MB "
            f"(max {MAX_DOWNLOAD_SIZE // 1024 // 1024} MB)"
        )

    downloaded = 0
    with open(dest, 'wb') as f:
        for chunk in resp.iter_content(8192):
            downloaded += len(chunk)
            if downloaded > MAX_DOWNLOAD_SIZE:
                f.close()
                dest.unlink(missing_ok=True)
                raise ValueError("Video too large: exceeded limit during download")
            f.write(chunk)
    log(f"Downloaded source ({downloaded / 1024 / 1024:.1f} MB)")


def upload_result(file_path: Path, job_id: str, blob_token: str) -> str:
    blob_name = f"upscale/output/{job_id}.mp4"
    with open(file_path, 'rb') as f:
        resp = requests.put(
            f"https://blob.vercel-storage.com/{blob_name}",
            headers={
                "Authorization": f"Bearer {blob_token}",
                "x-content-type": "video/mp4",
                "x-cache-control-max-age": "31536000",
            },
            data=f,
            timeout=120,
        )
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Blob upload failed: {resp.status_code} {resp.text[:200]}")
    url = resp.json().get("url", "")
    log(f"Uploaded result ({file_path.stat().st_size / 1024 / 1024:.1f} MB) -> {url}")
    return url


def report_completion(
    manager_url: str,
    headers: dict,
    job_id: str,
    result_url: str | None = None,
    error: str | None = None,
) -> None:
    """3-retry exponential backoff — orphaned blobs are worse than slow reports."""
    if result_url:
        body = {"workerId": worker_id, "videoUrl": result_url}
    else:
        body = {"workerId": worker_id, "error": error or "Unknown error"}

    last_err: str | Exception | None = None
    for attempt in range(3):
        try:
            resp = requests.patch(
                f"{manager_url}/api/videogen/{job_id}/complete",
                headers=headers,
                json=body,
                timeout=15,
            )
            if resp.status_code == 200:
                return
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            log(f"report_completion attempt {attempt + 1}/3 failed: {last_err}")
        except Exception as e:
            last_err = e
            log(f"report_completion attempt {attempt + 1}/3 failed: {e}")
        if attempt < 2:
            time.sleep(2 ** attempt)
    log(f"ERROR: report_completion FAILED after 3 attempts for job {job_id}. URL: {result_url or 'N/A'}")


def is_blob_url(url: str) -> bool:
    return '.vercel-storage.com/' in url or '.public.blob.vercel-storage.com/' in url


def process_job(job: dict, manager_url: str, headers: dict, blob_token: str) -> None:
    job_id = job["id"]
    stage = job.get("stageData") or {}
    video_url = stage.get("inputVideoUrl")

    if not video_url:
        report_completion(manager_url, headers, job_id, error="No inputVideoUrl in stageData")
        return
    if not is_blob_url(video_url):
        report_completion(manager_url, headers, job_id, error="inputVideoUrl is not a Vercel Blob URL")
        return

    start = time.time()
    tmp_dir = Path('/tmp') / f"seedvr2_{job_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    source = tmp_dir / 'source.mp4'
    final = tmp_dir / 'output.mp4'

    try:
        download_video(video_url, source)

        if time.time() - start > JOB_TIMEOUT:
            raise TimeoutError(f"Job exceeded {JOB_TIMEOUT // 60}min before upscale")

        log(f"Upscaling job {job_id} -> 1080p")
        upscale_with_audio(source, final)

        if time.time() - start > JOB_TIMEOUT:
            raise TimeoutError(f"Job exceeded {JOB_TIMEOUT // 60}min before upload")

        result_url = upload_result(final, job_id, blob_token)
        report_completion(manager_url, headers, job_id, result_url=result_url)

        elapsed = time.time() - start
        log(f"Job {job_id} completed in {elapsed:.1f}s")

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start
        log(f"Job {job_id} SeedVR2 failed after {elapsed:.1f}s: exit {e.returncode}")
        report_completion(manager_url, headers, job_id, error=f"SeedVR2 CLI exit {e.returncode}")
    except Exception as e:
        elapsed = time.time() - start
        log(f"Job {job_id} failed after {elapsed:.1f}s: {e}")
        report_completion(manager_url, headers, job_id, error=str(e))
    finally:
        try:
            for f in tmp_dir.glob('*'):
                f.unlink(missing_ok=True)
            tmp_dir.rmdir()
        except OSError:
            pass


def _handle_signal(signum, _frame):
    global running
    log(f"Received signal {signum}, will exit after current job")
    running = False


def run_api_mode() -> int:
    manager_url = os.environ.get('MANAGER_URL', 'http://localhost:3000')
    try:
        secret = os.environ['VIDEOGEN_WORKER_SECRET']
        blob_token = os.environ['BLOB_READ_WRITE_TOKEN']
    except KeyError as e:
        log(f"ERROR: missing env var {e}. Source your .env file first.")
        return 2
    poll_interval = int(os.environ.get('POLL_INTERVAL', '5'))

    headers = {
        'x-videogen-secret': secret,
        'Content-Type': 'application/json',
    }

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Pre-flight sanity checks — fail fast if the rig isn't configured.
    if not INFERENCE_CLI.exists():
        log(f"ERROR: SeedVR2 CLI missing at {INFERENCE_CLI}")
        return 2
    if not (MODEL_DIR / DIT_MODEL).exists():
        log(f"ERROR: SeedVR2 model missing at {MODEL_DIR / DIT_MODEL}")
        return 2
    if not PYTHON.exists():
        log(f"ERROR: python binary missing at {PYTHON}")
        return 2

    register(manager_url, headers)

    log("SeedVR2 Upscale Worker starting")
    log(f"  Manager: {manager_url}")
    log(f"  Model:   {DIT_MODEL}")
    log(f"  GPU:     cuda:0 (RTX 5090)")
    log(f"  Poll:    every {poll_interval}s")
    log("Polling for jobs...\n")

    idle_count = 0
    while running:
        job = poll_for_job(manager_url, headers)
        if job:
            idle_count = 0
            hb = start_heartbeat(manager_url, headers)
            try:
                process_job(job, manager_url, headers, blob_token)
            finally:
                stop_heartbeat(hb)
        else:
            idle_count += 1
            if idle_count and idle_count % max(1, 60 // poll_interval) == 0:
                log("Idle — waiting for jobs...")
        time.sleep(poll_interval)

    log("Worker stopped.")
    return 0

# ── Manual mode ────────────────────────────────────────────────────────────

def run_manual_mode(input_path: Path, output_path: Path | None) -> int:
    out = output_path or input_path.with_name(f"{input_path.stem}_upscaled.mp4")
    upscale_with_audio(input_path, out)
    print(f"Done: {out}")
    return 0

# ── Entry point ────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description='SeedVR2 upscale worker (API + manual modes)')
    sub = parser.add_subparsers(dest='mode')

    sub.add_parser('api', help='Poll the manager for upscale jobs (default)')

    p_manual = sub.add_parser('manual', help='Upscale one local file')
    p_manual.add_argument('input', type=Path, help='Input video path')
    p_manual.add_argument('-o', '--output', type=Path, default=None)

    args = parser.parse_args()

    if args.mode == 'manual':
        return run_manual_mode(args.input, args.output)
    return run_api_mode()


if __name__ == '__main__':
    sys.exit(main())
