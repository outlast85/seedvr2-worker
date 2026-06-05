#!/usr/bin/env bash
# Standalone SeedVR2 invocation — same flags the worker uses internally.
#
# Use this to benchmark the rig or to upscale a one-off file without going
# through the manager. The worker's `manual` mode calls the same underlying
# CLI; this script is here for reproducibility and for people who want to
# study the exact flag set without reading Python.
#
# Wall-clock target on an RTX 5090: 4m 29s for a 10s 480p source -> 1080p.
#
# Usage:
#   ./example-call.sh INPUT.mp4 OUTPUT.mp4

set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "usage: $0 INPUT.mp4 OUTPUT.mp4" >&2
  exit 2
fi

INPUT="$1"
OUTPUT="$2"

# --- Edit these for your install. ---
SEEDVR2_DIR="${SEEDVR2_INFERENCE_DIR:-$HOME/ComfyUI/custom_nodes/ComfyUI-SeedVR2_VideoUpscaler}"
MODEL_DIR="${SEEDVR2_MODEL_DIR:-$HOME/ComfyUI/models/SEEDVR2}"
DIT_MODEL="${SEEDVR2_DIT_MODEL:-seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors}"
PYTHON="${SEEDVR2_PYTHON:-python}"

# --- Env wrapping ---
# CUDA_VISIBLE_DEVICES=0    - pin to the 5090; the 3060 (if present) is too
#                             small for the 7B model alone.
# expandable_segments:True  - reduces fragmentation across the
#                             encode/diffusion/decode phases. Without this,
#                             VAE decode can OOM even though peak headroom
#                             looks fine on paper.
# TORCHINDUCTOR_*           - persistent inductor cache across runs. Saves
#                             ~3-5s of recompile on subsequent invocations.
# TRITON_CACHE_DIR          - keep Triton JIT artifacts out of the default
#                             location so other Triton users don't collide.

cd "$SEEDVR2_DIR"

CUDA_VISIBLE_DEVICES=0 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TORCHINDUCTOR_CACHE_DIR="$HOME/.cache/torchinductor_seedvr2" \
TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
TORCHINDUCTOR_AUTOGRAD_CACHE=1 \
TRITON_CACHE_DIR="$HOME/.triton/cache_seedvr2" \
"$PYTHON" inference_cli.py \
  "$INPUT" --output "$OUTPUT" \
  --output_format mp4 --video_backend ffmpeg \
  --model_dir "$MODEL_DIR" \
  --dit_model "$DIT_MODEL" \
  --resolution 1080 --max_resolution 0 \
  --batch_size 61 --seed 42 \
  --chunk_size 0 --temporal_overlap 0 \
  --color_correction lab \
  --input_noise_scale 0.0 --latent_noise_scale 0.0 \
  --attention_mode sageattn_2 --cuda_device 0 \
  --dit_offload_device none \
  --vae_offload_device none \
  --tensor_offload_device none \
  --blocks_to_swap 0 \
  --vae_encode_tiled --vae_encode_tile_size 1024 --vae_encode_tile_overlap 128 \
  --vae_decode_tiled --vae_decode_tile_size 1024 --vae_decode_tile_overlap 192

# inference_cli.py drops the audio track. Mux the original audio back in:
SILENT="$OUTPUT"
WITH_AUDIO="${OUTPUT%.mp4}.with_audio.mp4"
ffmpeg -y \
  -i "$SILENT" \
  -i "$INPUT" \
  -map 0:v:0 -map 1:a:0? \
  -c copy -shortest \
  "$WITH_AUDIO"

mv "$WITH_AUDIO" "$OUTPUT"
echo "Done: $OUTPUT"
