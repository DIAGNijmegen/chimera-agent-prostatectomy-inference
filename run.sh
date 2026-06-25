#!/usr/bin/env bash
#
# CHIMERA Agent — Task 3: biochemical-recurrence (BCR) risk from prostatectomy H&E WSIs.
#
# Offline pipeline (all weights baked into the image at build time):
#   1. slide2vec    — tile each WSI @ 0.5 mpp and extract Prost40M embeddings
#   2. aggregator   — 5-fold HViT MIL head -> per-fold WSI latent + BCR risk
#   3. post-process — concatenate the per-fold latents into the single deliverable latent
#
# by @clementgrisi
set -euo pipefail

APP_DIR=/opt/app

display_help() {
   echo "Biochemical Recurrence Risk Estimation from H&E Prostatectomy WSIs, by @clementgrisi"
   echo
   echo "Syntax: docker run <image> [-f csv_file] [-o output_folder] [-c config_file]"
   echo "options:"
   echo "  -f   CSV manifest listing the slides to process (required)"
   echo "  -o   output folder (required)"
   echo "  -c   slide2vec configuration file (optional; defaults to the baked-in slide2vec-config.yaml)"
   echo "  -h   show this help and exit"
   echo
}

while getopts ":f:o:c:h" opt; do
  case $opt in
    h) display_help; exit 0 ;;
    f) csv="$OPTARG" ;;
    o) output_folder="$OPTARG" ;;
    c) config_file="$OPTARG" ;;
    \?) echo "Invalid option: -$OPTARG" >&2; display_help; exit 1 ;;
    :)  echo "Option -$OPTARG requires an argument." >&2; display_help; exit 1 ;;
  esac
done

if [[ -z "${csv:-}" || -z "${output_folder:-}" ]]; then
    echo "Error: arguments -f and -o are required." >&2
    display_help
    exit 1
fi

config="${APP_DIR}/slide2vec-config.yaml"
if [[ -n "${config_file:-}" ]]; then
  config="$config_file"
fi

mkdir -p "$output_folder"

# Prost40M is baked into the image's HF cache and loaded offline. Pin HF_HOME and offline
# mode here so the caller's environment can't redirect them (e.g. a job exporting
# HF_HOME=/tmp would point HF at an empty cache). Drop any inherited token, since
# slide2vec would otherwise attempt a network login (Prost40M is public).
export HF_HOME=/opt/app/hf-cache
export HF_HUB_OFFLINE=1
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN

# ---------------------------------------------------------------------------
# Stage 1 — slide2vec: tiling + Prost40M hierarchical feature extraction
# ---------------------------------------------------------------------------
cp "$csv" "${output_folder}/manifest.csv"
csv="${output_folder}/manifest.csv"

python -m slide2vec "$config" \
    --skip-datetime \
    csv="$csv" \
    tiling.preview.save_mask_preview=true \
    tiling.preview.save_tiling_preview=true

# hand the slide2vec artefacts back to the caller
cp -r output/tiles "${output_folder}/."
cp -r output/preview "${output_folder}/."

# stage the hierarchical embeddings where the aggregator expects them
mkdir -p /input/features
cp output/hierarchical_embeddings/*.pt /input/features/.

# ---------------------------------------------------------------------------
# Stage 2 — BCR prediction: 5-fold HViT MIL aggregator
#   model: Prost40M aggregator, trained on RUMC+TCGA @ 0.5 mpp (run id r1sj6vtz)
# ---------------------------------------------------------------------------
cd "${APP_DIR}/aggregator"
mkdir -p /output "${output_folder}/predictions"

folds=(0 1 2 3 4)
for fold in "${folds[@]}"; do
  # select the fold's aggregator weights (baked in at build time)
  cp "${APP_DIR}/resources/folds/fold_${fold}.pt" "${APP_DIR}/resources/feature_aggregator.pt"

  CUDA_VISIBLE_DEVICES=0 python inference.py \
    --region-size 2048 \
    --features-dim 384 \
    --nbins 4

  # collect this fold's outputs (per-fold latents kept for provenance, under folds/)
  mkdir -p "${output_folder}/latents/folds/fold-${fold}"
  cp /output/latents/*.pt "${output_folder}/latents/folds/fold-${fold}/."
  cp /output/predictions.csv "${output_folder}/predictions/fold-${fold}.csv"
done

# ---------------------------------------------------------------------------
# Stage 3 — post-process: concatenate the five per-fold WSI latents into the
#   single deliverable latent per case (fold 0->4, flattened, float32, [960]).
#   Per-fold latents stay under latents/folds/ for provenance.
# ---------------------------------------------------------------------------
python postprocess.py --latents-dir "${output_folder}/latents"

echo "Done. Outputs written to ${output_folder}"
