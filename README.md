# chimera-agent-prostatectomy-inference

Containerized **biochemical-recurrence (BCR) risk** estimation from H&E
**prostatectomy** whole-slide images, for the
[CHIMERA Agent](https://chimera-agent.grand-challenge.org/) grand challenge
(**Task 3**).

For each case it tiles the WSI(s), extracts Prost40M hierarchical embeddings with
[slide2vec](https://github.com/clemsgrs/slide2vec), and runs a 5-fold HViT MIL
aggregator to produce a single per-case WSI latent plus a per-fold BCR risk signal.
A whole folder / manifest of cases is processed in one invocation.

The image is **portable and offline**: both the Prost40M feature-extractor weights and
the five aggregator weight folds are baked in at build time, so it runs with no network
access or credentials at runtime.

## Pipeline

```
manifest.csv (sample_id, image_path[, mask_path])
  └─ slide2vec: tile @ 0.5 mpp → Prost40M hierarchical embeddings (.pt per case)
     └─ HViT MIL aggregator ×5 folds → per-fold WSI latent + BCR risk
        └─ post-process: concat the 5 per-fold [192] latents → single [960] latent (.pt + .json per case)
```

## Model

- **Feature extractor:** `prost40m` via slide2vec — tiling at 0.5 mpp, 256 px tiles
  grouped into 2048 px regions, 384-dim tile embeddings.
- **Aggregator:** Hierarchical ViT MIL head (`region-size 2048`, `features-dim 384`,
  `nbins 4`), 5 CV folds. Each fold's `predictions.csv` reports
  `overall_survival_years` (higher = lower risk); ensembling across folds is left to
  the consumer.

Prost40M and the MIL aggregator are described in our preprint,
[arXiv:2603.14187](https://arxiv.org/abs/2603.14187) (under review).

## Prerequisites

- NVIDIA GPU + driver, Docker, and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (`--gpus all`).
- **Network access at build time only** — the aggregator weights (from a GitHub
  release) and the Prost40M feature-extractor weights (from Hugging Face) are fetched
  during the build and baked in; the resulting image runs fully offline.
- Slide formats are whatever the base image's ASAP/OpenSlide stack supports
  (`.mrxs`, `.tif`, `.svs`, …).

## Build

```bash
docker build -t chimera-prostatectomy-inference .
```

> **Maintainers:** to (re)publish the weights release from a checkout that has the
> `.pt` files in `resources/folds/`, run `bash scripts/publish_weights.sh` (needs
> repo write access).

## Run

```bash
docker run --gpus all \
  -v /path/to/slides:/slides \
  -v /path/to/masks:/masks \
  -v /path/to/output:/output_folder \
  -v /path/to/manifest.csv:/manifest.csv \
  chimera-prostatectomy-inference \
    -f /manifest.csv \
    -o /output_folder
```

- `-f` **(required)** — CSV manifest of slides to process.
- `-o` **(required)** — output folder (mounted, writable).
- `-c` *(optional)* — alternative slide2vec config; defaults to the baked-in
  `slide2vec-config.yaml`.

Manifest paths must resolve **inside the container**, so mount the slide directory
and write the manifest paths accordingly.

> **Tissue masks.** If a row has no `mask_path`, slide2vec falls back to its built-in
> HSV tissue segmentation, which can under-segment faint / pale tissue and silently
> drop tiles. Prefer supplying a pre-computed mask via `mask_path`; otherwise check
> the saved `‹output_folder›/preview/` overlays before trusting the output.

## I/O contract

**Input** — a CSV manifest in slide2vec format:

| column       | required | meaning                                              |
|--------------|----------|------------------------------------------------------|
| `sample_id`  | yes      | case id; names the per-case output files.            |
| `image_path` | yes      | path to the WSI (resolvable inside the container).   |
| `mask_path`  | no       | path to a pre-computed tissue mask (recommended).    |

```csv
sample_id,image_path,mask_path
1100_4,/slides/1100_4.tif,/masks/1100_4.tif
```

**Output** — written under the `-o` folder:

```
<output_folder>/
├── manifest.csv                       # copy of the manifest actually used
├── tiles/                             # slide2vec tiling coordinates
├── preview/                           # tissue-mask + tiling preview images
├── latents/
│   ├── <case_id>.pt                   # deliverable: single [960] float32 WSI latent
│   ├── <case_id>.json                 # JSON companion to the .pt
│   └── folds/fold-{0..4}/<case_id>.pt # per-fold [192] latents (provenance)
└── predictions/fold-{0..4}.csv        # case_id, overall_survival_years, nregion, processing_time
```

The deliverable `latents/<case_id>.pt` is the five per-fold `[192]` latents each
flattened and concatenated in fold order **0,1,2,3,4** into one 1-D `float32` tensor
of length **960** (5 × 192). `latents/<case_id>.json` carries the same values in the
grand-challenge feature-vector format `[{"title": "", "features": [<960 floats>]}]`,
for consumers that read JSON rather than torch tensors.

## Layout

```
.
├── Dockerfile
├── run.sh                       # entrypoint: slide2vec → 5-fold aggregation → post-process
├── slide2vec-config.yaml        # slide2vec tiling + Prost40M config (0.5 mpp)
├── requirements.txt             # extra aggregator deps (base image provides torch)
├── scripts/publish_weights.sh   # one-time: upload the folds to a GitHub release
├── resources/
│   ├── SHA256SUMS               # checksums the build verifies the folds against
│   └── folds/                   # fold_0.pt … fold_4.pt — gitignored; fetched at build time
└── aggregator/                  # vendored MIL aggregator, trimmed to the inference path
    ├── inference.py
    ├── postprocess.py           # concat per-fold latents → single [960] .pt + .json
    ├── source/
    └── tests/                   # pytest unit tests (no GPU / weights needed)
```

## Provenance

Standalone, offline repackaging of an internal training-pipeline image. The
aggregator is a trimmed copy of
[DIAGNijmegen/LEOPARD-challenge-baseline](https://github.com/DIAGNijmegen/LEOPARD-challenge-baseline)
(WSI/tiling modules dropped — slide2vec handles tiling).
