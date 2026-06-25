# chimera-agent-prostatectomy-inference

Containerized **biochemical-recurrence (BCR) risk** estimation from H&E
**prostatectomy** whole-slide images, for the
[CHIMERA Agent](https://chimera-agent.grand-challenge.org/) grand challenge
(**Task 3**, prostatectomy pathology → time-dependent BCR risk).

For each case it tiles the WSI(s), extracts Prost40M hierarchical embeddings with
[slide2vec](https://github.com/clemsgrs/slide2vec), and runs a 5-fold HViT MIL
aggregator to produce a per-WSI latent and a BCR risk signal. A whole folder /
manifest of cases is processed in one invocation.

The image is built to be **portable and offline**: the slide2vec feature
extractor (base image) and all five aggregator weight folds are baked in at build
time, so it can be handed to external partners to run on their own data without
network access or credentials at runtime.

> **Status: validated.** This repo is a cleaned, standalone rewrite of the internal
> `docker/bcr-pred` image (which loaded weights from a local `/data/pathology/...`
> path at runtime). It has been re-validated end-to-end: built with the
> build-time-downloaded weights and run on held-out cases, its outputs
> (predictions, tile coordinates, and per-fold latents) are **bitwise-identical** to
> the original `docker/bcr-pred` run. Tracked in Linear **WAT-35** (umbrella:
> **WAT-31**).

## Pipeline

```
manifest.csv (sample_id, image_path[, mask_path])
  └─ slide2vec: tile @ 0.5 mpp → Prost40M hierarchical embeddings (.pt per case)
     └─ HViT MIL aggregator ×5 folds
        └─ per-fold: WSI latent (.pt) + BCR risk (predictions.csv)
           └─ post-process: concat the 5 per-fold [192] latents → single [960] latent (.pt per case)
```

## The model

- **Feature extractor:** `prost40m` via slide2vec — tiling at **0.5 mpp**, 256 px
  tiles grouped into 2048 px regions, 384-dim tile embeddings.
- **Aggregator:** Hierarchical ViT MIL head (`HierarchicalViT`, `region-size 2048`,
  `features-dim 384`, `nbins 4`), trained for survival/BCR. Weights: run id
  **`r1sj6vtz`** (Prost40M, trained on **RUMC + TCGA** @ 0.5 mpp), **5 CV folds**.
- **Output signal:** discrete-time hazard → survival curve; the per-fold
  `predictions.csv` reports `overall_survival_years` (higher = lower risk) plus the
  pooled WSI latent for downstream use.

## Prerequisites

- NVIDIA GPU + driver, Docker, and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (`--gpus all`).
- The base image `waticlems/slide2vec:4.5.0` (pulled automatically on build).
- **Network access at build time** — the aggregator weights are downloaded from a
  GitHub release during the build. The resulting image then runs fully offline.
- Slide formats are whatever the base image's ASAP/OpenSlide stack supports
  (`.mrxs`, `.tif`, `.svs`, …).

## Build

```bash
docker build -t chimera-prostatectomy-inference .
```

The five aggregator folds are **downloaded from a GitHub release during the build**
and verified against `resources/SHA256SUMS`, then baked into the image — so the
weights stay out of git (no Git LFS) and the resulting image is self-contained
(no runtime download, no mounted weights). Pin a specific weights version with:

```bash
docker build --build-arg WEIGHTS_RELEASE=weights-v1 -t chimera-prostatectomy-inference .
```

**Publishing the weights (one-time, maintainers).** The build expects the folds to
exist as assets on a release of this repo. To create/refresh that release from a
checkout that has the `.pt` files in `resources/folds/`:

```bash
gh auth login                 # needs write access to the repo
bash scripts/publish_weights.sh   # creates the release + uploads fold_{0..4}.pt
```

## Run

```bash
docker run --gpus all \
  -v /path/to/slides:/slides \
  -v /path/to/output:/output_folder \
  -v /path/to/manifest.csv:/manifest.csv \
  chimera-prostatectomy-inference \
    -f /manifest.csv \
    -o /output_folder
```

- `-f` **(required)** — CSV manifest of slides to process (see I/O contract).
- `-o` **(required)** — output folder (mounted, writable).
- `-c` *(optional)* — alternative slide2vec config; defaults to the baked-in
  `slide2vec-config.yaml`.
- `-h` — print usage.

Paths inside the manifest must be resolvable **inside the container**, so mount the
slide directory and write the manifest paths accordingly.

## Tissue segmentation & masks (please read)

If a row has no `mask_path`, slide2vec falls back to its **built-in (HSV-based)
tissue segmentation**. This works well on classic H&E but its quality **varies a
lot with slide appearance** — in particular it tends to **under-segment very faint
/ pale tissue**, which silently drops tiles and degrades the prediction.

Recommendations:

- **Preferred:** provide your own **pre-computed tissue masks** via the `mask_path`
  column if you have a reliable segmentation pipeline. This bypasses the HSV
  fallback entirely.
- **Otherwise:** **inspect the saved tissue-mask preview** before trusting the
  output. The run always writes previews to `‹output_folder›/preview/` (mask +
  tiling overlays per slide) — check that the detected tissue covers the actual
  tissue, especially on faint or lightly stained slides. If it looks wrong, supply
  a mask via `mask_path` and re-run.

## I/O contract

**Input** — a CSV manifest in slide2vec format:

| column       | required | meaning                                                       |
|--------------|----------|---------------------------------------------------------------|
| `sample_id`  | yes      | case id; names the per-case embedding / output files.         |
| `image_path` | yes      | path to the WSI (resolvable inside the container).            |
| `mask_path`  | no       | path to a pre-computed tissue mask. **Strongly recommended** — without it slide2vec falls back to HSV segmentation (see [above](#tissue-segmentation--masks-please-read)). |

Example:

```csv
sample_id,image_path,mask_path
1100_4,/input/images/1100/1100_4.tif,/input/images/1100/1100_4_tissue.tif
```

**Output** — written under the `-o` folder:

```
<output_folder>/
├── manifest.csv                       # copy of the input manifest actually used
├── tiles/                             # slide2vec tiling coordinates
├── preview/                           # tissue-mask + tiling preview images
├── latents/
│   ├── <case_id>.pt                   # deliverable: single [960] float32 WSI latent
│   ├── <case_id>.json                 # language-agnostic JSON companion to the .pt
│   └── folds/                         # per-fold latents, kept for provenance
│       ├── fold-0/<case_id>.pt        # pooled WSI latent ([192]), per fold
│       └── … fold-4/
└── predictions/
    ├── fold-0.csv                     # case_id, overall_survival_years, nregion, processing_time
    └── … fold-4.csv
```

`latents/<case_id>.pt` is the deliverable latent: the five per-fold `[192]` WSI
latents (`latents/folds/fold-{0..4}/<case_id>.pt`) each flattened and then
concatenated in fold order **0,1,2,3,4** into a single 1-D `float32` tensor of
length **960** (5 × 192). The per-fold latents are retained under
`latents/folds/` for provenance.

`latents/<case_id>.json` is a language-agnostic companion to the `.pt`, written
for consumers that read JSON rather than torch tensors. It is the
grand-challenge feature-vector wrapper —
`[{"title": "", "features": [<960 floats>]}]` — carrying the same 960 float32
values as the `.pt` (widened to JSON numbers); `title` is the empty string (the
`sample_id` is carried by the filename).

Ensembling the risk across the five folds (e.g. averaging the
`overall_survival_years`) is left to the downstream consumer.

## Layout

```
.
├── Dockerfile
├── run.sh                 # entrypoint: slide2vec → 5-fold BCR aggregation
├── slide2vec-config.yaml  # slide2vec tiling + Prost40M config (0.5 mpp)
├── requirements.txt       # extra aggregator deps (base image provides torch)
├── README.md
├── scripts/
│   └── publish_weights.sh # one-time: upload the folds to a GitHub release
├── resources/
│   ├── SHA256SUMS         # checksums the build verifies the downloaded folds against
│   └── folds/             # fold_0.pt … fold_4.pt — gitignored; fetched at build time
└── aggregator/            # vendored aggregator, trimmed to the inference path
    ├── inference.py       #   (from DIAGNijmegen/LEOPARD-challenge-baseline)
    ├── postprocess.py     #   concat per-fold latents -> single [960] deliverable
    ├── source/
    └── tests/             #   pytest unit tests (no GPU/weights needed)
```

## Open items

- [x] **Re-validate end-to-end** — built this image and ran it on held-out cases;
      predictions, tile coordinates, and per-fold latents are bitwise-identical to
      the original `docker/bcr-pred` run (WAT-35).
- [x] **Publish the weights release** — `fold_{0..4}.pt` are published to the
      `weights-v1` release; the build fetches and verifies them at build time.
- [x] **Pin direct deps** — `pandas` / `tqdm` pinned to the validated build's
      versions in `requirements.txt`; the rest of the (numerical) stack is anchored
      by the `waticlems/slide2vec:4.5.0` base-image tag.

## Provenance

Repackaged from the internal `docker/bcr-pred` image. The aggregator code is a
trimmed copy of [DIAGNijmegen/LEOPARD-challenge-baseline](https://github.com/DIAGNijmegen/LEOPARD-challenge-baseline)
(WSI/tiling/augmentation modules dropped — slide2vec handles tiling). Model
weights (`r1sj6vtz`) are from the internal LEOPARD survival baseline.
