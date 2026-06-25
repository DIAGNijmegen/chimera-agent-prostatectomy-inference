# CHIMERA Agent — Task 3: BCR risk from prostatectomy H&E WSIs.
#
# Portable, self-contained image: both the slide2vec feature extractor (from the
# base image) and the BCR aggregator weights (5 CV folds, COPYed below) are baked
# in, so the container runs fully offline and can be handed to external partners
# to run on their own data without network access or credentials at runtime.
#
# Base image bundles the slide2vec tiling + Prost40M feature-extraction stack
# (torch/torchvision, ASAP, openslide, einops, ...). We only add the lightweight
# aggregator code + its weights on top.
FROM waticlems/slide2vec:4.5.0

# expose ports for optional interactive debugging (ssh / jupyter)
EXPOSE 22 8888

USER user
WORKDIR /opt/app

# slide2vec configuration (tiling @ 0.5 mpp + Prost40M hierarchical embeddings)
COPY --chown=user:user slide2vec-config.yaml ./slide2vec-config.yaml

# vendored BCR aggregator, trimmed to the inference path
# (cleaned from DIAGNijmegen/LEOPARD-challenge-baseline)
COPY --chown=user:user aggregator ./aggregator

# Aggregator weights: Prost40M MIL head, trained on RUMC+TCGA @ 0.5 mpp
# (run id r1sj6vtz), 5 cross-validation folds (~13 MB each).
#
# Fetched from a GitHub release at BUILD time (so they never live in git, and no
# Git LFS), then verified against resources/SHA256SUMS. The build host needs
# network access; the resulting image runs fully offline. Pin a different release
# with --build-arg WEIGHTS_RELEASE=<tag>.
ARG WEIGHTS_REPO=DIAGNijmegen/chimera-agent-prostatectomy-inference
ARG WEIGHTS_RELEASE=weights-v1
COPY --chown=user:user resources/SHA256SUMS ./resources/SHA256SUMS
RUN mkdir -p resources/folds && \
    base="https://github.com/${WEIGHTS_REPO}/releases/download/${WEIGHTS_RELEASE}" && \
    for f in 0 1 2 3 4; do \
      echo "Downloading fold_${f}.pt from ${WEIGHTS_REPO}@${WEIGHTS_RELEASE}" && \
      python -c "import sys, urllib.request; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])" \
        "${base}/fold_${f}.pt" "resources/folds/fold_${f}.pt"; \
    done && \
    sha256sum -c resources/SHA256SUMS && \
    echo "all fold weights verified"

# extra Python deps for the aggregator (base image already provides torch/torchvision)
COPY --chown=user:user requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir -r requirements.txt

# entrypoint orchestrates the two stages; see run.sh -h for usage
COPY --chown=user:user run.sh ./run.sh
ENTRYPOINT ["/bin/bash", "/opt/app/run.sh"]
