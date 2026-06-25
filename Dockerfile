# CHIMERA Agent — Task 3: BCR risk from prostatectomy H&E WSIs.
#
# Self-contained, offline image. The base image provides the slide2vec tiling +
# Prost40M feature-extraction stack; this layer adds the BCR aggregator together with
# the Prost40M and CV-fold weights, all baked in so the container runs with no network
# access or credentials at runtime.
FROM waticlems/slide2vec:4.5.0

# expose ports for optional interactive debugging (ssh / jupyter)
EXPOSE 22 8888

USER user
WORKDIR /opt/app

# slide2vec configuration (tiling @ 0.5 mpp + Prost40M hierarchical embeddings)
COPY --chown=user:user slide2vec-config.yaml ./slide2vec-config.yaml

# Prost40M feature-extractor weights (slide2vec loads hf-hub:waticlems/Prost40M via timm),
# baked into an app-owned HF cache at build time, pinned to a commit, and loaded offline.
# The cache lives under /opt/app rather than the default ~/.cache/huggingface because the
# runtime overmounts /home/user; /opt/app is root-owned, so it is created and chowned
# first. refs/main is set to the pinned commit so slide2vec's runtime request for the
# "main" revision resolves from the cache. run.sh re-exports HF_HOME to this path so a
# caller-provided HF_HOME cannot redirect it.
ENV HF_HOME=/opt/app/hf-cache
USER root
RUN mkdir -p "$HF_HOME" && chown user:user "$HF_HOME"
USER user
RUN python -c "import pathlib; from huggingface_hub import snapshot_download; \
    repo='waticlems/Prost40M'; pin='8df05a3c912d74315e49ffc0a900bd7f3e3fb9d5'; \
    snap=pathlib.Path(snapshot_download(repo, revision=pin)); \
    refs=snap.parent.parent/'refs'; refs.mkdir(parents=True, exist_ok=True); \
    (refs/'main').write_text(pin)"
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# slide2vec logs in to Hugging Face at startup (cli.py -> hf_login), which breaks offline
# use (a whoami network call, or an interactive token prompt). Prost40M is public and
# cached, so disable the call; the grep asserts the patch applied. run.sh also unsets
# HF_TOKEN to skip the separate token-gated login in slide2vec's model loader.
RUN sed -i 's/^\( *\)hf_login()/\1pass  # offline: Prost40M is public + cached, no login needed/' \
      /opt/app/slide2vec/cli.py && \
    ! grep -qE '^[[:space:]]*hf_login\(\)' /opt/app/slide2vec/cli.py

# vendored BCR aggregator, trimmed to the inference path
# (cleaned from DIAGNijmegen/LEOPARD-challenge-baseline)
COPY --chown=user:user aggregator ./aggregator

# BCR aggregator weights (Prost40M MIL head, run id r1sj6vtz, 5 CV folds). Fetched from a
# GitHub release at build time and verified against resources/SHA256SUMS, so they stay out
# of git (no Git LFS) and the image is self-contained. Override the release tag with
# --build-arg WEIGHTS_RELEASE=<tag>.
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

# Aggregator Python deps (the base image already provides torch/torchvision/numpy).
# Installed as root so they land in the global site-packages: as USER user, pip falls
# back to a --user install under /home/user/.local, which the runtime overmount discards.
COPY --chown=user:user requirements.txt ./requirements.txt
USER root
RUN python -m pip install --no-cache-dir -r requirements.txt
USER user

# entrypoint orchestrates the two stages; see run.sh -h for usage
COPY --chown=user:user run.sh ./run.sh
ENTRYPOINT ["/bin/bash", "/opt/app/run.sh"]
