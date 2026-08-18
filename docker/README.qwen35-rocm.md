# Qwen3.5-9B ROCm custom image

This image targets Nebula's `meta_mi308x_lf` queue (`gfx942`). It uses an
official ROCm vLLM nightly image pinned by commit tag, then installs SEED
without its old `vllm<=0.11` dependency constraint.

## Build and push

Run from the SEED repository root on an x86_64 builder:

```bash
docker buildx build \
  --platform linux/amd64 \
  -f docker/Dockerfile.qwen35-rocm \
  -t <your-registry>/<namespace>/seed-qwen35-rocm:aa990349 \
  --push \
  .
```

Do not put model weights or platform credentials in the image. The runtime
reads the existing OSS model at
`/data/oss_bucket_0/liutianqi/models/Qwen3.5-9B`.

## Platform registration

Register the pushed image as a custom Nebula algorithm/image and note the new
`algo_name`. Keep these runtime capabilities enabled (the Nebula MI308X queue
normally provides them): `/dev/kfd`, `/dev/dri`, `video` group access,
`seccomp=unconfined`, and host IPC.

Before any training, submit the one-GPU runtime gate with the custom
`algo_name`:

```bash
NEBULA_ALGO=<custom-algo-name> \
./run_scripts/submit_nebula.sh \
  run_scripts/entry_qwen35_vllm_image_smoke.py \
  run_scripts/cluster_1card_bigmem.json \
  qwen35_vllm_image_smoke
```

Success requires the log marker `QWEN35_VLLM_IMAGE_SMOKE_OK` and the report at
`/data/oss_bucket_0/liutianqi/runs/qwen35_vllm_image_smoke/report.json`.

This gate proves the image, ROCm kernels, Qwen3.5 architecture, and real vLLM
generation. It does **not** yet prove that this SEED/verl checkout is compatible
with the newer vLLM Python API. After it passes, the next gate is a one-step
SEED rollout; only then should a longer training job be started.
