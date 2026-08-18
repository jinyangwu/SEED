"""Runtime gate for a custom ROCm/vLLM image on the Nebula MI308X queue."""

import json
import os
from pathlib import Path

import torch
import transformers
import vllm
from vllm import LLM, SamplingParams


MODEL = Path(os.environ.get(
    "QWEN35_MODEL_PATH",
    "/data/oss_bucket_0/liutianqi/models/Qwen3.5-9B",
))
OUT = Path(os.environ.get(
    "QWEN35_SMOKE_OUT",
    "/data/oss_bucket_0/liutianqi/runs/qwen35_vllm_image_smoke/report.json",
))

if not torch.cuda.is_available() or not torch.version.hip:
    raise RuntimeError("ROCm GPU is not visible to PyTorch")
if not (MODEL / "config.json").is_file():
    raise FileNotFoundError(f"missing model: {MODEL}")

print(
    "STACK",
    f"torch={torch.__version__}",
    f"hip={torch.version.hip}",
    f"transformers={transformers.__version__}",
    f"vllm={vllm.__version__}",
    f"gpu={torch.cuda.get_device_name(0)}",
    flush=True,
)

llm = LLM(
    model=str(MODEL),
    dtype="bfloat16",
    tensor_parallel_size=1,
    max_model_len=8192,
    gpu_memory_utilization=0.50,
    enforce_eager=True,
    trust_remote_code=True,
)
outputs = llm.generate(
    ["用一句中文解释强化学习是什么。"],
    SamplingParams(temperature=0.0, max_tokens=64),
)
text = outputs[0].outputs[0].text.strip()
if not text:
    raise RuntimeError("Qwen3.5 returned an empty generation")

report = {
    "ok": True,
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "transformers": transformers.__version__,
    "vllm": vllm.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "output": text[:500],
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print("QWEN35_VLLM_OUTPUT>>>", text[:500], flush=True)
print("QWEN35_VLLM_IMAGE_SMOKE_OK", flush=True)
print("report:", OUT, flush=True)
