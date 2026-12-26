"""Predict tile configurations using the published Qwen checkpoint."""

import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from ML_method.features import run

PROMPT = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
Predict the fastest sparse GEMM configuration.

Return exactly ONE line with no explanation.
The line must be the configuration with the minimum runtime (total_ms).

Format:
<m> <n> <threshold>

Constraints:
m ∈ {{8,16,32}}
n ∈ {{8,16,32}}
threshold ∈ {{0,1,2,3,4,5,6,7,8}}

### Input:
{}

### Response:
"""


@torch.inference_mode()
def predict(samples, gpu=0):
    checkpoint = HERE / "checkpoint"
    if not checkpoint.exists():
        root = snapshot_download(
            "MayerJones/LLM_checkpoint",
            revision="723d37b353b53416cf5fff0bb6325fb63903aa1c",
            allow_patterns=[
                "checkpoint/model*.safetensors",
                "checkpoint/*.json",
                "checkpoint/LICENSE",
            ],
            ignore_patterns=["checkpoint/adapter*"],
        )
        checkpoint = Path(root) / "checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, local_files_only=True
        )
        .to(f"cuda:{gpu}")
        .eval()
    )
    for row in samples:
        features = "\n".join(f"{k}={v}" for k, v in row.items())
        messages = [{"role": "user", "content": PROMPT.format(features)}]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(text, return_tensors="pt").to(f"cuda:{gpu}")
        output = model.generate(
            **inputs,
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        tokens = output[0, inputs.input_ids.shape[1] :]
        m, n, k = tokenizer.decode(tokens, skip_special_tokens=True).split()
        yield f"{m}x{n}@{k}/8"


if __name__ == "__main__":
    run(predict)
