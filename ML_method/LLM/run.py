"""Predict tile configurations using the published Qwen checkpoint."""

import ctypes as ct
import os
import sys
from itertools import accumulate
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from data.download import TEST
from ML_method.features import HARDWARE, feature_names, inference_library, run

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


def prompt_encoder(tokenizer, gpu):
    # Only the names, hardware constants and chat template are static.
    fields = [f"{key}=§" for key in feature_names()]
    fields.extend(f"{key}={value}" for key, value in HARDWARE.items())
    messages = [{"role": "user", "content": PROMPT.format("\n".join(fields))}]
    template = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    parts = tokenizer(template.split("§"), add_special_tokens=False).input_ids

    def device(values):
        return torch.tensor(values, dtype=torch.int32, device=f"cuda:{gpu}")

    text = device([x for part in parts for x in part])
    offsets = device(list(accumulate(map(len, parts), initial=0)))
    alphabet = device([tokenizer.convert_tokens_to_ids(c) for c in "0123456789.e-"])

    def encode(name):
        tokens = torch.empty(
            (1, text.numel() + 32 * len(fields)), dtype=torch.long, device=text.device
        )
        length = ct.c_int()
        error = inference_library().prompt(
            gpu,
            os.fsencode(TEST / f"{name}.mtx"),
            text.data_ptr(),
            offsets.data_ptr(),
            alphabet.data_ptr(),
            tokens.data_ptr(),
            ct.byref(length),
        )
        if error:
            raise RuntimeError(error.decode())
        return tokens[:, : length.value]

    return encode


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
    encode = prompt_encoder(tokenizer, gpu)
    for name in samples:
        ids = encode(name)
        output = model.generate(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=32,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        tokens = output[0, ids.shape[1] :]
        m, n, k = tokenizer.decode(tokens, skip_special_tokens=True).split()
        yield f"{m}x{n}@{k}/8"


if __name__ == "__main__":
    run(predict)
