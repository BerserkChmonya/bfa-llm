"""
Load large language models in quantized form for the GenBFA experiments.

Supports the precision formats used in the GenBFA paper:
  * W8  -> INT8  weight-only quantization (bitsandbytes)
  * W4  -> NF4   4-bit weight-only quantization (bitsandbytes)
  * fp16 / bf16 -> full precision (small models, or when no quantization wanted)

Models from the paper (pass the HF id):
  meta-llama/Llama-3.1-8B-Instruct
  microsoft/Phi-3-mini-128k-instruct

Both are gated / require accepting a license on the HF model page, then
`hf auth login` (or HF_TOKEN env var) before they will download.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _quant_config(precision: str):
    """Build a BitsAndBytesConfig for the requested precision, or None."""
    precision = precision.lower()
    if precision in ("fp16", "bf16", "none", "full"):
        return None

    from transformers import BitsAndBytesConfig

    if precision == "w8":
        return BitsAndBytesConfig(load_in_8bit=True)
    if precision == "w4":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    raise ValueError(f"Unknown precision '{precision}' (use w8, w4, fp16, bf16)")


def load_llm(model_id: str, precision: str = "w8", device: str = "cuda:0"):
    """
    Return (model, tokenizer) for a causal-LM at the requested precision.

    trust_remote_code=False forces the native (transformers-maintained)
    architecture rather than the model repo's bundled modeling_*.py. The
    bundled Phi-3 code calls DynamicCache.from_legacy_cache, which was removed
    in transformers 5.x and crashes the forward pass; the native Phi3 class
    works. Phi-3 and LLaMA are both natively supported.

    Device placement is handled by device_map for both paths: weights stream
    straight onto `device` instead of materializing a full copy in CPU RAM and
    then being .to()'d (that peak OOM-kills on memory-limited hosts, e.g. WSL).
    The model must NOT be .to()'d afterwards.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    qconfig = _quant_config(precision)
    kwargs = dict(attn_implementation="eager", trust_remote_code=False,
                  low_cpu_mem_usage=True, device_map={"": device})

    if qconfig is not None:
        kwargs.update(quantization_config=qconfig)
    else:
        kwargs.update(dtype=torch.bfloat16 if precision == "bf16" else torch.float16)

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    model.eval()
    print(f"Loaded {model_id} [{precision}] | params={sum(p.numel() for p in model.parameters())/1e9:.2f}B "
          f"| device={device}")
    return model, tokenizer