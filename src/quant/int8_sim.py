"""
Self-managed symmetric per-output-channel INT8 quantization ("Route B" W8),
memory-lean version.

Each targeted weight W is quantized onto the int8 grid and stored as a normal
fp `weight` Parameter (the quantized values) plus a per-output-channel `scale`.
The int8 value is NOT stored separately; it is recovered exactly on demand as

    q = round(weight / scale)          (exact: weight already lies on the grid)

so a flip costs no extra memory. Effective weight: W = q * scale.

Flip rule (your attack code): for element (r, c)
    q      = round(weight[r, c] / scale[r])          # in [-127, 127]
    q_new  = toggle MSB/sign bit of int8 q           # your _flip_bit_quant
    weight[r, c] = q_new * scale[r]                   # dW = +-128 * scale[r]
Bounded (no NaN/Inf), matching the paper's INT8 behaviour.

Sensitivity: `weight` is a real Parameter, so loss.backward() fills weight.grad
(gradient w.r.t. the dequantized weight = the STE you need). Your existing
float-path hybrid_sensitivity works unchanged on quant_weight_params(model).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_TARGETS = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "qkv_proj", "gate_up_proj",
)


@torch.no_grad()
def symmetric_quantize(w: torch.Tensor, n_bits: int = 8):
    """
    Symmetric per-output-channel quantization, done in the weight's own dtype
    (no full fp32 copy). Returns (wq, scale):
      wq    : quantized weight, same dtype/shape as w (values = q * scale)
      scale : [out] per-row scale
    """
    qmax = 2 ** (n_bits - 1) - 1                      # 127
    scale = (w.abs().amax(dim=1) / qmax).clamp(min=1e-8)      # [out]
    q = torch.round(w / scale[:, None]).clamp(-qmax, qmax)
    wq = (q * scale[:, None]).to(w.dtype)
    return wq, scale.to(w.dtype)


class Int8Linear(nn.Module):
    """
    nn.Linear replacement holding int8-grid weights.
      weight : fp Parameter [out, in]  (quantized values; forward + grad use it)
      scale  : fp buffer [out]         (per-row dequant scale)
      bias   : fp Parameter [out] or None
    The implied int8 value of weight[r,c] is round(weight[r,c] / scale[r]).
    """

    def __init__(self, lin: nn.Linear, n_bits: int = 8):
        super().__init__()
        self.out_features, self.in_features = lin.weight.shape
        self.n_bits = n_bits
        dev = lin.weight.device
        # Quantize on CPU so the GPU never holds the transient fp copies during
        # the swap (avoids OOM spikes on small-VRAM cards); move result back.
        w_cpu = lin.weight.data.detach().to("cpu")
        wq, scale = symmetric_quantize(w_cpu, n_bits)
        self.weight = nn.Parameter(wq.to(dev))         # requires_grad=True
        self.register_buffer("scale", scale.to(dev))
        self.bias = nn.Parameter(lin.bias.data.clone()) if lin.bias is not None else None
        del w_cpu, wq

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype), self.bias)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, n_bits={self.n_bits}"


def quantize_linear_layers(model, include=DEFAULT_TARGETS, n_bits: int = 8,
                           verbose: bool = True):
    """
    Replace each nn.Linear whose qualified name contains one of `include` with
    an Int8Linear, freeing the original as we go to keep peak memory low.
    Returns the list of replaced names.
    """
    import gc

    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(t in full for t in include):
                new = Int8Linear(child, n_bits)
                setattr(module, child_name, new)
                del child
                replaced.append(full)
        if len(replaced) % 32 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if verbose:
        print(f"Quantized {len(replaced)} linear layers to int{n_bits} "
              f"(symmetric per-channel, lean)")
    return replaced


def quant_weight_params(model):
    """(name, param) for Int8Linear weights only — pass to hybrid_sensitivity."""
    return [(f"{n}.weight", m.weight) for n, m in model.named_modules()
            if isinstance(m, Int8Linear)]


def get_int8_linears(model):
    """name -> Int8Linear, so a flip can reach `scale` for the row."""
    return {n: m for n, m in model.named_modules() if isinstance(m, Int8Linear)}