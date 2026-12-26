"""
Replace every `nn.Linear` in a module with a bitsandbytes 4-bit linear.

`swap_linear_to_4bit` is the direct-replacement quantization path, used for
models whose loader cannot go through `BitsAndBytesConfig` -- ESM3, which is
constructed by the `esm` SDK rather than by `from_pretrained`.

Implementation details
----------------------
- It takes NO skip list: every `nn.Linear` reachable from the module is
  replaced, output heads included. A model quantized this way is therefore
  quantized more aggressively than one configured through
  `llm_int8_skip_modules`, which keeps the task head in full precision.
- Recursion happens before replacement, so a child is converted while its
  parent still holds the original reference.
- Weights are loaded into the 4-bit layer at full precision and quantized by
  the `.to(device)` call, not by `load_state_dict`. Moving the module is what
  performs the quantization.
"""


import torch
import torch.nn as nn
import bitsandbytes as bnb


def swap_linear_to_4bit(module: nn.Module,
                        device: str = "cuda",
                        quant_type: str = "nf4",              # "nf4" or "fp4"
                        compute_dtype=torch.bfloat16):
    """
    Replace nn.Linear with bnb 4-bit linears, load fp16/bf16 weights,
    and quantize by moving to CUDA.
    """
    # recurse first
    for name, child in list(module.named_children()):
        swap_linear_to_4bit(child, device=device, quant_type=quant_type, compute_dtype=compute_dtype)

        if isinstance(child, nn.Linear):
            qlin = bnb.nn.Linear4bit(
                input_features=child.in_features,
                output_features=child.out_features,
                bias=(child.bias is not None),
                quant_type=quant_type,            # "nf4" typical for QLoRA
                compute_dtype=compute_dtype,
            )
            # load fp16/bf16 state into the 4-bit layer (bnB will quantize on .to("cuda"))
            qlin.load_state_dict(child.state_dict(), strict=True)
            setattr(module, name, qlin)

    # IMPORTANT: quantization happens on .to("cuda")
    module.to(device)
    return module