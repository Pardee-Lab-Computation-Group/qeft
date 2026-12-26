"""
ProLLaMA, wrapped as a `ProtModel`.

https://arxiv.org/abs/2402.16445
https://huggingface.co/GreatCaptainNemo/ProLLaMA_Stage_1
~7B parameters, a LLaMA decoder continued-pretrained on protein sequences.
Input is n x m for batch size n and sequence length m; output is n x u for
generated length u.

Subroutines
-----------
__init__              : hands the hub id to `ProtModel`, targeting the four
                        attention projections with LoRA.
_get_tokenizer        : `LlamaTokenizer` at the pinned revision, with the pad
                        token aliased to EOS (LLaMA ships no pad token).
encode / decode       : plain tokenizer round-trip; no label alignment, since
                        this model is only used for unconditional generation.
get_generation_config : the sampling settings used for every published
                        ProLLaMA generation run.
generate              : runs `get_generation_config` under `no_grad` on CUDA
                        when available.

Non-obvious implementation details
----------------------------------
- `ProtModel.get_model` copies `eos_token_id` onto `config.pad_token_id` for
  this model, which the generation path needs and the checkpoint omits.
- The revision is pinned in `MODEL_REVISIONS` (`_constants/run_defaults.py`)
  and resolved by `ProtModel.__init__`; `_get_tokenizer` passes the same SHA.
"""

from typing import cast

import torch
from transformers import (
    BatchEncoding, 
    LlamaTokenizer,
    PreTrainedTokenizer,
    GenerationConfig
)

from _constants.values import INPUT_NAME
from _models.prot_model import ModelName, ProtModel




class ProLlama(ProtModel):
    """
    ProLlama model.
    """

    def __init__(self) -> None:
        super().__init__(
            "GreatCaptainNemo/ProLLaMA_Stage_1", 
            ModelName.PROLLAMA,
            lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            qlora_skip_modules=["score", "mlp", "lm_head"]
        )


    def _get_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = LlamaTokenizer.from_pretrained(
            self.model_id,
            revision=self.revision,
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer = cast(PreTrainedTokenizer, tokenizer)
        return tokenizer


    def encode(self, inputs: list[str] | str) -> BatchEncoding:
        return self.tokenizer(inputs, return_tensors="pt")
    

    def decode(self, outputs: torch.Tensor) -> str:
        return self.tokenizer.decode(outputs, skip_special_tokens=True)


    def get_generation_config(self, length):
        return GenerationConfig(
            temperature=0.2,
            top_k=40,
            top_p=0.9,
            do_sample=True,
            num_beams=1,
            repetition_penalty=1.2,
            max_new_tokens=400,
        )


    def generate(
        self, 
        model_instance: torch.nn.Module,
        length: int, 
        seed_seq: str = ""
    ) -> str:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_text = self.encode(seed_seq)
        model_instance.eval()
        with torch.no_grad():
            generation_output = model_instance.generate(
                input_ids=input_text["input_ids"].to(device),
                attention_mask=input_text["attention_mask"].to(device),
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id,
                generation_config=self.get_generation_config(length),
            )
        s = generation_output[0]
        decoded = self.decode(s)
        return decoded