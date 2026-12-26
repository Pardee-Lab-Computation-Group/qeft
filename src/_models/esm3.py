"""
ESM3, wrapped as a `ProtModel`.

https://github.com/evolutionaryscale/esm
https://huggingface.co/EvolutionaryScale/esm3-sm-open-v1
1.4B parameters. Used only for unconditional sequence generation.

Subroutines
-----------
__init__   : records the hub id and the LoRA / quantization module lists on
             `ProtModel`, but does not load anything.
init_model : loads through the ESM SDK rather than transformers, and supports
             only `Task.CAUSAL`. `ModelMethod.Q` swaps every `nn.Linear` to
             4-bit NF4 via `_utils.quantization.swap_linear_to_4bit`; LORA and
             QLORA raise `NotImplementedError`.
generate   : masked-diffusion generation over the sequence track. Builds the
             set of non-canonical token ids once and passes it as
             `invalid_ids`, so the sampler can only emit the 20 standard amino
             acids.
_get_tokenizer / encode / decode : unused; ESM3 tokenizes internally.

Non-obvious implementation details
----------------------------------
- The ESM SDK's `ESM3.from_pretrained("esm3-open")` takes no `revision`
  argument, so this is the one model whose revision cannot be pinned at the
  call site. `MODEL_REVISIONS` (`_constants/run_defaults.py`) records the
  snapshot the archived generation runs used, marked as recorded rather than
  enforced; reproducing them exactly needs that snapshot in the Hugging Face
  cache before the SDK is asked for the model.
- Only the sequence track is generated. The structure track is deliberately
  left alone: structures for the generated sequences are predicted downstream
  by Boltz-2, so that every model in the comparison is folded the same way.
"""



import torch
import bitsandbytes as bnb
from peft import LoraConfig, get_peft_model
from peft.utils.other import prepare_model_for_kbit_training
from esm.models.esm3 import ESM3 as _ESM3
from esm.sdk.api import ESM3InferenceClient, ESMProtein, GenerationConfig
from transformers import PreTrainedTokenizer

from _models.prot_model import ModelMethod, ModelName, ProtModel, Task
from _utils.quantization import swap_linear_to_4bit



class ESM3(ProtModel):
    """
    ESM 3 generative model.
    """

    def __init__(self) -> None:
        super().__init__(
            "EvolutionaryScale/esm3-sm-open-v1",
            ModelName.ESM3,
            lora_target_modules=["layernorm_qkv.1", "out_proj", "proj", "ffn.1", "ffn.3"],
            qlora_skip_modules=["output_heads"]
        )


    def init_model(
        self,
        task: Task,
        method: ModelMethod
    ) -> torch.nn.Module:
        model: torch.nn.Module = _ESM3.from_pretrained("esm3-open")

        if task != Task.CAUSAL:
            raise NotImplementedError("Tasks other than CAUSAL not implemented for ESM3.")

        if method in (ModelMethod.LORA, ModelMethod.QLORA):
            raise NotImplementedError("LORA setup not implemented for ESM3")

        if method == ModelMethod.Q:
            model = swap_linear_to_4bit(model)

        model.model_method = method
        self._model = model

        return model


    def generate(
        self,
        model_instance: ESM3InferenceClient,
        length: int | None = None,
        seq: str | None = None,
        num_steps: int = 20,
        temp: float = 1.0,
        until_vaid: bool = True
    ) -> str:
        assert length or seq
        seq = seq or "_"*length

        tok = model_instance.tokenizers.sequence
        id_to_tok = {i: tok._convert_id_to_token(i) for i in range(tok.vocab_size)}
        canonical = set("ACDEFGHIKLMNPQRSTVWY")
        forbidden_ids = [
            i for i, t in id_to_tok.items()
            if t not in canonical
        ]

        while True:
            pro = ESMProtein(sequence=seq)
            pro = model_instance.generate(
                pro, 
                GenerationConfig(
                    track="sequence", 
                    num_steps=num_steps, 
                    temperature=temp,
                    invalid_ids=forbidden_ids
                )
            )

            # NOTE: Not generating structure via ESM3, just here for ref
            
            return pro.sequence


    def _get_tokenizer(self):
        pass


    def encode(self):
        pass


    def decode(self):
        pass




