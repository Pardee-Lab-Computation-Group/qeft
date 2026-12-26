"""
Model factory: loads a protein language model for a task and attaches the adaptation
method requested.

`ProtModel` is the abstract base; each family (ESM-2, ESMC, ProtT5, Ankh, ProtBert,
Profluent-E1, ...) subclasses it to supply its tokenizer and, where the
HuggingFace Auto classes do not fit, its own loading path. `init_model(task, method)`
is the entry point.

Methods
-------
FULL    all weights trainable, loaded in the checkpoint dtype (fp32 here).
Q       4-bit NF4 base, no adapters.
QLORA   4-bit NF4 base + LoRA adapters, prepared via
        `prepare_model_for_kbit_training`.
LORA    bf16 base + LoRA adapters; the unquantized counterpart of QLORA.

Important details
-----------------
- The LORA path must not call `prepare_model_for_kbit_training`. That function
  upcasts every fp16/bf16 parameter that is not `Params4bit` to fp32. With no
  quantized weights present that is the whole base model, which would turn the arm
  into an fp32-vs-NF4 comparison instead of a bf16-vs-NF4 one. Its useful effects
  (freezing the base, enabling input grads for gradient checkpointing) are performed
  explicitly instead. See `_set_lora_for_model`.
- `base_dtype` is injected into every `from_pretrained` call by
  `_ensure_safe_kwargs`, and is set only by the LORA path. Note that transformers
  4.48 spells this kwarg `torch_dtype`.
- `_assert_base_dtype` runs after adapters are attached and raises if the storage
  dtype is not what the method promised; the histogram it prints is also recorded in
  each run's manifest.
- LoRA target modules differ per family and are set by the subclasses. Where a
  subclass passes `None`, PEFT falls back to its own default for that architecture.
- No model rides a moving branch head. `revision` defaults to `None`, which
  resolves against `MODEL_REVISIONS` in `_constants/run_defaults.py`, and that
  lookup raises for a repository it does not know. `_ensure_safe_kwargs` threads
  the resolved SHA into both `revision` and `code_revision` on every
  `from_pretrained`, so the weights and the `trust_remote_code` modelling code
  are pinned together. Subclasses pass `revision` explicitly only when one
  wrapper serves several hub repositories and the id is not yet known at the
  point of the `super().__init__` call -- none currently do.
"""

from pathlib import Path
from typing import Literal, cast
import gc
from enum import StrEnum
from abc import ABC, abstractmethod
from inspect import Parameter, signature

import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer
)
from peft import (
    get_peft_model, # type: ignore
    prepare_model_for_kbit_training, # type: ignore
    TaskType as PeftTaskType, # type: ignore
    LoraConfig,# type: ignore
)

from _constants.values import INPUT_NAME
from _constants.paths import MODELS_PATH
from _constants.run_defaults import model_revision
from _models.t5 import T5EncoderForSequenceClassification, T5EncoderForTokenClassification

class ModelName(StrEnum):
    ESM2 = "esm2"
    PROLLAMA = "prollama"
    PROTBERT = "protbert"
    PROTGPT2 = "protgpt2"
    PROTT5 = "prott5"
    ESMC = "esmc"
    ANKH = "ankh"
    ANKH3 = "ankh3"
    ESM3 = "esm3"
    PROGEN2 = "progen2"
    PROTEINGLM = "proteinglm"
    PROFLUENT = "profluent"

class Task(StrEnum):
    REGRESSION = "regression"
    MASKED = "masked"
    CAUSAL = "causal"
    TOKEN = "token"
    BASE = "base"

class ModelMethod(StrEnum):
    FULL = "full"
    LORA = "lora"
    Q = "q"
    QLORA = "qlora"


class ProtModel(ABC):
    """
    Base model factory for various protein models.
    """

    def __init__(
        self,
        model_id: str,
        name: ModelName,
        lora_target_modules: list[str] | str | None = None,
        qlora_skip_modules: list[str] | str | None = None,
        trust_remote_code: bool = False,
        revision: str | None = None
    ) -> None:
        self.model_id = model_id
        self.name = name
        self.trust_remote_code = trust_remote_code
        self.model_dir = None

        # `None` means "take the pin from MODEL_REVISIONS", which is the only
        # path any subclass uses. The lookup raises for an unlisted repository
        # rather than defaulting to `main`, so adding a model to `_models/`
        # without recording its revision fails at construction time.
        self.revision = revision or model_revision(model_id)

        # Storage dtype for the base weights, injected into every
        # `from_pretrained` call by `_ensure_safe_kwargs`. `None` means "use the
        # checkpoint's own dtype", which for every model here is fp32. Only the
        # unquantized LoRA arm overrides it -- see `init_model`.
        self.base_dtype: torch.dtype | None = None

        self.tokenizer: PreTrainedTokenizer = self._get_tokenizer()

        self.lora_config = LoraConfig(
            r=8,
            lora_alpha=32,
            target_modules=lora_target_modules,
            lora_dropout=0.05,
            bias="none",
            modules_to_save=[
                "classification_head",
                "classifier",
                "pre-classifier",
                "sequence_head"
            ]
        )

        #: Set by `restrict_modules_to_save` when an archived adapter is being
        #: reloaded for evaluation. See that method for why it is needed.
        self._modules_to_save_overridden = False

        self.q_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=qlora_skip_modules,
        )

    
    def restrict_modules_to_save(self, names: list[str]) -> None:
        """Match `modules_to_save` to an archived adapter before reloading it.

        `self.lora_config` lists every head name used anywhere in the study, and
        PEFT keeps the ones the model actually has. That is right for training
        and wrong for reloading an adapter trained under an earlier version of
        this list: PEFT wraps a head the archived run never wrapped, then
        `set_peft_model_state_dict` looks for weights the file does not contain
        and raises `KeyError`.

        `ESMplusplusForSequenceClassification` subclasses
        `ESMplusplusForMaskedLM`, so it carries a `sequence_head` (the MLM head,
        unused for classification) alongside its `classifier`. An adapter
        trained before `"sequence_head"` entered the list records only
        `["classifier", "score"]` in its `adapter_config.json`, and PEFT then
        raises `KeyError: 'base_model.model.sequence_head.0.weight'` on reload.

        Passing the archived `adapter_config.json`'s own list makes the reloaded
        structure identical to the trained one, whenever the run was trained.
        """
        self.lora_config.modules_to_save = list(names)
        self._modules_to_save_overridden = True

    def init_model(
        self, 
        task: Task, 
        method: ModelMethod,
        model_dir: Path | str | None = None
    ) -> torch.nn.Module:
        self.model_dir = model_dir

        match method:
            case ModelMethod.FULL:
                model = self.get_model(task)
            case ModelMethod.LORA:
                # bf16 base weights: the unquantized counterpart of QLoRA's NF4
                # storage, with the same bf16 compute path. Without this the base
                # would load in the checkpoint's fp32 and the arm would compare
                # fp32-LoRA against NF4-LoRA -- two changes at once, not one.
                self.base_dtype = torch.bfloat16
                model = self.get_model(task)
                model = self._set_lora_for_model(model, task, quantized=False)
            case ModelMethod.Q:
                model = self.get_model(task, self.q_config)
            case ModelMethod.QLORA:
                model = self.get_model(task, self.q_config) 
                model = self._set_lora_for_model(model, task, quantized=True)
            case _:
                raise ValueError(f"Invalid model method '{method}' specified.")

        model.model_method = method
        self._model = model

        return model


    def get_model(
        self, 
        task: Task | None = None,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        match task:
            case Task.REGRESSION:
                model = self._get_model_for_seq_cls(q_config)
            case Task.TOKEN:
                model = self._get_model_for_token_cls(q_config)
            case Task.CAUSAL:
                model = self._get_model_for_causal_LM(q_config)
            case Task.MASKED:
                model = self._get_model_for_masked_LM(q_config)
            case _:
                model = self._get_model(q_config)

        # The two causal models ship no pad token, so batching fails without
        # one; reusing EOS is the documented workaround. Applied for every task
        # because the collator pads regardless of head type.
        if self.name in (
            ModelName.PROLLAMA,
            ModelName.PROTGPT2
        ):
            model.config.pad_token_id = model.config.eos_token_id

        return model


    def _get_model(
        self,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        model = AutoModel.from_pretrained(
            self.model_dir or self.model_id,
            quantization_config=q_config,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs()
        )

        return model


    def _ensure_safe_kwargs(self) -> dict:
        kwargs = {
            "revision": self.revision,
            "code_revision": self.revision
        }

        # transformers 4.48 spells this `torch_dtype`; later versions renamed it
        # to `dtype`. Pinned here, so the old name is correct.
        if self.base_dtype is not None:
            kwargs["torch_dtype"] = self.base_dtype

        if self.name in (
            ModelName.PROTT5,
            ModelName.ANKH,
            ModelName.ANKH3
        ):
            del kwargs["code_revision"]

        return kwargs

    
    def _get_model_for_seq_cls(
        self,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        if not self.name in (
            ModelName.ESM2,
            ModelName.PROTBERT,
            ModelName.PROTGPT2,
            ModelName.PROTT5,
            ModelName.ESMC,
            ModelName.ANKH,
            ModelName.ANKH3,
            ModelName.PROFLUENT,
        ):
            raise ValueError(f"{self.name} does not support an auto model for sequence classificaiton.")
        
        _model = AutoModelForSequenceClassification
        if self.name in (
            ModelName.PROTT5,
            ModelName.ANKH,
            ModelName.ANKH3
        ):
            _model = T5EncoderForSequenceClassification

        model = _model.from_pretrained(
            self.model_dir or self.model_id,
            device_map=0,
            quantization_config=q_config,
            num_labels=1,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs()
        )

        return model
    

    def _get_model_for_token_cls(
        self,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        if not self.name in (
            ModelName.ESM2,
            ModelName.PROTBERT,
            ModelName.PROTGPT2,
            ModelName.PROTT5,
            ModelName.ESMC,
            ModelName.ANKH,
            ModelName.ANKH3,
            ModelName.PROFLUENT,
        ):
            raise ValueError(f"{self.name} does not support an auto model for token classificaiton.")
        
        _model = AutoModelForTokenClassification
        if self.name in (
            ModelName.PROTT5,
            ModelName.ANKH,
            ModelName.ANKH3
        ):
            _model = T5EncoderForTokenClassification

        model = _model.from_pretrained(
            self.model_dir or self.model_id,
            device_map=0,
            quantization_config=q_config,
            num_labels=3,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs()
        )

        return model
    

    def _get_model_for_causal_LM(
        self,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        if not self.name in (
            ModelName.PROLLAMA,
            ModelName.PROTGPT2,
            ModelName.PROGEN2,
            ModelName.PROTEINGLM
        ):
            raise ValueError(f"{self.name} does not support an auto model for causal LM.")

        model = AutoModelForCausalLM.from_pretrained(
            self.model_dir or self.model_id,
            device_map=0,
            quantization_config=q_config,
            cache_dir=MODELS_PATH,
            trust_remote_code=self.trust_remote_code,
            **self._ensure_safe_kwargs()
        )

        return model
    

    def _get_model_for_masked_LM(
        self,
        q_config: BitsAndBytesConfig | None = None
    ) -> torch.nn.Module:
        raise NotImplementedError()


    def _set_lora_for_model(
        self,
        model: torch.nn.Module,
        task: Task,
        quantized: bool = True
    ) -> torch.nn.Module:
        """
        Attach LoRA adapters, preparing the base model for training first.

        `quantized` selects how that preparation happens, and the two paths are
        not interchangeable:

        - `quantized=True` (QLoRA) uses `prepare_model_for_kbit_training`. Base
          weights are `Params4bit` and are left alone; layernorms, embeddings and
          the head are promoted to fp32, which is the standard QLoRA recipe.
        - `quantized=False` (plain LoRA) must NOT call it. That function upcasts
          every fp16/bf16 parameter that is not `Params4bit` to fp32 -- with no
          quantized weights present, that is the entire base model. The arm would
          then compare fp32-LoRA against NF4-LoRA, varying storage precision and
          low-rank adaptation together, which is the confound the bf16 LoRA arm
          exists to remove. Its two useful side effects (freezing the base, and
          enabling input grads so gradient checkpointing works through a frozen
          base) are done explicitly here instead, leaving the base in bf16.
        """
        if task == Task.REGRESSION:
            self.lora_config.task_type = PeftTaskType.SEQ_CLS
        elif task == Task.CAUSAL:
            self.lora_config.task_type = PeftTaskType.CAUSAL_LM
        elif task == Task.TOKEN:
            self.lora_config.task_type = PeftTaskType.TOKEN_CLS
        else:
            print(f"WARNING: No task type set in LoraConfig for this lora model with task '{task}'")

        model.gradient_checkpointing_enable()

        if quantized:
            model = prepare_model_for_kbit_training(model)
        else:
            for param in model.parameters():
                param.requires_grad = False
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        for n, p in model.named_parameters():
            if "classification_head." in n \
            or "classifier." in n \
            or "sequence_head." in n \
            or "pre-classifier." in n:
                p.requires_grad = True
                p.data = p.data.to(torch.float32)
                
        model = cast(PreTrainedModel, model)
        model = get_peft_model(model, self.lora_config)

        self._assert_base_dtype(model, quantized)

        return model


    @staticmethod
    def _assert_base_dtype(model: torch.nn.Module, quantized: bool) -> None:
        """
        Fail loudly if the base weights are not stored as intended.

        A wrong storage dtype does not raise on its own; it changes what the arm
        measures, so it is asserted rather than assumed. The histogram is printed
        either way, so every run log records the dtypes that were actually loaded.
        """
        hist: dict[str, int] = {}
        for _, param in model.named_parameters():
            key = param.__class__.__name__ if param.__class__.__name__ == "Params4bit" \
                else str(param.dtype).replace("torch.", "")
            hist[key] = hist.get(key, 0) + 1

        n_4bit = hist.get("Params4bit", 0)
        n_bf16 = hist.get("bfloat16", 0)
        # Stashed on the model so the run manifest can record it without recomputing.
        model.base_dtype_histogram = hist
        print(f"[dtype audit] quantized={quantized} base-parameter tensors: {hist}")

        if quantized and n_4bit == 0:
            raise RuntimeError(
                "QLoRA was requested but no Params4bit tensors are present -- the "
                "4-bit path did not engage. Check bitsandbytes and the quantization "
                f"config. Histogram: {hist}"
            )
        if not quantized:
            if n_4bit:
                raise RuntimeError(
                    "Unquantized LoRA was requested but Params4bit tensors are "
                    f"present. Histogram: {hist}"
                )
            if n_bf16 == 0:
                raise RuntimeError(
                    "Unquantized LoRA was requested but no bf16 base weights "
                    "survived -- the base has been upcast, most likely by "
                    "prepare_model_for_kbit_training. This would compare fp32-LoRA "
                    f"against NF4-LoRA rather than isolating quantization. "
                    f"Histogram: {hist}"
                )


    @staticmethod
    def clear_cache():
        with torch.no_grad():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        gc.collect()


    @abstractmethod
    def _get_tokenizer(self) -> PreTrainedTokenizer:
        raise NotImplementedError
    
    
    
    def encode(self, inputs, trunc_side: str = "right") -> BatchEncoding:
        seq = inputs[INPUT_NAME]
        labels = inputs["labels"]

        self.tokenizer.truncation_side = trunc_side
        
        # --- Regression: single scalar ---
        if not isinstance(labels, (list, tuple)):
            enc = self.tokenizer(
                seq, truncation=True, max_length=512, padding=False, return_tensors=None
            )
            enc["labels"] = float(labels)
            return enc

        # --- Token classification: 1 label per residue ---
        # 1) Encode WITHOUT specials to know exactly how many residue tokens survive truncation
        base = self.tokenizer(
            seq,
            add_special_tokens=False,
            truncation=True,
            max_length=512,
            padding=False,
            return_tensors=None,
        )
        base_ids = base["input_ids"]
        seq_labels = list(labels)[: len(base_ids)]  # truncate labels to kept residues

        # 2) Encode WITH specials (what the model will see)
        enc = self.tokenizer(
            seq,
            add_special_tokens=True,
            truncation=True,
            max_length=512,
            padding=False,
            return_tensors=None,
            return_special_tokens_mask=True,  # may be imperfect; we handle fallbacks
        )
        input_ids = enc["input_ids"]

        # 3) Obtain a reliable special-tokens mask, with fallbacks
        mask = enc.get("special_tokens_mask")
        if mask is None or len(mask) != len(input_ids):
            # fall back to computing mask from tokenizer's special ids
            special_ids = set(getattr(self.tokenizer, "all_special_ids", []) or [])
            mask = [1 if tok_id in special_ids else 0 for tok_id in input_ids]

        # If even now the number of "non-special" tokens doesn't match the number of residue labels,
        # clamp by consuming labels only up to their count and mark any extra as -100.
        aligned = []
        j = 0
        for is_special in mask:
            if is_special:
                aligned.append(-100)
            else:
                if j < len(seq_labels):
                    aligned.append(int(seq_labels[j]))
                    j += 1
                else:
                    # tokenizer claims there's another non-special token, but we ran out of residues
                    aligned.append(-100)

        # 4) Final safety: ensure lengths match exactly
        if len(aligned) < len(input_ids):
            aligned.extend([-100] * (len(input_ids) - len(aligned)))
        elif len(aligned) > len(input_ids):
            aligned = aligned[: len(input_ids)]


        enc["labels"] = aligned
        # never pass mask to the model
        enc.pop("special_tokens_mask", None)
        return enc
    
    
    @abstractmethod
    def decode(self, outputs) -> list[str] | str:
        raise NotImplementedError
    
    
    
