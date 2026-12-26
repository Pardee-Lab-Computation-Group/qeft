"""
Encoder-only T5 heads for the T5-family protein language models.

The Hugging Face T5 checkpoints ship an encoder-decoder; every downstream task in this
study is a sequence- or token-level prediction from the encoder alone. These classes
wrap `T5EncoderModel` (no decoder is constructed, so no decoder weights are loaded,
trained or quantized) and attach the appropriate head.

Loading the full encoder-decoder and reading its encoder output is not equivalent: the
parameter count, the memory profile and the set of modules LoRA targets all differ. Use
these classes for every T5-family run.

Classes
-------
* `T5EncoderForSequenceClassification` -- pooled encoder output through
  `T5ClassificationHead`. `num_labels == 1` selects regression (MSE); `num_labels > 1`
  selects classification (cross-entropy).
* `T5EncoderForTokenClassification`    -- per-residue head, used for secondary structure.

Both return the standard Transformers output objects, so they drop into `Trainer`
unchanged.
"""
import torch
import torch.nn as nn
from typing import Optional, Union, Tuple

from transformers import T5EncoderModel, T5Config
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.models.t5.modeling_t5 import T5ClassificationHead
from transformers.modeling_outputs import TokenClassifierOutput


class T5EncoderForSequenceClassification(T5EncoderModel):
    """
    Encoder-only T5 for sequence-level classification / regression.

    - Uses T5EncoderModel under the hood (no decoder)
    - Uses T5ClassificationHead on top of pooled encoder outputs
    - num_labels == 1 -> regression (MSE)
    - num_labels  >  1 -> classification (CrossEntropy)
    """

    def __init__(self, config: T5Config):
        super().__init__(config)

        self.num_labels = config.num_labels
        # Standard T5 classification head (dense -> tanh -> dense)
        self.classification_head = T5ClassificationHead(config)

        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, SequenceClassifierOutput]:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        # Encoder-only forward
        encoder_outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        last_hidden_state = encoder_outputs.last_hidden_state  # (batch, seq, hidden)

        # ---- mask-aware mean pooling over residues ----
        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)  # (B, L, 1)
            summed = (last_hidden_state * mask).sum(dim=1)                  # (B, H)
            denom = mask.sum(dim=1).clamp(min=1e-6)
            pooled = summed / denom                                         # (B, H)
        else:
            pooled = last_hidden_state.mean(dim=1)

        # ---- classification head ----
        logits = self.classification_head(pooled)                           # (B, num_labels)

        loss = None
        if labels is not None:
            if self.num_labels == 1:
                # Regression: MSE over a single output per sequence
                labels = labels.to(logits.dtype).view(-1)
                preds = logits.view(-1)
                loss_fct = nn.MSELoss()
                loss = loss_fct(preds, labels)
            else:
                # Classification: integer labels [0 .. num_labels-1]
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits.view(-1, self.num_labels),
                                labels.view(-1))

        if not return_dict:
            output = (logits,) + encoder_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class T5EncoderForTokenClassification(T5EncoderModel):
    """
    Encoder-only T5 for per-token (per-residue) classification.

    Example: per-residue secondary structure, binding site labels, etc.
    """

    def __init__(self, config: T5Config):
        super().__init__(config)

        self.num_labels = config.num_labels

        classifier_dropout = getattr(config, "classifier_dropout", config.dropout_rate)
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(config.d_model, config.num_labels)

        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,  # (B, L)
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, TokenClassifierOutput]:

        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        encoder_outputs = super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        sequence_output = encoder_outputs.last_hidden_state  # (B, L, H)

        sequence_output = self.dropout(sequence_output)
        logits = self.classifier(sequence_output)            # (B, L, num_labels)

        loss = None
        if labels is not None:
            # We assume standard token classification: ignore_index for padding tokens
            loss_fct = nn.CrossEntropyLoss()
            # Flatten (B*L, num_labels) vs (B*L)
            loss = loss_fct(
                logits.view(-1, self.num_labels),
                labels.view(-1),
            )

        if not return_dict:
            output = (logits,) + encoder_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return TokenClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def _init_weights(self, module):
        """Initialize the weights - called by post_init()"""
        super()._init_weights(module)

        if isinstance(module, nn.Linear) and module is self.classifier:
            # Initialize classifier with small std suitable for fp16
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
