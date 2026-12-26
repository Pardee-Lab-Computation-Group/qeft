"""
Build the train/validation/test split and tokenize it.

`prepare_dataset_for_training` turns a `torch.utils.data.Dataset` into a
HuggingFace `DatasetDict` with an 80/10/10 partition, then maps the model's
tokenizer over each split.

Implementation details
----------------------
- The partition is drawn on POSITIONAL index at a fixed seed, so it depends on
  the row order the dataset class produces. A source whose rows arrive in a
  different order yields a different test set at the same seed.
- Callers pass `DATASET_SPLIT_SEED` from `_constants.run_defaults`, not the
  training seed. Every model, task and training seed sees an identical
  partition, which is what makes the paired comparison valid.
- `trunc_side` selects which end of an over-long sequence is dropped and is
  forwarded to the model's `encode`. Every caller here passes `"right"`.
"""


from typing import Sequence
from datasets import Dataset

from _constants.values import INPUT_NAME


def partition_dataset(
    dataset,
    feature_column: str,
    target_column: str,
    seed: int = 42,
):
    """Draw the 80/10/10 partition. No model, no tokenizer, no GPU.

    Only the split defines which sequences are held out, so it is callable on
    its own: split membership can be exported without constructing a model, and
    the export and the training path share this one implementation.

    `train_test_split(shuffle=True, seed=...)` permutes POSITIONAL indices, so
    the partition depends on the row order `dataset.data` presents; an exported
    split is therefore keyed by sequence rather than by position.
    """
    base_dataset = Dataset.from_pandas(
        dataset.data[[feature_column, target_column]],
        preserve_index=False
    )
    processed_dataset = base_dataset.rename_columns(
        {feature_column: INPUT_NAME, target_column: "labels"}
    )

    tmp = processed_dataset.train_test_split(test_size=0.2, shuffle=True, seed=seed)
    rest = tmp["test"].train_test_split(test_size=0.5, shuffle=True, seed=seed)
    return {
        "train": tmp["train"],
        "validation": rest["train"],
        "test": rest["test"]
    }, processed_dataset


def prepare_dataset_for_training(
    dataset, 
    model_class, 
    feature_column: str, 
    target_column: str,
    seed: int = 42,
    trunc_side: str = "right",
    map_ds: Sequence[str] = ["train", "validation", "test"]
):
    split, processed_dataset = partition_dataset(
        dataset, feature_column, target_column, seed=seed
    )

    ret = {}
    for ds in map_ds:
        if not ds in split:
            continue

        print(f"Mapping {ds} dataset...")
        ret[ds] = split[ds].map(
            model_class.encode,
            fn_kwargs={"trunc_side": trunc_side},
            remove_columns=processed_dataset.column_names
        )

    return ret
