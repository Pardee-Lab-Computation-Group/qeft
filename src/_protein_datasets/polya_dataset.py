"""
Poly(A)-binding protein deep mutational scan (PABP_YEAST_Melamed_2013), as a torch
`Dataset`.

One of the six tasks reported in the paper. Every record is a 577-aa PABP variant and
the target is the DMS fitness score, so the task is regression and is scored by
Spearman correlation. The 37,708 variants are a single-parent library (1,187 single and
36,521 double mutants) whose substitutions fall only in residues 126-200, so 75
positions vary; `docs/datasets.md` reports the full composition.

Paper: Melamed et al. 2013, *RNA* 19(11):1537-51
Canonical record: ProteinGym `DMS_sub_122` / `PABP_YEAST_Melamed_2013`

`PolyADataset.__init__` downloads a preprocessed CSV into `DATASETS_PATH` on first
construction, reads it with pandas and serves `{"mutated_sequence": ..., "labels":
...}` dicts; `mutated_sequence` is the input column and `DMS_score` the target, cast to
float32.

Implementation details
----------------------
* Every sequence is 577 aa and every one is cut to 512 tokens by
  `ProtModel.encode` (`max_length=512`, right truncation), so the final 65 residues
  are never seen. The mutated positions all lie inside the retained prefix.
* The download URL is a "publish to web" CSV export of a Google Sheet on an anonymous
  account that nobody here controls, and the share can be revoked at any time. The
  processed splits drawn from this CSV are deposited with the data record, so the
  partition survives the link; see `docs/datasets.md`.
* Row order matters. The train/validation/test split is drawn on positional index
  (`_finetune/processing.prepare_dataset_for_training`, seed 11235), so repointing the
  loader at ProteinGym would change the split unless the rows arrive in the same order.
* Running this module as a script downloads the same CSV into the working directory.
  It is a connectivity check, not part of the pipeline.
"""

import os

import torch
import torch.utils.data
import wget
import pandas as pd

from _constants.paths import DATASETS_PATH


class PolyADataset(torch.utils.data.Dataset):
    """
    Deep Mutational Scanning dataset for Poly(A) Binding Protein (DMS_sub_122).
    If a local copy of the processed dataset does not exist, download it and
    saves it to a file. Then load the saved file into a Pandas dataframe.

    Input Data Column: Amino acid sequence for the protein variant.
    Target Data Column: The fitness/activity score from DMS experiment.
    """

    def __init__(self) -> None:
        self._id = "polya"
        URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRCJrwtt1ihYX2lR4wA6xPG2NmE8ZUd4FJG1jHxUMSz_rAI1UUQvRR55ghpCqc4RtXdsmqDe33teeZF/pub?gid=1902219523&single=true&output=csv"
        CSV_NAME = "polyA_dataset.csv"
        self.path = DATASETS_PATH + "/"
        if not os.path.exists(self.path):
            os.makedirs(self.path)

        # Check if the file exists yet or we need to download it
        if not os.path.isfile(self.path + CSV_NAME):
            wget.download(URL, self.path + CSV_NAME)

        # Now that the file exists, we can load the csv into our dataframe
        self.data = pd.read_csv(self.path + CSV_NAME)

        self.input_col_name = "mutated_sequence"
        self.target_col_name = "DMS_score"

        self.inputs = self.data[[self.input_col_name]]
        self.targets = self.data[self.target_col_name]

    def __getitem__(self, idx: int) -> dict:
        item = self.inputs.iloc[idx].to_dict()
        item["labels"] = torch.tensor(self.targets.iloc[idx], dtype=torch.float32)
        return item

    def __len__(self) -> int:
        return self.targets.size


if __name__ == "__main__":
    print("Trying to download")

    url = "https://docs.google.com/spreadsheets/d/e/2PACX-1vRCJrwtt1ihYX2lR4wA6xPG2NmE8ZUd4FJG1jHxUMSz_rAI1UUQvRR55ghpCqc4RtXdsmqDe33teeZF/pub?gid=1902219523&single=true&output=csv"
    wget.download(url)
