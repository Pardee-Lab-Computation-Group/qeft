"""
GB1 four-mutation fitness landscape (FLIP), as a torch `Dataset`.

One of the six tasks reported in the paper. Every sequence is the GB1 binding domain
with four positions mutated, and the target is a measured fitness score, so the task is
regression and is scored by Spearman correlation.

Because the variants differ at only four positions, the sequences are near-identical to
one another; `docs/datasets.md` reports the mutational composition.

Downloads `four_mutations_full_data.csv.zip` into `DATASETS_PATH` on first construction
and serves `(sequence, Fitness)` pairs.
"""
from typing import Any
import os
import wget

from torch.utils.data import Dataset
import pandas as pd
import zipfile

from _constants.paths import DATASETS_PATH


class Gb1(Dataset):
    def __init__(self):
        self.input_col_name = "sequence"
        self.target_col_name = "Fitness"
        self.url = "https://github.com/J-SNACKKB/FLIP/raw/e74069fe09490c6a44a8d7ff8c2811b61f24ec82/splits/gb1/four_mutations_full_data.csv.zip"
        self.filename = "four_mutations_full_data.csv.zip"
        self.target_column = self.target_col_name
        self.path = DATASETS_PATH + "/GB1_four_mutations"

        if not os.path.exists(self.path):
            os.makedirs(self.path)
        if not os.path.isfile(self.path + "/" + self.filename):
            wget.download(self.url, out=self.path + "/" + self.filename)

        # Unzipping
        with zipfile.ZipFile(self.path + "/" + self.filename) as z:
            with z.open("four_mutations_full_data.csv") as f:
                self.data = pd.read_csv(f)
        self.length = len(self.data)

    def __len__(self):
        return self.length

    def __getitem__(self, index) -> Any:
        row = self.data.iloc[index]
        sequence = row[self.input_col_name]
        score = row[self.target_col_name]
        return sequence, score
