"""
Protein stability dataset (TAPE), as a torch `Dataset`.

One of the six tasks reported in the paper. The target `stability_score` is continuous,
so the task is regression scored by Spearman correlation.

The raw records store the score as a one-element list; `__init__` unwraps it, which is
why the dataframe column is a scalar rather than a sequence.

Splits: `train`, `valid`, `test`. Downloads and extracts the LMDB archive into
`DATASETS_PATH` on first construction and reads it through
`convert_to_pd_df.lmdb_to_dataframe`.
"""
import os
import tarfile

import torch
import wget

from _constants.paths import DATASETS_PATH
from _protein_datasets.convert_to_pd_df import lmdb_to_dataframe


class StabilityDataset(torch.utils.data.Dataset):
    def __init__(self, split):
        self._id = "stability"
        URL = "http://s3.amazonaws.com/songlabdata/proteindata/data_pytorch/stability.tar.gz"
        self.gz_file = "stability.tar.gz"
        self.file_name = f"stability_{split}.lmdb"
        self.path = DATASETS_PATH + "/stability_dataset"
        self.extracted_file = f"stability/stability_{split}.lmdb"

        self.input_col_name = "primary"
        self.target_col_name = "stability_score"

        if split not in ("train", "valid", "test"):
            raise ValueError(
                f"Unrecognized split: {split}. "
                f"Must be one of ['train', 'valid', 'test']"
            )

        if not os.path.exists(self.path):
            os.makedirs(self.path)
        if not os.path.isdir(self.path + "/" + self.extracted_file):
            if not os.path.isfile(self.path + "/" + self.gz_file):
                wget.download(URL, out=self.path + "/" + self.gz_file)
            file = tarfile.open(self.path + "/" + self.gz_file)
            file.extractall(path=self.path)
            file.close()
            os.remove(self.path + "/" + self.gz_file)

        self.data = lmdb_to_dataframe(self.path + "/" + self.extracted_file, expand_dicts=True)
        self.data[self.target_col_name] = self.data[self.target_col_name].apply(lambda x: x[0])

    def save_to_csv(self, dir="stability.csv"):
        self.data.to_csv(dir)
