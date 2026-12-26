"""
Three-state secondary-structure dataset (TAPE), as a torch `Dataset`.

One of the six tasks reported in the paper, and the only per-residue one: the target
`ss3` is a label per amino acid, so it is scored by accuracy rather than by Spearman
correlation. The three classes are not balanced -- the proportions are 0.360 / 0.214 /
0.426, so the majority-class floor is 42.6%, and the reported accuracy should be read
against that floor rather than against zero.

The metric is plain per-residue accuracy, not balanced accuracy.

Splits: `train`, `valid`, `casp12`, `ts115`, `cb513`. Downloads and extracts the LMDB
archive into `DATASETS_PATH` on first construction and reads it through
`convert_to_pd_df.lmdb_to_dataframe`.
"""
import os
import tarfile

import torch
import wget

from _constants.paths import DATASETS_PATH
from _protein_datasets.convert_to_pd_df import lmdb_to_dataframe


class SecondaryStructureDataset(torch.utils.data.Dataset):
    def __init__(self, split):
        self._id = "secondary-structure"
        URL = "http://s3.amazonaws.com/songlabdata/proteindata/data_pytorch/secondary_structure.tar.gz"
        self.gz_file = "secondary_structure.tar.gz"
        self.file_name = f"secondary_structure_{split}.lmdb"
        self.path = DATASETS_PATH + "/secondary_structure_dataset"
        self.extracted_file = f"secondary_structure/secondary_structure_{split}.lmdb"

        self.input_col_name = "primary"
        self.target_col_name = "ss3"

        if split not in ("train", "valid", "casp12", "ts115", "cb513"):
            raise ValueError(
                f"Unrecognized split: {split}. Must be one of "
                f"['train', 'valid', 'casp12', "
                f"'ts115', 'cb513']"
            )

        if not os.path.exists(self.path):
            os.makedirs(self.path)
        if not os.path.isdir(self.path + "/" + self.extracted_file):
            if not os.path.isfile(self.path + "/" + self.gz_file):
                wget.download(URL, self.path)
            file = tarfile.open(self.path + "/" + self.gz_file)
            file.extractall(path=self.path)
            file.close()
            os.remove(self.path + "/" + self.gz_file)

        self.data = lmdb_to_dataframe(self.path + "/" + self.extracted_file, expand_dicts=True)

    def save_to_csv(self, dir="secondary_structure.csv"):
        self.data.to_csv(dir)
