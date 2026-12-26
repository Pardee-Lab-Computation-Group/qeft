"""
Protein solubility dataset (DeepSol, as redistributed by PEER / TorchDrug).

Summary
-------
Loads the three DeepSol LMDB splits and concatenates them into a single frame,
which the training pipeline then re-partitions 80/10/10 with a fixed seed (see
`_finetune/processing.prepare_dataset_for_training`). The published DeepSol
train/valid/test boundaries are therefore not preserved -- absolute numbers are
not comparable to DeepSol or PEER leaderboards. This is documented in
`docs/datasets.md`.

Shape of the data
-----------------
Input column  : `primary`    -- amino-acid sequence (19-1,200 aa; 5,740 of 71,419
                                exceed the 512-token cap and are truncated).
Target column : `solubility` -- binary 0/1, cast to float. Note the training
                                pipeline treats this as a regression task scored
                                with Spearman's rho; see `docs/datasets.md`.
Total records : 71,419.

Implementation details
----------------------
* The LMDB "files" are directories (`data.mdb` + `lock.mdb` inside), so the local
  copy is probed with `os.path.isdir`; `os.path.isfile` is always False for a
  directory and would force a re-download on every instantiation.
* The upstream S3 archive (`miladeepgraphlearningproteindata...`) now returns 404.
  A local copy under `resources/datasets/Solubility/` is the only remaining source,
  so it has to travel with the data record for the task to be reproducible; see
  `docs/datasets.md` for its licence and provenance.
"""

from typing import Any
import os
import tarfile

import wget
import pandas as pd
from torch.utils.data import Dataset

from _constants.paths import DATASETS_PATH
from _protein_datasets.convert_to_pd_df import lmdb_to_dataframe


class SolubilityDataset(Dataset):
    def __init__(self):
        self.input_col_name = "primary"
        self.target_col_name = "solubility"
        self.target_column = self.target_col_name

        url = "https://miladeepgraphlearningproteindata.s3.us-east-2.amazonaws.com/peerdata/solubility.tar.gz"
        self.gz_file = "solubility.tar.gz"
        self.path = DATASETS_PATH + "/Solubility"

        self.extracted_file_train = f"solubility/solubility_train.lmdb"
        self.extracted_file_valid = f"solubility/solubility_valid.lmdb"
        self.extracted_file_test = f"solubility/solubility_test.lmdb"

        if not os.path.exists(self.path):
            os.makedirs(self.path)
        # NOTE: LMDB "files" are directories, so the presence check must use
        # `isdir`; `isfile` is always False here and would re-download on every
        # instantiation, against an S3 archive that no longer exists.
        if not os.path.isdir(self.path + "/" + self.extracted_file_train):
            if not os.path.isfile(self.path + "/" + self.gz_file):
                wget.download(url, self.path)
            file = tarfile.open(self.path + "/" + self.gz_file)
            file.extractall(path=self.path)
            file.close()
            os.remove(self.path + "/" + self.gz_file)

        data1 = lmdb_to_dataframe(self.path + "/" + self.extracted_file_train, expand_dicts=True)
        data2 = lmdb_to_dataframe(self.path + "/" + self.extracted_file_valid, expand_dicts=True)
        data3 = lmdb_to_dataframe(self.path + "/" + self.extracted_file_test, expand_dicts=True)
        self.data = pd.concat([data1, data2, data3], ignore_index=True)
        self.data["solubility"] = self.data["solubility"].apply(lambda x: float(x))
        self.length = len(self.data)

    def __len__(self):
        return self.length

    def __getitem__(self, index) -> Any:
        row = self.data.iloc[index]
        sequence = row[self.input_col_name]
        score = row[self.target_col_name]
        return sequence, score
