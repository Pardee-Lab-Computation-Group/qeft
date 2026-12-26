"""
Resolve a (model, dataset, task) triple into constructed objects.

`prep_model_and_dataset` is the single dispatch point between the CLI names
(`esm2_t6_8m`, `gfp`, ...) and the classes that implement them, so an entry
point never imports a model or a dataset module directly.

Implementation details
----------------------
- Every model and dataset module is imported at module scope, so importing
  this module pulls in the whole model layer and, through it, torch.
"""


from pathlib import Path

from _models.ankh import AnkhModelVersion
from _models.prot_model import Task
from _models.esm2 import ESM2ModelVersion
from _models.esmc import ESMCModelVersion
from _models.prott5 import ProtT5ModelVersion

from _protein_datasets.gfp_dataset import GFPDataset
from _protein_datasets.secondary_structure_dataset import SecondaryStructureDataset
from _protein_datasets.stability_dataset import StabilityDataset
from _protein_datasets.gb1_four_mutations import Gb1
from _protein_datasets.solubility_dataset import SolubilityDataset
from _protein_datasets.polya_dataset import PolyADataset




def build_dataset(dataset_name: str):
    """Construct one dataset and return it with its task type. No model.

    Split export and any dataset-only inspection need the data without paying
    for a model, so the dataset half of `prep_model_and_dataset` lives here and
    both callers come through it. A dataset name is resolved here only, so the
    two paths cannot disagree about which class or task a name maps to.
    """
    if dataset_name == "gfp":
        dataset = GFPDataset()
        dataset_task = Task.REGRESSION
    elif dataset_name == "stability":
        dataset = StabilityDataset("train")
        dataset_task = Task.REGRESSION
    elif dataset_name == "secondary_structure":
        dataset = SecondaryStructureDataset("train")
        dataset_task = Task.TOKEN
    elif dataset_name == "gb1":
        dataset = Gb1()
        dataset_task = Task.REGRESSION
    elif dataset_name == "solubility":
        dataset = SolubilityDataset()
        dataset_task = Task.REGRESSION
    elif dataset_name == "polya":
        dataset = PolyADataset()
        dataset_task = Task.REGRESSION
    else:
        print("error dataset not set up")
        exit(1)

    return dataset, dataset_task


def prep_model_and_dataset(
    model_name, 
    method, 
    dataset_name, 
    model_dir: Path | str | None = None,
    modules_to_save: list[str] | None = None,
):
    """`modules_to_save`: a previously saved adapter's own list, when that
    adapter is about to be reloaded. See `ProtModel.restrict_modules_to_save`;
    without it, reloading an adapter whose saved head list is narrower than the
    current one fails with a `KeyError` on a head that run never saved."""
    dataset, dataset_task = build_dataset(dataset_name)

    if model_name == "protbert":
        from _models.protbert import ProtBERT
        model_class = ProtBERT()
    elif model_name.startswith("esm2"):
        from _models.esm2 import ESM2
        if model_name == "esm2_" + ESM2ModelVersion.T6_8M.value.lower():
            model_class = ESM2(ESM2ModelVersion.T6_8M)
        elif model_name == "esm2_" + ESM2ModelVersion.T12_35M.value.lower():
            model_class = ESM2(ESM2ModelVersion.T12_35M)
        elif model_name == "esm2_" + ESM2ModelVersion.T30_150M.value.lower():
            model_class = ESM2(ESM2ModelVersion.T30_150M)
        elif model_name == "esm2_" + ESM2ModelVersion.T33_650M.value.lower():
            model_class = ESM2(ESM2ModelVersion.T33_650M)
        elif model_name == "esm2_" + ESM2ModelVersion.T36_3B.value.lower():
            model_class = ESM2(ESM2ModelVersion.T36_3B)
        elif model_name == "esm2_" + ESM2ModelVersion.T48_15B.value.lower():
            model_class = ESM2(ESM2ModelVersion.T48_15B)
        else:
            raise ValueError("Incorrect ESM2 version.")
    elif model_name == "protgpt2":
        from _models.protgpt2 import ProtGPT2
        model_class = ProtGPT2()
    elif model_name.startswith("prott5"):
        from _models.prott5 import ProtT5
        if model_name == "prott5_half":
            model_class = ProtT5(ProtT5ModelVersion.HALF)
        elif model_name == "prott5_full":
            model_class = ProtT5(ProtT5ModelVersion.FULL)
        else:
            raise ValueError("Incorrect ProtT5 version.")
    elif model_name == "prollama":
        from _models.prollama import ProLlama
        model_class = ProLlama()
    elif model_name.startswith("esmc"):
        from _models.esmc import ESMC
        if model_name == "esmc_" + ESMCModelVersion.SMALL.value.lower():
            model_class = ESMC(ESMCModelVersion.SMALL)
        elif model_name == "esmc_" + ESMCModelVersion.LARGE.value.lower():
            model_class = ESMC(ESMCModelVersion.LARGE)
        else:
            raise ValueError("Incorrect ESM C version.")
    elif model_name.startswith("ankh"):
        from _models.ankh import Ankh
        from _models.ankh3 import Ankh3
        if model_name == "ankh_" + AnkhModelVersion.BASE.value.lower():
            model_class = Ankh(AnkhModelVersion.BASE)
        elif model_name == "ankh_" + AnkhModelVersion.LARGE.value.lower():
            model_class = Ankh(AnkhModelVersion.LARGE)
        elif model_name == "ankh3_large":
            model_class = Ankh3(AnkhModelVersion.LARGE)
        else:
            raise ValueError("Incorrect Ankh version.")
    elif model_name.startswith("profluent"):
        from _models.profluent import Profluent, ProfluentModelVersion
        if model_name == "profluent_e1_150m":
            model_class = Profluent(ProfluentModelVersion.E1_150M)
        elif model_name == "profluent_e1_300m":
            model_class = Profluent(ProfluentModelVersion.E1_300M)
        elif model_name == "profluent_e1_600m":
            model_class = Profluent(ProfluentModelVersion.E1_600M)
        else:
            raise ValueError("Incorrect Profluent version.")
    else:
        raise ValueError("Incorrect model name.")

    if modules_to_save is not None:
        model_class.restrict_modules_to_save(modules_to_save)

    model_instance = model_class.init_model(dataset_task, method, model_dir)

    return model_class, model_instance, dataset, dataset_task