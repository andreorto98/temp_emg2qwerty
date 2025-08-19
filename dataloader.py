
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, InitVar
from pathlib import Path
from typing import Any, ClassVar
import platform

import h5py
import numpy as np
import torch
from torch import nn

from emg2qwerty.charset import CharacterSet, charset
from emg2qwerty.transforms import ToTensor, Transform

import hydra
from hydra import compose, initialize
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch.utils.data import ConcatDataset, DataLoader
from  emg2qwerty import transforms
from emg2qwerty.data import WindowedEMGDataset


user = 'user0'  
loss = 'ctc_loss'
dataset_root = '   .....     '  # to be updated with path to dataset

def _full_session_paths(dataset: ListConfig) -> list[Path]:
    sessions = [session["session"] for session in dataset]
    return [
        Path(dataset_root).joinpath(f"{session}.hdf5")
        for session in sessions
    ]

def _build_transform(configs: Sequence[DictConfig]) -> transforms.Transform[Any, Any]:
    return transforms.Compose([instantiate(cfg) for cfg in configs])    


with initialize(version_base=None, config_path="config/user", job_name="get_stats"):
    dataset_config = compose(config_name=user)
with initialize(version_base=None, config_path="config/transforms", job_name="get_stats"):
    transforms_config = compose(config_name="raw_input")
    OmegaConf.resolve(transforms_config)

test_transform = _build_transform(transforms_config.transforms.test)
test_sessions = _full_session_paths(dataset_config.dataset.test)


test_dataset = ConcatDataset(
    [
        WindowedEMGDataset(
            hdf5_path,
            loss = loss,
            transform=test_transform,
            window_length=None,
            padding=(0, 0),
            jitter=False,
            output_metadata=False,
        )
        for hdf5_path in test_sessions
    ]
)

test_dataloader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,   # self.num_workers,
            collate_fn = WindowedEMGDataset.collateFalse,
            pin_memory=False,
            persistent_workers=False,
        )

