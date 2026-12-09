
import torch
from torch.utils.data import Dataset, Subset
import numpy as np

from common.datasets.era5_simple_dataset import Era5Dataset
from common.datasets.ibtracs_dataset import IbtracsDataset
from common.configs.training_configs import TrainingConfigs

class MixedDataset(Dataset):

    def __init__(self, configs : TrainingConfigs, split="train"):
        self.patch_size = configs.image_size

        self.ibtracs_dataset = IbtracsDataset(configs, split=split)
        self.ibtracs_len = len(self.ibtracs_dataset)

        self.era5_len = int(self.ibtracs_len * configs.cyclone_patch_ratio)
        self.era5_dataset = Era5Dataset(configs, split=split, remove_cyclone_patches=True)
        self.era5_dataset = Subset(self.era5_dataset, range(0, self.era5_len))

    def __len__(self):
        return self.ibtracs_len + self.era5_len

    def __getitem__(self, idx):
        if idx < self.ibtracs_len:
            return self.ibtracs_dataset[idx]
        else:
            s, _, _ = self.era5_dataset[idx - self.ibtracs_len]
            return s, torch.Tensor(np.zeros((self.patch_size, self.patch_size)))

