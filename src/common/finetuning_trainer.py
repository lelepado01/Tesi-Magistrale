

import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from pytorch_lightning import LightningModule

from common.transformers.finetuning_vit import FinetuningViT
from common.datasets.mixed_dataset import MixedDataset
from common.utils.data_manipulation import dict_to_tensor
from common.configs.training_configs import TrainingConfigs
from common.losses.lat_weighted_mse import LatWeightedMSELoss

class FinetuningTrainer(LightningModule):
    def __init__(self, configs : TrainingConfigs):
        super(FinetuningTrainer, self).__init__()
        self.model = FinetuningViT(configs)

        self.learning_rate = configs.learning_rate 
        self.batch_size = configs.batch_size
        self.image_size = configs.image_size
        self.height = configs.height

        self.configs = configs

        self.mse_loss = LatWeightedMSELoss(configs.INPUT_VARIABLES.keys())

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        sample, target = batch
        sample = dict_to_tensor(sample)

        logits = self(sample)

        loss = self.mse_loss(logits, target, [])
        return loss["lwmse"]

    def validation_step(self, batch, batch_idx):
        sample, target = batch
        sample = dict_to_tensor(sample)

        logits = self(sample)

        loss = self.mse_loss(logits, target, [])
        self.log("val_loss", loss["lwmse"], prog_bar=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        sample, target = batch
        sample = dict_to_tensor(sample)

        logits = self(sample)
        
        loss = self.mse_loss(logits, target, [])
        self.log("test_loss", loss["lwmse"], prog_bar=True, sync_dist=True)

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = MixedDataset(self.configs, split="train")        
            self.val_dataset = MixedDataset(self.configs, split="val")

        if stage == "test" or stage is None:
            self.test_dataset = MixedDataset(self.configs, split="test")

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=4, shuffle=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=4, shuffle=False)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=4, shuffle=False)
 
    def configure_optimizers(self):
        # optimizer = torch.optim.AdamW(self.trainer.model.parameters(), lr=self.learning_rate)
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer
