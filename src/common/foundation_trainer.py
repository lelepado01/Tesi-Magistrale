
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import LightningModule

from common.transformers.era5_vit import Era5ViT
from common.datasets.era5_simple_dataset import Era5Dataset
from common.datasets.utils.era5_utils import get_climatology
from common.utils.data_manipulation import dict_to_tensor
from common.configs.training_configs import TrainingConfigs
from common.losses.lat_weighted_mse import LatWeightedMSELoss
from common.losses.anomaly_correlation_coefficient import AnomalyCorrelationCoefficient

class Era5ViTTrainer(LightningModule):
    def __init__(self, configs : TrainingConfigs):
        super(Era5ViTTrainer, self).__init__()
        self.model = Era5ViT(configs)

        self.learning_rate = configs.learning_rate
        self.batch_size = configs.batch_size
        self.image_size = configs.image_size
        self.height = configs.height
        self.dataset_type = configs.dataset_type
        self.configs = configs

        self.mse_loss = LatWeightedMSELoss(configs.INPUT_VARIABLES.keys())
        self.acc_loss = AnomalyCorrelationCoefficient(configs.INPUT_VARIABLES.keys())

        self.clim_val = get_climatology(split="val")
        self.clim_test = get_climatology(split="test")
    
    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        sample, target, lat = batch
        sample = dict_to_tensor(sample)
        target = dict_to_tensor(target)

        logits = self(sample)

        loss = self.mse_loss(logits, target, lat)
        return loss["lwmse"]

    def validation_step(self, batch, batch_idx):
        sample, target, lat = batch
        sample = dict_to_tensor(sample)
        target = dict_to_tensor(target)

        logits = self(sample)

        loss = self.mse_loss(logits, target, lat)
        self.log("val_loss", loss["lwmse"], prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)

        acc = self.acc_loss(logits, target, lat, self.clim_val)
        self.log("val_lwacc", acc["lwacc"], prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)

    def test_step(self, batch, batch_idx):
        sample, target, lat = batch
        sample = dict_to_tensor(sample)
        target = dict_to_tensor(target)

        logits = self(sample)

        loss = self.mse_loss(logits, target, lat)
        self.log("test_loss", loss["lwmse"], prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)

        acc = self.acc_loss(logits, target, lat, self.clim_test)
        self.log("test_lwacc", acc["lwacc"], prog_bar=True, sync_dist=True, on_step=True, on_epoch=True)

    def setup(self, stage=None):
        if stage == "fit" or stage is None:
            self.train_dataset = Era5Dataset(self.configs, split="train")
            self.train_dataset = torch.utils.data.Subset(self.train_dataset, range(0, self.configs.train_size))
        
            self.val_dataset = Era5Dataset(self.configs, split="val")
            self.val_dataset = torch.utils.data.Subset(self.val_dataset, range(0, self.configs.val_size))

        if stage == "test" or stage is None:
            self.test_dataset = Era5Dataset(self.configs, split="test")
            self.test_dataset = torch.utils.data.Subset(self.test_dataset, range(0, self.configs.test_size))

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=4)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=4)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, num_workers=4)
 
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.trainer.model.parameters(), lr=self.learning_rate)
        return optimizer

