

from argparse import ArgumentParser
from torch.utils.data import DataLoader#, Subset
import pytorch_lightning as L
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
import torch

from common.foundation_trainer import Era5ViTTrainer
from common.datasets.era5_simple_dataset import Era5Dataset
from common.utils.data_manipulation import dict_to_tensor
from common.utils.visualization import save_image
from common.configs.training_configs import TrainingConfigs
from common.configs.run_configs import RunConfigs

def main(hparams):
    configs = TrainingConfigs.pretrain_test()
    run_configs = RunConfigs(configs)

    if configs.TRAIN: 
        model = Era5ViTTrainer(configs)
        # model = Era5ViTTrainer.load_from_checkpoint(run_configs.PRETRAINED_MODEL_NAME, configs=configs)

        callbacks = []
        if configs.enable_early_stopping:
            callbacks = [EarlyStopping(monitor="val_loss", min_delta=0.00, patience=5, verbose=False, mode="min")]

        trainer = L.Trainer(
            enable_checkpointing=False,
            accelerator=hparams.accelerator,
            strategy=hparams.strategy,
            devices=hparams.devices,
            auto_select_gpus=True,
            max_epochs=configs.epochs,
            num_nodes=int(hparams.num_nodes),
            logger=CSVLogger(save_dir="logs/"),
            callbacks=callbacks,
        )
        trainer.fit(model)
        trainer.save_checkpoint(run_configs.OUT_MODEL_NAME)
        trainer.test(ckpt_path=run_configs.OUT_MODEL_NAME)

        print("Model saved!")

    if not configs.TRAIN: 
        model = Era5ViTTrainer.load_from_checkpoint(run_configs.OUT_MODEL_NAME, configs=configs)
        test_dataset = Era5Dataset(configs, split="test")
        # test_dataset = Subset(test_dataset, range(configs.test_size))
        test_dataloader = DataLoader(test_dataset, batch_size=1, num_workers=0, shuffle=True)
        for i, batch in enumerate(test_dataloader):
            sample, target, _ = batch
            sample = dict_to_tensor(sample)
            target = dict_to_tensor(target)

            out = model(sample)

            save_image(sample[0][0][0], "pretrain",  str(i) + "_sample")
            save_image(target[0][0][0], "pretrain", str(i) + "_target")
            save_image(out[0][0][0] , "pretrain", str(i) + "_out")
            print("Image saved!")

            if i >= 20:
                break

if __name__ ==  '__main__':
    parser = ArgumentParser()
    parser.add_argument("--accelerator", default="gpu" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--devices", default=torch.cuda.device_count() if torch.cuda.is_available() else 1)
    parser.add_argument("--strategy", default="ddp_find_unused_parameters_false")
    # parser.add_argument("--strategy", default="deepspeed")
    parser.add_argument("--num_nodes", default=1)
    args = parser.parse_args()

    print("Training with", args.accelerator, "on", args.devices, "devices and", args.num_nodes, "nodes" , "with", args.strategy, "strategy")

    main(args)
