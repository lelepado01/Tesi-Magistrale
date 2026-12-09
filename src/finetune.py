from argparse import ArgumentParser
import torch
import pytorch_lightning as L
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader, Subset

from common.finetuning_trainer import FinetuningTrainer
from common.transformers.finetuning_vit import FinetuningViT
from common.datasets.mixed_dataset import MixedDataset
from common.utils.data_manipulation import dict_to_tensor
from common.utils.visualization import save_image, save_cm
from common.utils.metrics import CycloneAccuracyMetric
from common.configs.training_configs import TrainingConfigs
from common.configs.run_configs import RunConfigs


def main(hparams): 

    configs = TrainingConfigs.finetune_full()
    run_configs = RunConfigs(configs)

    if configs.TRAIN:
        model = FinetuningTrainer.load_from_checkpoint(run_configs.PRETRAINED_MODEL_NAME, configs=configs)
        model.model.prepare_for_finetuning(freeze_embeddings=False, freeze_backbone=True)

        callbacks = []
        if configs.enable_early_stopping:
            callbacks = [EarlyStopping(monitor="val_loss", min_delta=0.00, patience=3, verbose=False, mode="min")]

        # train the new head
        trainer = L.Trainer(
            enable_checkpointing=False,
            accelerator=hparams.accelerator,
            strategy=hparams.strategy,
            gpus=hparams.devices,
            max_epochs=configs.epochs,
            num_nodes=int(hparams.num_nodes),
            logger=CSVLogger(save_dir="logs/"),
            callbacks=callbacks,
        )
        trainer.fit(model)
        trainer.save_checkpoint(run_configs.OUT_MODEL_NAME)
        trainer.test(ckpt_path=run_configs.OUT_MODEL_NAME)

    if not configs.TRAIN: 
        model = FinetuningViT(configs)
        model.prepare_for_finetuning(freeze_embeddings=True, freeze_backbone=True)
        state_dict = torch.load(run_configs.OUT_MODEL_NAME)["state_dict"]
        nsd = {}
        for key in state_dict.keys():
            if key.startswith("model."):
                nsd[key[6:]] = state_dict[key]
        model.load_state_dict(nsd)

        test_dataset = MixedDataset(configs, split="test")
        test_dataset = Subset(test_dataset, range(configs.test_size))
        test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True)
        
        accuracy_metric = CycloneAccuracyMetric()

        for i, batch in enumerate(test_dataloader):
            if i > 10:
                break
            sample, target = batch
            sample = dict_to_tensor(sample)

            out = model(sample)
            out = out[0]

            if i < 10:
                save_image(sample[0][0][0].squeeze(), "finetune", f"sample_{i}")
                save_image(target.squeeze(), "finetune", f"target_{i}")
                save_image(out, "finetune", f"out{i}")
                print("Image saved!")

            accuracy_metric.update(out, target)

        print("Avg Distance:", accuracy_metric.get_distance())
        print("Accuracy:", accuracy_metric.get_accuracy())

        # save confusion matrix
        cm = accuracy_metric.get_confusion_matrix()
        print("Matrix:", cm)
        save_cm(cm, "finetune", "cm")

if __name__ ==  '__main__':
    parser = ArgumentParser()
    parser.add_argument("--accelerator", default="gpu" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--devices", default=torch.cuda.device_count() if torch.cuda.is_available() else 1)
    # parser.add_argument("--strategy", default="deepspeed")
    parser.add_argument("--strategy", default="ddp_find_unused_parameters_false")
    parser.add_argument("--num_nodes", default=1)
    args = parser.parse_args()

    print("Training with", args.accelerator, "on", args.devices, "devices and", args.num_nodes, "nodes" , "with", args.strategy, "strategy")

    main(args)

