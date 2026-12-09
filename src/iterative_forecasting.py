
from argparse import ArgumentParser
import torch
from torch.utils.data import DataLoader, RandomSampler
from time import sleep
import os

from common.transformers.era5_vit import Era5ViT
from common.datasets.era5_sequence_dataset import Era5Sequence_Dataset
from common.utils.data_manipulation import dict_to_tensor
from common.configs.training_configs import TrainingConfigs
from common.configs.run_configs import RunConfigs
from common.utils.visualization import save_image, save_gif
from common.losses.loss_handler import LossHandler

def main(hparams): 
    configs = TrainingConfigs.iterative_forecast()
    run_configs = RunConfigs(configs)

    model = Era5ViT(configs)
    state_dict = torch.load(run_configs.OUT_MODEL_NAME, "cpu")["state_dict"]
    nsd = {}
    for key in state_dict.keys():
        if key.startswith("model."):
            nsd[key[6:]] = state_dict[key]
    model.load_state_dict(nsd)

    test_dataset = Era5Sequence_Dataset(configs, split="test", sequence_length=configs.sequence_length)
    test_sampler = RandomSampler(test_dataset, replacement=True, num_samples=configs.sequences_to_save)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=1)

    loss_handler = LossHandler(configs.INPUT_VARIABLES, configs.sequence_length)

    for gif_index, batch in enumerate(test_dataloader):
        sample, target = batch
        sample = dict_to_tensor(sample) 

        for i, target_x in enumerate(target):
            out = model(sample)

            target_x = dict_to_tensor(target_x)
            loss_handler.update_loss(i, out, target_x, [])

            save_image(target_x[0][0][0], "iterative", str(gif_index) + "_target_" + str(i))
            save_image(out[0][0][0], "iterative", str(gif_index) + "_predicted_" + str(i))

            # use the output of the previous timestep as input for the next timestep
            sample = out 
    
    sleep(5)
    for gif_index in range(1, configs.sequences_to_save-1):
        save_gif("imgs/iterative/", str(gif_index) + "_target", "gt_" + str(gif_index), configs.sequence_length)
        save_gif("imgs/iterative/", str(gif_index) + "_predicted", "gp_" + str(gif_index), configs.sequence_length)

    sleep(5)
    os.system("rm imgs/iterative/*")


    loss_handler.plot_losses("temperature")
    loss_handler.plot_losses("specific_humidity")
    loss_handler.plot_losses("u_component_of_wind")   
    loss_handler.plot_losses("v_component_of_wind")

    loss_handler.plot_avg_losses()

    


if __name__ ==  '__main__':
    parser = ArgumentParser()
    parser.add_argument("--accelerator", default="gpu" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--devices", default=torch.cuda.device_count() if torch.cuda.is_available() else 1)
    parser.add_argument("--strategy", default="ddp_find_unused_parameters_false")
    parser.add_argument("--num_nodes", default=1)
    args = parser.parse_args()

    print("Training with", args.accelerator, "on", args.devices, "devices and", args.num_nodes, "nodes" , "with", args.strategy, "strategy")

    main(args)
