
import sys
import torch
sys.path.append("src")
from common.datasets.ibtracs_dataset import IbtracsDataset
from common.utils.visualization import save_image   
from common.utils.data_manipulation import dict_to_tensor
from common.configs.training_configs import TrainingConfigs
from common.datasets.utils.era5_utils import Era5DatasetType
from common.transformers.era5_vit import Era5ViT

def main():
    configs = TrainingConfigs.test()
    configs.dataset_type = Era5DatasetType.FULL_RESOLUTION
    dataset = IbtracsDataset(configs, split="test")

    MODEL_NAME = "pretrained_model_lt1_v4.ckpt"
    model = Era5ViT(configs)
    state_dict = torch.load(configs.FILE_SYSTEM + MODEL_NAME)["state_dict"]
    nsd = {}
    for key in state_dict.keys():
        if key.startswith("model."):
            nsd[key[6:]] = state_dict[key]
    model.load_state_dict(nsd)

    for i in range(10):
        sample, target = dataset[i]
        sample_t = dict_to_tensor(sample)

        out = model(sample_t.unsqueeze(0))
    
        for var in sample:
            save_image(sample[var][0], "ibtracs", var + "_" + str(i))
        for j in range(4):
            save_image(out[0][j][0], "ibtracs", "t_" + var + "_" + str(i))



if __name__ == "__main__":
    main()