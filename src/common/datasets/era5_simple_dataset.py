
import torch
from torch.utils.data import Dataset
import pandas as pd

from common.utils.normalize import get_normalized_variable
from common.datasets.utils.era5_utils import *
from common.datasets.utils.funcs import *
from common.configs.training_configs import TrainingConfigs
from common.datasets.utils.era5_dataset_parameters import Era5DatasetParameters
from common.datasets.utils.era5_file_handler import Era5FileHandler

class Era5Dataset(Dataset): 
    def __init__(self, configs : TrainingConfigs, split="train", remove_cyclone_patches=False):

        self.dataset_parameters = Era5DatasetParameters(configs.dataset_type, configs.lead_time_in_hours)
        self.file_handler = Era5FileHandler(configs.dataset_type, configs.INPUT_VARIABLES)
        self.ibtracs = pd.read_csv(configs.FILE_SYSTEM + "ibtracs.since1980.simpl.v04r00.csv")

        self.return_latitude = configs.use_lat_weighted_loss 
        self.remove_cyclone_patches = remove_cyclone_patches 

        self.years = self.dataset_parameters.get_years_for_split(split)

    def __len__(self):
        return (len(self.years)-1) * self.dataset_parameters.time_in_file * self.dataset_parameters.patches_in_image

    def __getitem__(self, idx):

        next_idx = get_next_idx(idx, self.dataset_parameters)
        file_index, time_index, patch_start_x, patch_start_y = unpack_indices(idx, self.dataset_parameters)
        next_file_index, next_time_index, _, _ = unpack_indices(next_idx, self.dataset_parameters)

        self.file_handler.update_open_files(file_index, next_file_index, self.years)

        if self.remove_cyclone_patches and patch_contains_cyclone(self.ibtracs, self.file_handler.opened_dataset, patch_start_y, patch_start_x, self.dataset_parameters.pixels_per_patch): 
            return self.__getitem__(idx + 1)

        sample, target = {}, {}
        for variable in self.file_handler.variables:
            sample[variable] = self.get_patch_from_dataset(self.file_handler.opened_dataset, variable, time_index, patch_start_x, patch_start_y)        
            target[variable] = self.get_patch_from_dataset(self.file_handler.next_opened_dataset, variable, next_time_index, patch_start_x, patch_start_y)

        lat = get_lat_information(self.file_handler.opened_dataset, patch_start_y, self.dataset_parameters.pixels_per_patch) if self.return_latitude else []
        return sample, target, lat

    def get_patch_from_dataset(self, ds, variable, time_index, patch_start_lon, patch_start_lat):
        current_timestep_var = ds[variable].isel(time=time_index)
        
        patches = []
        for level_index in self.dataset_parameters.get_height_range():
            patch = get_variable_level(current_timestep_var, level_index)
            patch = sample_2d_patch(patch, patch_start_lat, patch_start_lon, self.dataset_parameters.pixels_per_patch, self.file_handler.variables[variable])
            patch = get_normalized_variable(patch, variable)
            patches.append(patch.unsqueeze(0))

        return torch.cat(patches, dim=0)