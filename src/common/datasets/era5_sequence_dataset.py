
import torch
from torch.utils.data import Dataset

from common.utils.normalize import get_normalized_variable
from common.datasets.utils.era5_utils import *
from common.datasets.utils.funcs import *
from common.configs.training_configs import TrainingConfigs
from common.datasets.utils.era5_dataset_parameters import Era5DatasetParameters
from common.datasets.utils.era5_file_handler import Era5FileHandler


class Era5Sequence_Dataset(Dataset): 
    def __init__(self, configs : TrainingConfigs, split="train", sequence_length=5):
        
        self.dataset_parameters = Era5DatasetParameters(configs.dataset_type, configs.lead_time_in_hours)
        self.file_handler = Era5FileHandler(configs.dataset_type, configs.INPUT_VARIABLES)

        self.sequence_length = sequence_length
        self.years = self.dataset_parameters.get_years_for_split(split)


    def __len__(self):
        return (len(self.years)-1) * self.dataset_parameters.time_in_file * self.dataset_parameters.patches_in_image

    def __getitem__(self, idx, is_trailing=False):

        file_index, time_index, patch_start_x, patch_start_y = unpack_indices(idx, self.dataset_parameters)
        self.file_handler.update_open_files(file_index, 0, self.years)

        sample, target = {}, []
        for variable in self.file_handler.variables:
            sample[variable] = self.get_patch_from_dataset(self.file_handler.opened_dataset, variable, time_index, patch_start_x, patch_start_y)        

        if is_trailing:
            return None, sample
        
        for i in range(self.sequence_length):
            _, t = self.__getitem__(idx + (i + 1) * self.dataset_parameters.patches_in_image, is_trailing=True)
            target.append(t)

        return sample, target
    
    def get_patch_from_dataset(self, ds, variable, time_index, patch_start_lon, patch_start_lat):
        current_var = ds[variable].isel(time=time_index)

        patches = []
        for plev in self.dataset_parameters.get_height_range():
            temp_var = get_variable_level(current_var, plev)
            patch = sample_2d_patch(temp_var, patch_start_lat, patch_start_lon, self.dataset_parameters.pixels_per_patch, self.file_handler.variables[variable])
            patch = get_normalized_variable(patch, variable)
            patches.append(patch.unsqueeze(0))

        return torch.cat(patches, dim=0)
