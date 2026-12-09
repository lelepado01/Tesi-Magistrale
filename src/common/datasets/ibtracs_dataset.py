
import torch
import pandas as pd
from torch.utils.data import Dataset

from common.utils.normalize import get_normalized_variable
from common.configs.training_configs import TrainingConfigs
from common.utils.time import timestep_to_era5, to_datetime
from common.utils.data_manipulation import closest_value_index
from common.datasets.utils.era5_dataset_parameters import Era5DatasetParameters
from common.datasets.utils.era5_file_handler import Era5FileHandler
from common.datasets.utils.funcs import * 

class IbtracsDataset(Dataset): 
    def __init__(self, configs : TrainingConfigs, split="train"):
        
        self.dataset_parameters = Era5DatasetParameters(configs.dataset_type, configs.lead_time_in_hours)
        self.file_handler = Era5FileHandler(configs.dataset_type, configs.INPUT_VARIABLES)

        self.ibtracs_dataset = pd.read_csv(configs.FILE_SYSTEM + "ibtracs.since1980.simpl.v04r00.csv")
        self.ibtracs_dataset["YEAR"] = self.ibtracs_dataset["ISO_TIME"].map(lambda x: int(x.split("-")[0]))
        self.ibtracs_dataset = self.ibtracs_dataset[self.ibtracs_dataset['YEAR']<2019]

        self.ibtracs_dataset = get_dataset_split(self.ibtracs_dataset, configs, split)

    def __len__(self):
        return len(self.ibtracs_dataset)-1

    def __getitem__(self, idx):
        # TODO; understand why this is needed
        # idx += 1 

        storm_time = self.ibtracs_dataset['ISO_TIME'][idx]
        storm_lat = self.ibtracs_dataset['LAT'][idx]
        storm_lon = self.ibtracs_dataset['LON'][idx]

        year, month, day, hour = timestep_to_era5(storm_time, self.dataset_parameters.lead_time)
        time = to_datetime(year, month, day, hour)

        self.file_handler.open_file_by_year(year)
        # get index of lat and lon
        lat_index = closest_value_index(self.file_handler.opened_dataset["temperature"].lat.values.tolist(), storm_lat)
        lon_index = closest_value_index(self.file_handler.opened_dataset["temperature"].lon.values.tolist(), storm_lon)

        data_dict = {}
        for variable in self.file_handler.variables:
            patch = self.get_patch_from_dataset(self.file_handler.opened_dataset, variable, time, lat_index, lon_index)
            data_dict[variable] = patch 
        
        ground_truth = create_ground_truth_patch(lat_index, lon_index, self.dataset_parameters.pixels_per_patch)
        return data_dict, ground_truth

    def get_patch_from_dataset(self, ds, variable, time, lat_index, lon_index):
        current_timestep_var =  ds[variable].sel(time=time, method='nearest')

        lat_slice, lon_slice = get_patch_ranges_for_lat_lon(lat_index, lon_index, self.dataset_parameters.pixels_per_patch)
        patches = []
        for level_index in self.dataset_parameters.get_height_range():

            patch = get_variable_level(current_timestep_var, level_index)
            patch = sample_2d_patch(patch, lat_slice, lon_slice, self.dataset_parameters.pixels_per_patch, self.file_handler.variables[variable], create_range=False)
            patch = get_normalized_variable(patch, variable)
            patches.append(patch.unsqueeze(0))

        return torch.cat(patches, dim=0)

