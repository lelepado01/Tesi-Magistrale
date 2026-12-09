
import os
import xarray as xr

from common.datasets.utils.era5_utils import get_dataset_path, get_file_degs

class Era5FileHandler: 

    def __init__(self, dataset_type, variable_names):
        self.opened_dataset = None
        self.next_opened_dataset = None
        self.current_dataset_index = -1
        self.next_dataset_index = -1
        self.variables = variable_names

        self.current_year = None

        self.degrees = get_file_degs(dataset_type)
        self.root_dir = get_dataset_path(dataset_type) + self.degrees

    def update_open_files(self, file_index, next_file_index, years): 
        if file_index != self.current_dataset_index:
            self.current_dataset_index = file_index
            self.current_year = years[file_index]
            self.opened_dataset = self.open_variable_files(years[file_index])
        if next_file_index != self.next_dataset_index:
            self.next_dataset_index = next_file_index
            self.next_opened_dataset = self.open_variable_files(years[next_file_index])

    def open_file_by_year(self, year): 
        if self.current_year != year: 
            self.current_year = year
            self.opened_dataset = self.open_variable_files(year)

    def get_file_name(self, variable, year):
        return os.path.join(self.root_dir, variable, f"{variable}_{year}_{self.degrees}.nc")

    def open_variable_files(self, year):
        variable_dict = {}
        for variable in self.variables:
            file_name = self.get_file_name(variable, year)
            variable_dict[variable] = xr.open_dataset(file_name)
        
        return variable_dict