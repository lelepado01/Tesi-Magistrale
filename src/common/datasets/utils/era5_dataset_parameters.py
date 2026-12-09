
from common.datasets.utils.constants import ERA5_MAX_HEIGHT
from common.datasets.utils.era5_utils import get_dataset_configs, get_image_size

class Era5DatasetParameters:
    def __init__(self, dataset_type, lead_time, patch_size=32, height=4):
        self.dataset_type = dataset_type
        self.pixels_per_patch = patch_size
        self.height = height
        self.lead_time = lead_time
        self.time_in_file = 365*24
        self.patch_border = 0 

        self.train_size_in_files, self.val_size_in_files, self.test_size_in_files, self.all_years = get_dataset_configs(dataset_type)
        
        pixels_x, pixels_y = get_image_size(dataset_type)
        self.patches_on_x = int(pixels_x // self.pixels_per_patch)
        self.patches_on_y = int(pixels_y // self.pixels_per_patch)
        self.patches_in_image = self.patches_on_x * self.patches_on_y

    def get_files_range(self, split="train"):
        if split == "train":
            return slice(self.train_size_in_files)
        elif split == "val":
            return slice(self.train_size_in_files, self.train_size_in_files+self.val_size_in_files)
        elif split == "test":
            return slice(self.train_size_in_files+self.val_size_in_files, 
                         self.train_size_in_files+self.val_size_in_files+self.test_size_in_files)
        else: 
            raise ValueError("Split must be 'train', 'val' or 'test'")

    def get_height_range(self):
        return range(ERA5_MAX_HEIGHT-self.height, ERA5_MAX_HEIGHT)

    def get_years_for_split(self, split="train"):
        return self.all_years[self.get_files_range(split)]