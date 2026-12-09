
import torch
import numpy as np

from common.datasets.utils.era5_dataset_parameters import Era5DatasetParameters

def get_next_idx(idx, dataset_parameters : Era5DatasetParameters):
    return idx + dataset_parameters.patches_in_image * dataset_parameters.lead_time

def unpack_indices(idx, dataset_parameters : Era5DatasetParameters): 
    patch_start_x = idx % dataset_parameters.patches_on_x
    idx = idx // dataset_parameters.patches_on_x
    patch_start_y = idx % dataset_parameters.patches_on_y
    idx = idx // dataset_parameters.patches_on_y
    time_index = idx % dataset_parameters.time_in_file
    idx = idx // dataset_parameters.time_in_file
    file_index = idx

    return file_index, time_index, patch_start_x, patch_start_y

def get_variable_level(dataset, level):
    try: # The full resolution era 5 has the level dimension named "plev"
        return dataset.isel(plev=level)
    except ValueError: # The half resolution era 5 has the level dimension named "level"
        return dataset.isel(level=level)    

def get_lat_information(ds, lat_index, patch_size):
    patch_start_lat, _, patch_end_lat, _ = get_lat_lon_range_from_patch_index(ds, lat_index, 0, patch_size)
    # return a 32x32 patch with the latitude of each pixel
    step = (patch_end_lat - patch_start_lat) / patch_size
    lat = torch.arange(patch_start_lat, patch_end_lat, step)
    # convert to radians
    lat = np.deg2rad(lat)
    # normalize lat globally
    lat = np.cos(lat) / np.cos(lat).sum()
    return lat

def get_lat_lon_range_from_patch_index(ds, lat_index, lon_index, patch_size):
    ds = next(iter(ds.values()))

    lat_start = ds.coords["lat"].values[lat_index]
    lon_start = ds.coords["lon"].values[lon_index]

    lat_end = ds.coords["lat"].values[lat_index + patch_size]
    lon_end = ds.coords["lon"].values[lon_index + patch_size]

    return lat_start, lon_start, lat_end, lon_end

def sample_2d_patch(temp_var, patch_start_lat, patch_start_lon, patch_size, v, create_range=True):     
    
    if create_range: 
        start_lat = patch_start_lat * patch_size
        start_lon = patch_start_lon * patch_size
        
        patch = temp_var.isel(
            lon=range(start_lon,start_lon+patch_size),
            lat=range(start_lat,start_lat+patch_size)
        )
    else: 
        patch  = temp_var.isel(
            lon=patch_start_lon,
            lat=patch_start_lat
        )

    patch = patch.to_dataframe().reset_index()
    patch = patch.pivot(index='lat', columns='lon', values=v)
    patch = patch.reindex(index=patch.index[::-1])

    patch = torch.Tensor(patch.values).float()
    return patch

def patch_contains_cyclone(ibtracs_record, ds, start_lat, start_lon, patch_size): 
    patch_start_lat, patch_start_lon, patch_end_lat, patch_end_lon = get_lat_lon_range_from_patch_index(ds, start_lat, start_lon, patch_size)

    for lat, lon in zip(ibtracs_record["LAT"], ibtracs_record["LON"]):
        if patch_start_lat <= lat <= patch_end_lat and patch_start_lon <= lon <= patch_end_lon: 
            return True
    return False

def get_patch_ranges_for_lat_lon(lat, lon, patch_size):
    lat_patch_index = int(lat // patch_size)
    lon_patch_index = int(lon // patch_size)
    
    lat_patch_start = lat_patch_index * patch_size 
    lon_patch_start = lon_patch_index * patch_size
    lat_patch_end = lat_patch_start + patch_size
    lon_patch_end = lon_patch_start + patch_size

    return slice(lat_patch_start, lat_patch_end), slice(lon_patch_start, lon_patch_end)

def get_dataset_split(dataset, configs, split="train"):
    if split == "train":
        return dataset[:configs.train_size].reset_index()
    elif split == "val":
        return dataset[configs.train_size:configs.train_size + configs.val_size].reset_index()
    elif split == "test":
        return dataset[-configs.test_size:].reset_index()
    else: 
        raise ValueError("Split must be 'train', 'val' or 'test'")

def create_ground_truth_patch(lat_index, lon_index, patch_size, max_distance=16):
    ground_truth = np.zeros((patch_size, patch_size))
    cyclone_center_x, cyclone_center_y = lat_index % patch_size, lon_index % patch_size
    # fill ground truth array with distance from cyclone center
    for x in range(patch_size):
        for y in range(patch_size):
            ground_truth[x, y] = np.sqrt((x - cyclone_center_x)**2 + (y - cyclone_center_y)**2)
            if ground_truth[x, y] > max_distance:
                ground_truth[x, y] = max_distance
    # invert values
    ground_truth = max_distance - ground_truth
    # normalize
    return torch.Tensor(ground_truth / max_distance)#.float()