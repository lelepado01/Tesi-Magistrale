
class Era5DatasetType: 
    FULL_RESOLUTION = 0
    HALF_RESOLUTION = 1

# mean, std
VARIABLE_MEAN_STD = {
    "temperature": (269.9806790747979, 44.04075241088867),
    "specific_humidity": (185.55523989279308, 30.253931474724492),
    "u_component_of_wind": (109.45896028707955, 18.62409607958363),
    "v_component_of_wind": (78.16876933559423, 14.40282758789894),
    "mean_sealevel_pressure": (100960.49079983283, 31888.91015625),
}

# val_mean, test_mean
VARIABLE_CLIMATOLOGY = {
    "temperature": (269.9806790747979, 270.32209751492456),
    "specific_humidity": (157.53965221847767, 179.2315066853972),
    "u_component_of_wind": (99.68191534993893, 107.38633882783732),
    "v_component_of_wind": (73.01406824355081, 77.12506888799699),
    # "mean_sealevel_pressure": (0, 0),
}

def get_dataset_configs(dataset_type : Era5DatasetType):
    if dataset_type == Era5DatasetType.FULL_RESOLUTION: 
        return 29, 1, 9, range(1979, 2018)
    elif dataset_type == Era5DatasetType.HALF_RESOLUTION:
        return 29, 1, 9, range(1979, 2018)
    else: 
        raise ValueError("Era5DatasetType not recognized")

def get_image_size(dataset_type : Era5DatasetType): 
    if dataset_type == Era5DatasetType.FULL_RESOLUTION: 
        return 1440, 721
    elif dataset_type == Era5DatasetType.HALF_RESOLUTION:
        return 256, 128
    else: 
        raise ValueError("Era5DatasetType not recognized")

def get_file_degs(dataset_type : Era5DatasetType): 
    if dataset_type == Era5DatasetType.FULL_RESOLUTION: 
        return "0.25deg"
    elif dataset_type == Era5DatasetType.HALF_RESOLUTION:
        return "1.40625deg"
    else: 
        raise ValueError("Era5DatasetType not recognized")

def get_dataset_path(dataset_type : Era5DatasetType):
    if dataset_type == Era5DatasetType.FULL_RESOLUTION:
        return "/gpfs/alpine/cli900/world-shared/restricted/era5/"
    elif dataset_type == Era5DatasetType.HALF_RESOLUTION:
        return "/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/"
    else:
        raise ValueError("Era5DatasetType not recognized")

def get_variable_mean_std(variable): 
    if variable not in VARIABLE_MEAN_STD: 
        raise ValueError(f"Variable: {variable} not recognized")
    return VARIABLE_MEAN_STD[variable]

def get_climatology(split):
    if split == "val":
        val_clim = {}
        for var in VARIABLE_CLIMATOLOGY: 
            val_clim[var] = VARIABLE_CLIMATOLOGY[var][0]
        return val_clim
    elif split == "test": 
        test_clim = {}
        for var in VARIABLE_CLIMATOLOGY: 
            test_clim[var] = VARIABLE_CLIMATOLOGY[var][1]
        return test_clim
    else: 
        print("Split not recognized")
        return 0