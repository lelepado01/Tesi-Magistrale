
import sys
from dask.distributed import Client
import xarray as xr
import matplotlib.pyplot as plt
import numpy as np

# optimal patch size for having 256x256 images
# images will still need to have size corrected, as sometimes pixels are 129
# IMP: this is the only way I managed to select xarray data pixel-wise
LAT_PATCH_SIZE = 1.44
LON_PATCH_SIZE = 1.45
IMAGE_SIZE = 128
PATCHES_PER_WORKER = -1 # if -1 all patches are saved
SAVE_IMGS = False
DATASET_FOLDER = "./dataset"

def dataset_to_grid(dataset, content):
    dataset = dataset[content].to_dataframe().reset_index().drop(["time", "lev"], axis=1)
    dataset = dataset.pivot(index='lat', columns='lon', values=content)
    # the x axis is inverted, so we need to reverse the order
    dataset = dataset.reindex(index=dataset.index[::-1])

    return dataset

def save_patches(patches): 
    for patch in patches: 
        # Subset the data
        subset = ds.sel(
            lat=slice(patch['lat_min'], patch['lat_max']),
            lon=slice(patch['lon_min'], patch['lon_max'])
        )
        subset = subset.drop(['time', 'lev'])

        # Save as a png file
        print(f'Saving patch {patch["patch_id"]}')
        subset.to_netcdf(f'{DATASET_FOLDER}/patch_{patch["patch_id"]}.nc4')
        print(f'Patch {patch["patch_id"]} saved')

        # # plot image of patch for lnsp variable
        if SAVE_IMGS: 
            subset["lnsp"] = subset["lnsp"][0, 0, :, :]
            plt.imshow(subset["lnsp"], cmap='viridis')
            plt.savefig(f'{DATASET_FOLDER}/patch_{patch["patch_id"]}.png')
            plt.close()


def disconnect(client, workers_list):
    client.retire_workers(workers_list, close_workers=True)
    client.shutdown()

if __name__ == '__main__':

    sched_file = str(sys.argv[1]) #scheduler file
    num_workers = int(sys.argv[2]) # number of workers to wait for

    client = Client(scheduler_file=sched_file)
    client.wait_for_workers(n_workers=num_workers)
    workers_info=client.scheduler_info()['workers']
    connected_workers = len(workers_info)

    ds = xr.open_dataset("/gpfs/alpine/cli147/scratch/gabrielepadovani/hackaton/lnsp_152_h3f7-ndjf_172800.ml-dgg.O8000.global.nc4")

    lat_min, lat_max = ds.lat.min().values, ds.lat.max().values
    lon_min, lon_max = ds.lon.min().values, ds.lon.max().values

    patches = []
    for lat_idx, lat in enumerate(np.arange(lat_min, lat_max, LAT_PATCH_SIZE)):
        for lon_idx, lon in enumerate(np.arange(lon_min, lon_max, LON_PATCH_SIZE)):
            patch = {
                'patch_id': f'{lat_idx}_{lon_idx}',
                'lat_max': float(lat),
                'lat_min': float(lat + LAT_PATCH_SIZE),
                'lon_min': float(lon),
                'lon_max': float(lon + LON_PATCH_SIZE)
            }
            patches.append(patch)

    # split patches among workers
    patches_divided = []
    patches_per_worker = len(patches) // num_workers
    for i in range(num_workers):
        start = i * patches_per_worker
        end = start + patches_per_worker
        patches_divided.append(patches[start:end])

    for patches_worker, i in zip(patches_divided, range(connected_workers)):
        print(f"Worker {i} is saving {len(patches_worker)} patches")
        rv = client.submit(save_patches, patches_worker[:PATCHES_PER_WORKER] if PATCHES_PER_WORKER != -1 else patches_worker)
        rv.result()

    # Close the original NetCDF file
    ds.close()

    # check all files in dataset folder
    # add labels to patches.txt 
    # (just to have a list of all patches)
    import os
    files = os.listdir(DATASET_FOLDER)
    files.remove("patches.txt")
    filelist_path = f"{DATASET_FOLDER}/patches.txt"
    with open(filelist_path, "w") as f:
        for file in files:
            f.write(f"{file}\n")


    # Disconnect the client
    print("Shutting down the cluster")
    workers_list = list(workers_info)
    disconnect(client, workers_list)
