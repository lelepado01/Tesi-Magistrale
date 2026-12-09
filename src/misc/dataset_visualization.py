
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
import os

def main2():
    root_dir = "/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/1.40625deg/temperature"
    file = "temperature_1979_1.40625deg.nc"

    ds = xr.open_dataset(os.path.join(root_dir, file))
    # print(ds)
    ds = ds.isel(time=0)
    ds = ds.isel(level=12)
    ds = ds.to_dataframe().reset_index()
    ds = ds.pivot(index='lat', columns='lon', values="t")
    # the x axis is inverted, so we need to reverse the order
    ds = ds.reindex(index=ds.index[::-1])

    ds = torch.Tensor(ds.values)

    print("1.4 deg: ", ds.mean())
    print("1.4 deg: ", ds.std())
    print("1.4 deg: ", ds.max())
    print("1.4 deg: ", ds.min())

    ds = (ds - ds.mean()) / ds.std()

    print("1.4 deg: ", ds.mean())
    print("1.4 deg: ", ds.std())
    print("1.4 deg: ", ds.max())
    print("1.4 deg: ", ds.min())

    # save image
    # plt.imshow(ds)
    # plt.savefig("test.png")

def main():
    root_dir = "/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/0.25deg/temperature"
    file = "temperature_1979_0.25deg.nc"

    # root_dir = "data/"
    # file = "IBTrACS.since1980.v04r00.nc"

    ds = xr.open_dataset(os.path.join(root_dir, file))
    # print(ds)
    ds = ds.isel(time=0)
    ds = ds.isel(plev=12)
    ds = ds.to_dataframe().reset_index()
    ds = ds.pivot(index='lat', columns='lon', values="t")
    # the x axis is inverted, so we need to reverse the order
    ds = ds.reindex(index=ds.index[::-1])

    ds = torch.Tensor(ds.values)

    print("0.25 deg: ", ds.mean())
    print("0.25 deg: ", ds.std())
    print("0.25 deg: ", ds.max())
    print("0.25 deg: ", ds.min())

    ds = (ds - ds.mean()) / ds.std()

    print("0.25 deg: ", ds.mean())
    print("0.25 deg: ", ds.std())
    print("0.25 deg: ", ds.max())
    print("0.25 deg: ", ds.min())
    # # save image
    # plt.imshow(ds)
    # plt.savefig("test.png")
    
    
if __name__ == "__main__":
    main()
    main2()
    