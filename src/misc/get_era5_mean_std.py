
import sys
import xarray as xr
from dask.distributed import Client

def calc_mean_std(year, start, end, variable, v):
    root_dir = "/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/0.25deg/"

    file_name = root_dir + variable + "/" + f"{variable}_{year}_0.25deg.nc"
    dataset = xr.open_dataset(file_name)

    if variable != "mean_sealevel_pressure":
        dataset = dataset.isel(plev=slice(12-4, 12))
    d = dataset.isel(time=slice(start, end))
    mean = d[v].mean()
    std = d[v].std()

    return mean, std

def disconnect(client, workers_list):
    client.retire_workers(workers_list, close_workers=True)
    client.shutdown()

if __name__ == '__main__':
    sched_file = str(sys.argv[1]) #scheduler file
    num_workers = int(sys.argv[2]) # number of workers to wait for

    # 1. Connects to the dask-cuda-cluster
    client = Client(scheduler_file=sched_file)
    print("client information ",client)

    # 2. Blocks until num_workers are ready
    print("Waiting for " + str(num_workers) + " workers...")
    client.wait_for_workers(n_workers=num_workers)

    workers_info=client.scheduler_info()['workers']
    connected_workers = len(workers_info)
    print(str(connected_workers) + " workers connected")

    variables = {
        # "temperature": "t",
        # "specific_humidity": "q",
        # "u_component_of_wind": "u",
        # "v_component_of_wind": "v",
        "mean_sealevel_pressure": "msl",
    } 

    # subdivide years equally among workers
    time = 365 * 24
    time_per_worker = int(time / connected_workers)
    years = range(1980, 2020)

    res = []
    for variable in variables:
        mean = 0
        std = 0
        for year in years: 
            for i in range(connected_workers):
                start_time = i * time_per_worker
                end_time = (i + 1) * time_per_worker

                rv = client.submit(calc_mean_std, year, start_time, end_time, variable, variables[variable])
                res.append(rv)
            
            ress = [x.result() for x in res]
            means, stds = zip(*ress)

            mean += sum(means) / len(means)
            std += sum(stds) / len(stds)

        mean = mean / len(years)
        std = std / len(years)

        print("FINAL: Mean for " + variable + ": " + str(mean.values))
        print("FINAL: Std for " + variable + ": " + str(std.values))


    print("Shutting down the cluster")
    workers_list = list(workers_info)
    disconnect(client, workers_list)

# if __name__ == '__main__':
#     variables = {
#         "temperature": "t",
#         "specific_humidity": "q",
#         "u_component_of_wind": "u",
#         "v_component_of_wind": "v",
#     } 

#     years = range(1980, 2022)

#     res = []
#     for variable in variables:

#         data = xr.open_dataset(f"/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/0.25deg/{variable}/{variable}_1980_0.25deg.nc")
#         data = data.isel(plev=slice(12-4, 12))
#         data = data.isel(time=slice(0, 365*24))

#         mean = data[variables[variable]].mean()
#         std = data[variables[variable]].std()

#         print("FINAL: Mean for " + variable + ": " + str(mean.values))
#         print("FINAL: Std for " + variable + ": " + str(std.values))




