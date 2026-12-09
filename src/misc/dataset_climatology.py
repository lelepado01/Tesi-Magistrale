
import sys
sys.path.append("src")
import xarray as xr
from dask.distributed import Client


def calc_mean_std(year, start, end, variable, v):
    root_dir = "/gpfs/alpine/cli900/world-shared/restricted/era5/0.25deg/"
    # root_dir = "/gpfs/alpine/cli900/world-shared/data/collections/weather-bench_v1/1.40625deg/"

    file_name = root_dir + variable + "/" + f"{variable}_{year}_0.25deg.nc"
    # file_name = root_dir + variable + "/" + f"{variable}_{year}_1.40625deg.nc"
    dataset = xr.open_dataset(file_name)

    if variable != "mean_sealevel_pressure":
        dataset = dataset.isel(plev=slice(12-4, 12))
    d = dataset.isel(time=slice(start, end))
    mean = d[v].mean()

    return mean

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
        "temperature": "t",
        "specific_humidity": "q",
        "u_component_of_wind": "u",
        "v_component_of_wind": "v",
        # "mean_sealevel_pressure": "msl",
    } 

    # subdivide years equally among workers
    time = 365 * 24
    time_per_worker = int(time / connected_workers)
    train_num, val_num, test_num, years = 38, 2, 8, range(1970, 2018)
    years = years[train_num+val_num:]
    # years = years[train_num:-test_num]
    print("Years: ", years)

    res = []
    for variable in variables:
        mean = 0
        for year in years: 
            for i in range(connected_workers):
                start_time = i * time_per_worker
                end_time = (i + 1) * time_per_worker

                rv = client.submit(calc_mean_std, year, start_time, end_time, variable, variables[variable])
                res.append(rv)
            
            means = [x.result() for x in res]
            mean += sum(means) / len(means)

        mean = mean / len(years)

        print("FINAL: Mean for " + variable + ": " + str(mean.values))


    print("Shutting down the cluster")
    workers_list = list(workers_info)
    disconnect(client, workers_list)