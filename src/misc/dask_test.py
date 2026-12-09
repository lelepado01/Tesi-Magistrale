#!/usr/bin/env python

#
#  Based on an example from NVIDIA:
#
#    https://docs.olcf.ornl.gov/software/analytics/nvidia-rapids.html#rapids-on-summit
#

import sys
from dask.distributed import Client

def helloWorld(n):
    import socket
    myhost = socket.gethostname()
    return "[" + myhost + "] Hello World! " + str(n)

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

    # 3. Do computation
    # ...
    # ...

    res = []
    for i in range(connected_workers):
        rv = client.submit(helloWorld, i)
        res.append(rv)
    print([x.result() for x in res])


    # 4. Shutting down the dask-cuda-cluster
    print("Shutting down the cluster")
    workers_list = list(workers_info)
    disconnect(client, workers_list)

#
##  end
#