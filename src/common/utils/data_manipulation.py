
import torch
import numpy as np

def dict_to_tensor(d : dict):
    return torch.stack([variable for _, variable in d.items()], dim=1) 

def closest_value_index(lst, n):
    lst = [abs(x - n) for x in lst]
    return np.argmin(np.array(lst))

def unpack_latitude_vector(lat, shape): 
    return lat.unsqueeze(1).repeat(1, shape, 1)