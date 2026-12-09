
from torchvision.transforms import transforms

from common.datasets.utils.era5_utils import get_variable_mean_std

def get_normalized_variable(data, var_name): 
    mean, std = get_variable_mean_std(var_name)
    norm = transforms.Normalize(mean, std)
    return norm(data.unsqueeze(0)).squeeze(0)

def get_unnormalized_variable(data, var_name): 
    mean, std = get_variable_mean_std(var_name)
    denorm = transforms.Normalize(-mean/std, 1/std)
    return denorm(data.unsqueeze(0)).squeeze(0)

def normalize_for_climatology(pred, targ, C): 
    pred = pred.permute(1, 0, 2, 3, 4)
    targ = targ.permute(1, 0, 2, 3, 4)
    for i, var in enumerate(C):
        pred[i:,] -= C[var]
        targ[i,:] -= C[var] 
    pred = pred.permute(1, 0, 2, 3, 4)
    targ = targ.permute(1, 0, 2, 3, 4)

    return pred, targ
