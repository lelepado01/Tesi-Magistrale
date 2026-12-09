
import torch

from common.utils.data_manipulation import unpack_latitude_vector
from common.utils.normalize import get_unnormalized_variable

class LatWeightedRMSELoss(torch.nn.Module):
    def __init__(self, variables):
        super(LatWeightedRMSELoss, self).__init__()
        self.standard_mse = torch.nn.MSELoss()
        self.variables = variables

    def forward(self, prediction, target, lat):

        for i, var in enumerate(self.variables):
            prediction[:, i] = get_unnormalized_variable(prediction[:, i], var)
            target[:, i] = get_unnormalized_variable(target[:, i], var)
        
        if lat == []: 
            mse = self.standard_mse(prediction, target)
            return {"lwrmse": torch.sqrt(mse)}

        error_vector = prediction - target

        w_lat = unpack_latitude_vector(lat, error_vector.shape[4])

        total_error = 0
        loss_dict = {}
        for v, var in enumerate(self.variables):
            loss_dict[f"lwrmse_{var}"] = 0
            for h in range(error_vector.shape[2]):
                lwmse = (error_vector[:, v, h] * w_lat).mean(dim=1).mean()
                total_error += lwmse
                loss_dict[f"lwrmse_{var}"] += lwmse
            loss_dict[f"lwrmse_{var}"] /= error_vector.shape[2]

        loss_dict["lwrmse"] = total_error / (error_vector.shape[1] * error_vector.shape[2])

        return loss_dict
