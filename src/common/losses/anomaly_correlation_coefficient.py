
import torch

from common.utils.data_manipulation import unpack_latitude_vector
from common.utils.normalize import get_unnormalized_variable, normalize_for_climatology

class AnomalyCorrelationCoefficient(torch.nn.Module):

    def __init__(self, variables):
        super(AnomalyCorrelationCoefficient, self).__init__()
        self.variables = variables

    def forward(self, prediction, target, lat, C): 

        for i, var in enumerate(self.variables):
            prediction[:, i] = get_unnormalized_variable(prediction[:, i], var)
            target[:, i] = get_unnormalized_variable(target[:, i], var)

        # subtract climatology from variable tensor
        prediction, target = normalize_for_climatology(prediction, target, C)
        # correct latitude shape to multiply
        w_lat = unpack_latitude_vector(lat, prediction.shape[4])

        total = 0
        loss_dict = {}
        for v, var in enumerate(self.variables):
            loss_dict[f"lwacc_{var}"] = 0
            for h in range(prediction.shape[2]):
                pred_prime = prediction[:, v, h] - torch.mean(prediction[:, v, h])
                gt_prime = target[:, v, h] - torch.mean(target[:, v, h])
                err_nom = torch.sum(w_lat * pred_prime * gt_prime)
                err_denom = torch.sqrt(torch.sum(w_lat * pred_prime**2) * torch.sum(w_lat * gt_prime**2))
                total += err_nom / err_denom
                loss_dict[f"lwacc_{var}"] += err_nom / err_denom

            loss_dict[f"lwacc_{var}"] /= prediction.shape[2]

        loss_dict["lwacc"] = total / (prediction.shape[1] * prediction.shape[2])

        return loss_dict


