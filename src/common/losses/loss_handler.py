
import matplotlib.pyplot as plt
import torch

# from common.losses.lat_weighted_mse import LatWeightedMSELoss

class LossHandler:
    def __init__(self, variables, sequence_length):
        self.DST_PATH = "imgs/losses/"
        self.variables = variables

        self.losses = {}
        for var in variables:
            self.losses[var] = [0] * sequence_length

        self.avg_losses = []

        # self.loss_fn = LatWeightedMSELoss(variables)
        self.loss_fn = torch.nn.MSELoss()

    def update_loss(self, sequence_index, out, target, lat):
        out = out.squeeze()
        target = target.squeeze()

        for i, var in enumerate(self.variables):
            self.losses[var][sequence_index] += self.loss_fn(out[i], target[i]).item()
            # self.losses[var][sequence_index] += self.loss_fn(out[i], target[i], lat).item()

        self.avg_loss = 0
        for var in self.variables:
            self.avg_loss += self.losses[var][-1]
        self.avg_loss /= len(self.variables)
        self.avg_losses.append(self.avg_loss)


    def get_losses(self, variable):
        return self.losses[variable]

    def get_avg_losses(self):
        return self.avg_losses

    def plot_losses(self, variable):
        plt.figure()
        plt.xlabel("Timestep")
        plt.ylabel("Loss")
        plt.title("Loss for " + variable)
        plt.plot(self.losses[variable])
        plt.savefig(self.DST_PATH + "loss_" + variable + ".png")
        plt.close()

    def plot_avg_losses(self):
        plt.figure()
        plt.xlabel("Timestep")
        plt.ylabel("Loss")
        plt.title("Average Loss")
        plt.plot(self.avg_losses)
        plt.savefig(self.DST_PATH + "avg_loss.png")
        plt.close()