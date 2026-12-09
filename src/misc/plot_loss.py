
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import os
import sys

OUT_DIR = "./benchmarks/"
VERSION = ""

def main(): 

    # take version from args
    if len(sys.argv) > 1:
        version_number = int(sys.argv[1])
        VERSION = "version_" + str(version_number)
    else:
        # save fitness plot from the last csv file in the logs folder
        files = os.listdir("logs/default")
        file_nums  = [int(f.split("_")[1]) for f in files]
        file_nums.sort()
        VERSION = "version_" + str(file_nums[-1])
    path = os.path.join("logs/default", VERSION, "metrics.csv")

    df = pd.read_csv(path)
    # print(df)

    matplotlib.rc('axes',edgecolor='white')
    matplotlib.rc('lines',c='white')

    try: 
        plt.plot(df["val_loss_step"].dropna(), color='#48cfae', alpha=1, label="Validation Loss Smoothed")
        # smoothed_losses = df["val_loss"].dropna().rolling(3).mean()
        # plt.plot(smoothed_losses, color='#fe6d73', alpha=1, label="Validation Loss Smoothed")
    except:
        plt.plot(df["val_loss"].dropna(), color='#48cfae', alpha=1, label="Validation Loss")
        # smoothed_losses = df["val_loss"].dropna().rolling(3).mean()
        # plt.plot(smoothed_losses, color='#fe6d73', alpha=0.5, label="Validation Loss Smoothed")
    plt.xlabel("Epoch").set_color('white')
    plt.ylabel("Loss (MSE)").set_color('white')
    plt.xticks(color='white')
    plt.yticks(color='white')
    plt.tick_params(axis='x', colors='white')
    plt.tick_params(axis='y', colors='white')
    # plt.legend()
    plt.savefig(os.path.join(OUT_DIR, "fitness.png"), transparent=True)
    plt.close()


if __name__ == "__main__":
    main()