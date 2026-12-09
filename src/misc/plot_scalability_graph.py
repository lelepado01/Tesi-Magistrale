
import matplotlib.pyplot as plt

# xticks = [2, 16, 64, 128]
# x = [100 / xi for xi in xticks]
ddp_times = [100, 20, 4, 2]
deep_speed_times = [120, 20, 5, 3]

# plt.plot(xticks, y, color='blue', label='Epoch Execution Time')
# plt.plot(xticks, x, color='red', label='Linear Speedup')
# plt.yscale('log')
# plt.xticks(xticks)
# plt.ylabel("Epoch Execution Time (in minutes)")
# plt.xlabel("Number of Nodes")
# plt.legend()
# plt.show()

# processors = [2, 16, 64, 128]
# linear_speedup = [120 / xi for xi in processors]

# linear_speedup = [120 / xi for xi in linear_speedup]
# deep_speed_times = [120 / xi for xi in deep_speed_times]
# ddp_times = [120 / xi for xi in ddp_times]

import matplotlib
matplotlib.rc('axes',edgecolor='white')
matplotlib.rc('lines',c='white')

# plt.plot(processors, ddp_times, color='yellow', label='DDP')
# plt.plot(processors, deep_speed_times, color='#48cfae', label='DeepSpeed')
# plt.plot(processors, linear_speedup, color='#fe6d73', label='Linear Speedup')
# plt.yscale('log')
# plt.xticks(processors, color='white')
# plt.yticks(color='white')
# plt.ylabel("Epoch Speedup").set_color('white')
# plt.xlabel("Number of Nodes").set_color('white')
# plt.legend()
# plt.savefig("test", transparent=True)


model_size = [50, 100, 300, 600]
ds_times = [150, 160, 180, 190]



plt.plot(model_size, ds_times, color='#48cfae', label='DeepSpeed')
plt.xlabel("Number of parameters (in millions)").set_color('white')
plt.ylabel("Epoch Execution Time (in minutes)").set_color('white')
plt.xticks(model_size, color='white')
plt.yticks(color='white')
plt.legend()
plt.savefig("test", transparent=True)