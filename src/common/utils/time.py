
import pandas as pd

def timestep_to_era5(timestep, lead_time): 
    # get year, month, day, hour from previous timestep
    # this is for prediction at a specific time
    timestep = pd.DatetimeIndex([timestep])
    timestep = timestep - pd.Timedelta(hours=lead_time)
    return timestep.year[0], timestep.month[0], timestep.day[0], timestep.hour[0]

def to_datetime(year, month, day, hour):
    return pd.DatetimeIndex([str(year)+ "-"+ str(month) + "-" + str(day) + " " + str(hour) + ":00:00"])
