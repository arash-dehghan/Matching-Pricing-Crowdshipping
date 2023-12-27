from pandas import read_csv
import numpy as np
from copy import deepcopy

class Environment():
    def __init__(self, epoch_length, horizon_length, dead_period, car_cap, data):
        self.travel_time = read_csv(f'../data/datasets/{data}/travel_time_20.csv', header=None).values
        self.num_locations = len(self.travel_time)
        self.num_days_trained = 0
        self.start_epoch = 0
        self.stop_epoch = horizon_length
        self.epoch_length = epoch_length
        self.dead_period = dead_period
        self.car_capacity = car_cap
        self.current_time = 0

    def get_travel_time(self, source, destination):
        return self.travel_time[source, destination]







					