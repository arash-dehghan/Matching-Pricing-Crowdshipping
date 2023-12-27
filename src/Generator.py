import numpy
from Order import Order
from Customer import Customer

class Generator():
	def __init__(self, travel_data, order_location_distribution, customer_location_distribution, order_arrival_distribution, customer_arrival_distribution, horizon_length, epoch_length, seed):
		self.travel_data = travel_data
		self.order_location_distribution = order_location_distribution
		self.customer_location_distribution = customer_location_distribution
		self.order_arrival_distribution = order_arrival_distribution
		self.customer_arrival_distribution = customer_arrival_distribution
		self.horizon_length = horizon_length
		self.epoch_length = epoch_length
		self.np = numpy.random.RandomState(seed)

	def get_direct_travel_time(self, destination):
		return self.travel_data[0][destination]

	def get_orders(self, decision_epoch):
		number_orders = self.get_number_orders(decision_epoch)
		dropoff_locations = self.get_dropoff_locations(decision_epoch, number_orders)
		return [Order(decision_epoch * self.epoch_length, loc, self.get_direct_travel_time(loc)) for loc in dropoff_locations]

	def get_customers(self, decision_epoch):
		number_customers = self.get_number_customers(decision_epoch)
		home_locations = self.get_home_locations(decision_epoch, number_customers)
		return [Customer(decision_epoch * self.epoch_length, loc, self.get_direct_travel_time(loc)) for loc in home_locations]

	def get_number_customers(self, decision_epoch, std=1):
		avg = self.customer_arrival_distribution[decision_epoch]
		return max(int(self.np.normal(avg, std)), 0)

	def get_number_orders(self, decision_epoch, std=1):
		avg = self.order_arrival_distribution[decision_epoch]
		return max(int(self.np.normal(avg, std)), 0) if avg else 0

	def get_dropoff_locations(self, decision_epoch, number_orders):
		probs = self.order_location_distribution[decision_epoch]
		loc_ids = numpy.arange(1, len(probs) + 1)
		return self.np.choice(loc_ids, size=number_orders, p=probs)

	def get_home_locations(self, decision_epoch, number_customers):
		probs = self.customer_location_distribution[decision_epoch]
		loc_ids = numpy.arange(1, len(probs) + 1)
		return self.np.choice(loc_ids, size=number_customers, p=probs)

	def create_test_scenarios(self, num_days, is_orders):
		test_scenarios = {day: {} for day in range(num_days)}
		for day in range(num_days):
			for decision_epoch in range(int(self.horizon_length / self.epoch_length)):
				test_scenarios[day][decision_epoch] = self.get_orders(decision_epoch) if is_orders else self.get_customers(decision_epoch)
		return test_scenarios

