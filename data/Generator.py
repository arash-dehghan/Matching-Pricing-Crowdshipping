import numpy

class Generator():
	def __init__(self, order_location_distribution, customer_location_distribution, order_arrival_distribution, customer_arrival_distribution, seed):
		self.order_location_distribution = order_location_distribution
		self.customer_location_distribution = customer_location_distribution
		self.order_arrival_distribution = order_arrival_distribution
		self.customer_arrival_distribution = customer_arrival_distribution
		self.np = numpy.random.RandomState(seed)

	def get_orders(self, decision_epoch):
		number_orders = self.get_number_orders(decision_epoch)
		dropoff_locations = self.get_dropoff_locations(decision_epoch, number_orders)
		return [Order(time, loc) for loc in locations]

	def get_customers(self, time):
		print("hello")

	def get_number_orders(self, decision_epoch, std=1):
		avg = self.order_arrival_distribution[decision_epoch]
		return max(int(self.np.normal(avg, std)), 0) if avg else 0

	def get_dropoff_locations(self, decision_epoch, number_orders):
		probs = self.order_location_distribution[decision_epoch]
		loc_ids = numpy.arange(1, len(probs) + 1)
		return self.np.choice(loc_ids, size=number_orders, p=probs)


