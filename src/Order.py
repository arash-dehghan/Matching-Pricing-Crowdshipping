class Order():
	def __init__(self, current_time, destination, direct_travel_time):
		self.destination = destination
		self.origin_time = current_time
		self.direct_travel_time = direct_travel_time
		self.deadline = -1
		self.epochs_remaining = -1
		self.id = -1

	def __repr__(self):
		return f'Order {self.id} {self.origin_time, self.destination, self.deadline, self.epochs_remaining}'