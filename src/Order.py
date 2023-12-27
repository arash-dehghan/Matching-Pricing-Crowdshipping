class Order():
	def __init__(self, current_time, destination):
		self.destination = destination
		self.origin_time = current_time
		self.deadline = -1
		self.id = -1
		self.state = None

	def __repr__(self):
		return f'Order {self.id} {self.origin_time, self.destination, self.deadline}'

	def update_state(self, current_time):
		self.state = [self.destination, self.deadline, current_time]