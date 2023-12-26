class Customer():
	def __init__(self, current_time, home_location):
		self.home_location = home_location
		self.origin_time = current_time
		self.id = -1
		self.state = None

	def __repr__(self):
		return f'Customer {self.id} {self.origin_time, self.home_location}'

	def update_state(self, current_time):
		self.state = [self.home_location, current_time]