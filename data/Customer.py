class Customer():
	def __init__(self, current_time, home_location, direct_travel_time):
		self.home_location = home_location
		self.origin_time = current_time
		self.direct_travel_time = direct_travel_time
		self.id = -1

	def __repr__(self):
		return f'Customer {self.id} {self.origin_time, self.home_location}'