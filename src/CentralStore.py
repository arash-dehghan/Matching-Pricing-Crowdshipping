from itertools import combinations, permutations

class CentralStore():
	def __init__(self, envt, delay_allowed, car_capacity):
		self.envt = envt
		self.delay_allowed = delay_allowed
		self.car_capacity = car_capacity

	def add_information(self, new_orders, new_customers, global_order_id, global_customer_id):
		return self._process(new_orders, global_order_id, True), self._process(new_customers, global_customer_id, False)

	def _process(self, items, global_id, is_order):
		for item in items:
			item.id = global_id
			if is_order:
				item.deadline = item.origin_time + self.delay_allowed
				item.epochs_remaining = self._get_remaining_epochs(item.direct_travel_time)
			global_id += 1
		return global_id

	def _get_remaining_epochs(self, direct_travel_time):
		assert self.delay_allowed >= direct_travel_time
		return (self.delay_allowed - direct_travel_time) // self.envt.epoch_length
	
	def get_feasible_actions(self, orders, customers):
		potential_order_batchings = self._get_potential_batchings(orders)
		order_actions = {order.id : [(None, None)] for order in orders}
		for customer in customers:
			for batch in potential_order_batchings:
				feasible = self._is_feasible_matching(batch, customer)
				print(feasible)
				print(customer)
				print(batch)
			exit()
		exit()

	def _get_potential_batchings(self, orders):
		return [action for size in range(1, self.car_capacity + 1) for action in combinations(orders, size)]

	def _is_feasible_matching(self, batch, customer):
		location_deadlines = self._get_location_deadlines(batch)
		locations_to_visit = set([order.destination for order in batch])
		current_time, current_location = self.envt.current_time, 0
		best_ordering, best_timing = None, float('inf')

		for ordering in permutations(locations_to_visit):
			viable_ordering = True
			full_ordering = list(ordering) + [customer.home_location]
			for location in full_ordering:
				current_time += self.envt.get_travel_time(current_location, location)
				current_location = location
				if (current_location in locations_to_visit):


	def _get_location_deadlines(self, batch):
		location_deadlines = {}
		for order in batch:
			current_deadline = location_deadlines.get(order.destination, float('inf'))
			location_deadlines[order.destination] = min(order.deadline, current_deadline)
		return location_deadlines


