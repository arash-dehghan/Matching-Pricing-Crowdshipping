from itertools import combinations, permutations
import numpy as np
import docplex.mp.model as cpx
import cplex
from copy import deepcopy

class CentralStore():
	def __init__(self, envt, delay_allowed, car_capacity, train_days):
		self.envt = envt
		self.delay_allowed = delay_allowed
		self.car_capacity = car_capacity
		self.total_train_days = train_days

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
		return max(0, (self.delay_allowed - direct_travel_time) // self.envt.epoch_length)

	def get_auxiliary_information(self, orders, customers):
		num_orders = len(orders)
		num_customers = len(customers)
		return [num_orders, num_customers]
	
	def get_feasible_actions(self, orders, customers):
		feasible_actions = {f'Delay_{order.id}' : {'Action Type' : 'Delay', 'Order': order, 'Orders' : [order.id], 'Customer' : -1} for order in orders}
		for customer in customers:
			for batch in self._get_potential_batchings(orders):
				num_orders_served, time_diverted = self._is_feasible_matching(batch, customer)
				if num_orders_served:
					label = self._get_label(batch, customer.id)
					feasible_actions[label] = {'Action Type' : 'Matching', 'Orders' : [order.id for order in batch], 'Customer' : customer.id, 'Time Diverted': time_diverted, 'Number of Orders Served': num_orders_served, 'Order Objects': deepcopy(batch), 'Customer Object': deepcopy(customer)}
		return feasible_actions

	def _get_potential_batchings(self, orders):
		return [action for size in range(1, self.car_capacity + 1) for action in combinations(orders, size)]

	def _is_feasible_matching(self, batch, customer, current_time = None):
		locations, deadlines = {order.destination for order in batch}, self._get_location_deadlines(batch)
		best_order, best_time = [], float('inf')
		if current_time is None:
			current_time = self.envt.current_time


		for order in permutations(locations):
			time, loc = current_time, 0
			for next_loc in list(order) + [customer.home_location]:
				time += self.envt.get_travel_time(loc, next_loc)
				if (next_loc in locations) and (time > deadlines[next_loc]):
					break
				loc = next_loc
			else:
				if (time < best_time):
					best_time, best_order = time, order

		time_diverted = best_time - (current_time + customer.direct_travel_time)
		return (0, float('inf')) if best_time == float('inf') else (len(batch), time_diverted)

	def _get_location_deadlines(self, batch):
		location_deadlines = {}
		for order in batch:
			current_deadline = location_deadlines.get(order.destination, float('inf'))
			location_deadlines[order.destination] = min(order.deadline, current_deadline)
		return location_deadlines

	def _get_label(self, ordering, customer_id):
		return 'Match_' + '-'.join(str(o.id) for o in ordering) + f'_{customer_id}'

	def select_decisions(self, actions, orders, customers, is_training):
		# Initialize the optimization model
		model = cpx.Model(name="Matching Model")

		# Define binary variables for matching actions
		bin_vars = {act: model.binary_var(name=act) for act in actions.keys()}

		# Define order and customer constraints
		order_const = {order.id : model.add_constraint(ct=(model.sum(bin_vars[name] for name, action in actions.items() if order.id in action['Orders']) == 1), ctname=f'const_order_{order.id}') for order in orders}
		customer_const = {customer.id : model.add_constraint(ct=(model.sum(bin_vars[name] for name, action in actions.items() if customer.id == action['Customer']) <= 1), ctname=f'const_customer_{customer.id}') for customer in customers}

		# Define objective
		obj = model.sum( bin_vars[name] * (action['Total Cost'] + self._get_noise(action['Action Type'], is_training)) for name, action in actions.items())

		model.set_objective('min', obj)

		# Solve
		solution = model.solve()
		assert solution

		return {name : act for name, act in actions.items() if solution.get_value(name) > 0}

	def _get_noise(self, action_type, is_training, noise_max = -10):
		if not is_training:
			return 0.0
		else:
			mean = np.interp(self.envt.num_days_trained, [0, self.total_train_days], [noise_max, 0])
			mean_adjustment = 0.0 if action_type == 'Delay' else 0.0
			adjusted_mean = mean + mean_adjustment
			stochastic_value = np.random.normal(adjusted_mean, 1)
			return min(stochastic_value, 0)

	def execute_decisions(self, decisions):
		orders_delayed, delayed, served, lost, total_cost = [], 0, 0, 0, 0
		for name, decision in decisions.items():
			if decision['Action Type'] == 'Matching':
				served += decision['Number of Orders Served']
			else:
				order = decision['Order']
				if order.epochs_remaining > 0:
					order.epochs_remaining -= 1
					delayed += 1
					orders_delayed.append(order)
				else:
					lost += 1
			total_cost += decision['Direct Cost']
		return orders_delayed, delayed, served, lost, total_cost








