from itertools import combinations, permutations
import numpy as np
import docplex.mp.model as cpx
import cplex
import pulp as lp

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
		return max(0, (self.delay_allowed - direct_travel_time) // self.envt.epoch_length)
	
	def get_feasible_actions(self, orders, customers):
		feasible_actions = {f'Delay_{order.id}' : {'Action Type' : 'Delay', 'Order': order, 'Orders' : [order.id], 'Customer' : -1} for order in orders}
		for customer in customers:
			for batch in self._get_potential_batchings(orders):
				num_orders_served, time_diverted = self._is_feasible_matching(batch, customer)
				if num_orders_served:
					label = self._get_label(batch, customer.id)
					feasible_actions[label] = {'Action Type' : 'Matching', 'Orders' : [order.id for order in batch], 'Customer' : customer.id, 'Time Diverted': time_diverted, 'Number of Orders Served': num_orders_served}
		return feasible_actions

	def _get_potential_batchings(self, orders):
		return [action for size in range(1, self.car_capacity + 1) for action in combinations(orders, size)]

	def _is_feasible_matching(self, batch, customer):
		locations, deadlines = {order.destination for order in batch}, self._get_location_deadlines(batch)
		best_order, best_time = [], float('inf')

		for order in permutations(locations):
			time, loc = self.envt.current_time, 0
			for next_loc in list(order) + [customer.home_location]:
				time += self.envt.get_travel_time(loc, next_loc)
				if (next_loc in locations) and (time > deadlines[next_loc]):
					break
				loc = next_loc
			else:
				if (time < best_time):
					best_time, best_order = time, order

		time_diverted = best_time - (self.envt.current_time + customer.direct_travel_time)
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
		obj = model.sum( bin_vars[name] * (action['Total Cost'] + self._get_noise(action['Action Type'], len(customers), is_training)) for name, action in actions.items())

		model.set_objective('min', obj)

		# Solve
		solution = model.solve()
		assert solution

		return {name : act for name, act in actions.items() if solution.get_value(name) > 0}

	def select_decisions_pulp(self, actions, orders, customers, is_training):
		# Initialize the optimization model
		model = lp.LpProblem("Matching Model", lp.LpMinimize)

		# Define binary variables for matching actions
		bin_vars = {act: lp.LpVariable(act, cat='Binary') for act in actions.keys()}

		# Define order and customer constraints
		for order in orders:
			model += (lp.lpSum(bin_vars[name] for name, action in actions.items() if order.id in action['Orders']) == 1, f'const_order_{order.id}')
		
		for customer in customers:
			model += (lp.lpSum(bin_vars[name] for name, action in actions.items() if customer.id == action['Customer']) <= 1, f'const_customer_{customer.id}')

		# Define objective
		obj = lp.lpSum(bin_vars[name] * (action['Total Cost'] + self._get_noise(action['Action Type'], len(customers), is_training)) for name, action in actions.items())
		model += obj

		# Solve with muted output
		model.solve(lp.PULP_CBC_CMD(msg=0))

		# Check if a valid solution is found
		if model.status != lp.LpStatusOptimal:
			raise ValueError("No optimal solution found")

		return {name: act for name, act in actions.items() if bin_vars[name].varValue > 0}

	def _get_noise(self, action_type, num_customers, is_training):
		stdev = 1 + (4000 if action_type == 'Delay' else 1000) / ((self.envt.num_days_trained + 1) * max(num_customers,1))
		return abs(np.random.normal(0, stdev)) if is_training else 0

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








