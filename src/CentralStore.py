from itertools import combinations, permutations
import docplex.mp.model as cpx
import cplex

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
		order_actions = {order.id : [(None, None, None, f'delay_{order.id}')] for order in orders}
		customer_actions = {customer.id : set() for customer in customers}
		feasible_actions = {f'delay_{order.id}' : ([order], None) for order in orders}
		for customer in customers:
			for batch in potential_order_batchings:
				best_order, best_time = self._is_feasible_matching(batch, customer)
				if len(best_order):
					for order in best_order:
						label = self._get_label(best_order, customer.id)
						feasible_actions[label] = (best_order, customer)
						order_actions[order.id].append((best_order, best_time, customer, label))
						customer_actions[customer.id].add(label)
						# customer_actions[customer.id].append((best_order, best_time, customer, label))
		return order_actions, customer_actions, feasible_actions

	def _get_label(self, ordering, customer):
		return '-'.join(str(o.id) for o in ordering) + f'_{customer}'

	def _get_potential_batchings(self, orders):
		return [action for size in range(1, self.car_capacity + 1) for action in combinations(orders, size)]

	def _is_feasible_matching(self, batch, customer):
		deadlines = self._get_location_deadlines(batch)
		locations = {order.destination for order in batch}
		best_order, best_time = [], float('inf')

		for order in permutations(locations):
			time, loc = self.envt.current_time, 0
			for next_loc in list(order) + [customer.home_location]:
				time += self.envt.get_travel_time(loc, next_loc)
				if next_loc in locations and time > deadlines[next_loc]:
					break
				loc = next_loc
			else:
				if time < best_time:
					best_time, best_order = time, order

		best_order = [order for loc in best_order for order in batch if order.destination == loc]
		return best_order, (best_time - self.envt.current_time)
	
	def _get_location_deadlines(self, batch):
		location_deadlines = {}
		for order in batch:
			current_deadline = location_deadlines.get(order.destination, float('inf'))
			location_deadlines[order.destination] = min(order.deadline, current_deadline)
		return location_deadlines

	def select_decisions(self, order_actions, customer_actions, feasible_actions, values, is_training):
		# Initialize the optimization model
		model = cpx.Model(name="Matching Model")

		# Define binary variables for matching actions
		x = {act: model.binary_var(name=f'x_{act}') for act in values.keys()}

		# Define order and customer constraints
		order_const = {order_id : model.add_constraint(ct=(model.sum(x[act[3]] for act in actions) == 1), ctname=f'const_order_{order_id}') for order_id, actions in order_actions.items()}
		customer_const = {customer_id : model.add_constraint(ct=(model.sum(x[act] for act in actions) <= 1), ctname=f'const_customer_{customer_id}') for customer_id, actions in customer_actions.items()}

		# Define objective
		obj = model.sum(var * (values[name] + self._get_noise(name, len(customer_actions), is_training)) for name, var in x.items())
		model.set_objective('min', obj)

		# Solve
		solution = model.solve()
		assert solution

		if solution._objective > 800:
			print(values)
			# print("HERE")
			exit()


		# print(solution._objective)
		# exit()

		return [feasible_actions[act] for act, value in values.items() if solution.get_value(f'x_{act}') > 0]

	def _get_noise(self, variable, num_customers, is_training):
		stdev = 1 + (4000 if variable.split('_')[0] == 'delay' else 1000) / ((self.envt.num_days_trained + 1) * num_customers)
		return abs(np.random.normal(0, stdev)) if is_training else 0

	def execute_decisions(self, decisions):
		delayed, served, lost = 0, 0, 0
		orders_delayed = []
		for orders, customer in decisions:
			if customer is None:
				assert len(orders) == 1
				order = orders[0]
				order.epochs_remaining -= 1
				assert order.epochs_remaining >= 0
				if order.epochs_remaining >= 1:
					orders_delayed.append(order)
					delayed += 1
				else:
					lost += 1
					print("IM HERE")
					exit()
			else:
				served += len(orders)

		return orders_delayed, delayed, served, lost








