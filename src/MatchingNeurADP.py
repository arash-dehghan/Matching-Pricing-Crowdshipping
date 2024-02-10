import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
from ReplayBuffer import SimpleReplayBuffer, PrioritizedReplayBuffer

class NN(nn.Module):
	def __init__(self, num_destinations, emb_dim = 100):
		super(NN, self).__init__()
		self.destination_embed = nn.Embedding(num_destinations, emb_dim)
		self.fc1 = nn.Linear(5 + emb_dim, 64)
		self.fc2 = nn.Linear(64, 128)
		self.fc3 = nn.Linear(128, 64)
		self.output = nn.Linear(64, 1)

	def forward(self, x):
		current_time, destination, required_time, epochs_remaining, num_orders, num_customers = x[:, 0], x[:, 1].long(), x[:, 2], x[:, 3], x[:, 4], x[:, 5]
		destination_emb = self.destination_embed(destination)
		combined_input = torch.cat((current_time.unsqueeze(1), destination_emb, required_time.unsqueeze(1), epochs_remaining.unsqueeze(1), num_orders.unsqueeze(1), num_customers.unsqueeze(1)), 1)
		x = F.relu(self.fc1(combined_input))
		x = F.relu(self.fc2(x))
		x = F.relu(self.fc3(x))
		return self.output(x)

class MatchingNeurADP():
	def __init__(self, envt, total_train_days, load_model_loc=''):
		self.envt = envt
		self.total_train_days = total_train_days
		self.delay_cost = 20.5
		self.gamma = 1.0
		self.target_update_tau = 0.01
		self.delaying_cost = 5.0
		self.not_serving_cost = 10.0
		self.comp_per_order_cost = 2.0
		self.deviation_multiplier_cost = 1.0
		self.model = NN(self.envt.num_locations)
		self.target = NN(self.envt.num_locations)
		self.target.load_state_dict(self.model.state_dict())
		self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

		self.num_min_train_samples = 100
		self.num_samples = 50

		# Get Replay Buffer
		min_len_replay_buffer = 10000
		epochs_in_episode = (self.envt.stop_epoch - self.envt.start_epoch) / self.envt.epoch_length
		len_replay_buffer = max((min_len_replay_buffer, epochs_in_episode))
		# self.replay_buffer = SimpleReplayBuffer(MAX_LEN=int(len_replay_buffer))
		self.replay_buffer = PrioritizedReplayBuffer(MAX_LEN=int(len_replay_buffer))

	def soft_update(self):
	    with torch.no_grad():
	        for target_param, source_param in zip(self.target.parameters(), self.model.parameters()):
	            updated_weight = self.target_update_tau * source_param.data + (1 - self.target_update_tau) * target_param.data
	            target_param.data.copy_(updated_weight)

	def get_value(self, experience, use_target = False):
		experience = deepcopy(experience)
		formatted_experience = self._format_experience(experience)
		if not len(formatted_experience):
			downstream_values = {}
		else:
			output = self.target(formatted_experience) if use_target else self.model(formatted_experience)
			downstream_values = {experience.orders_used[i]: float(v[0]) for i, v in enumerate(output)}
		actions = {}
		for action_name, action in experience.feasible_actions.items():
			action['Direct Cost'], action['Total Cost'] = self._get_total_cost(action, downstream_values)
			actions[action_name] = action
		return actions

	def _get_total_cost(self, action, downstream_values):
		if action['Action Type'] == 'Delay':
			if action['Order'].epochs_remaining == 0:
				direct_cost = self.not_serving_cost
				downstream_cost = 0.0
			else:
				direct_cost = self.delaying_cost
				downstream_cost = downstream_values[action['Order'].id]
		else:
			direct_cost = (self.deviation_multiplier_cost * action['Time Diverted']) + (self.comp_per_order_cost * action['Number of Orders Served'])
			downstream_cost = 0.0
		return direct_cost, (direct_cost + self.gamma * downstream_cost)
		
	def _format_experience(self, experience, current_time = False):
		if (experience.formatting_next is None) or (experience.formatting_current is None):
			experience.orders_used, experience.formatting_next = self._get_next_state_input(experience)
			_, experience.formatting_current = self._get_current_state_input(experience)
		return deepcopy(experience.formatting_current) if current_time else deepcopy(experience.formatting_next)

	def _get_next_state_input(self, experience):
		delayed_orders = {}
		for order in experience.orders:
			if order.epochs_remaining > 0:
				next_time_order = deepcopy(order)
				next_time_order.epochs_remaining -= 1
				delayed_orders[next_time_order.id] = next_time_order
		next_time = experience.time + self.envt.epoch_length
		return self._format_nn_input(delayed_orders, experience.auxiliary, next_time)

	def _get_current_state_input(self, experience):
		orders = {order.id : deepcopy(order) for order in experience.previous_orders}
		return self._format_nn_input(orders, experience.previous_auxiliary, experience.time)

	def _format_nn_input(self, orders, auxiliary, time):
		inputs, orders_used = [], []
		num_orders, num_customers = auxiliary
		for order_id, order in orders.items():
			orders_used.append(order_id)
			time_input = time / self.envt.stop_epoch
			destination_input = order.destination
			deadline_input = order.deadline / self.envt.stop_epoch
			epochs_remaining_input = order.epochs_remaining / ((self.envt.stop_epoch - self.envt.start_epoch) / self.envt.epoch_length)
			num_orders_input = num_orders / 100
			num_customers_input = num_customers / 100
			inputs.append([time_input, destination_input, deadline_input, epochs_remaining_input, num_orders_input, num_customers_input])
		return orders_used, torch.tensor(inputs).float()

	def remember(self, experience):
		self.replay_buffer.add(experience)

	def extract_value(self, order, action, store, time):
		if len(action['Orders']) == 1:
			return action['Total Cost']
		else:
			total_cost, customer, batch = action['Direct Cost'], action['Customer Object'], action['Order Objects']
			new_batch = [o for o in batch if o.id != order.id]
			num_orders_served, time_diverted = store._is_feasible_matching(new_batch, customer, time)
			cost_without_order = (self.deviation_multiplier_cost * time_diverted) + (self.comp_per_order_cost * num_orders_served)
			return total_cost - cost_without_order

	def update(self, store):
		if self.num_min_train_samples > len(self.replay_buffer):
			return

		beta = min(1, 0.4 + 0.6 * (self.envt.num_days_trained / 200.0))
		experiences, weights, batch_idxes = self.replay_buffer.sample(self.num_samples, beta)
		weights = torch.tensor(weights, dtype=torch.float32)

		total_loss = 0.0

		for experience_idx, (experience, batch_idx) in enumerate(zip(experiences, batch_idxes)):
			experience = deepcopy(experience)
			w = np.array([weights[experience_idx]] * len(experience.previous_orders))
			values = self.get_value(experience, use_target = True)
			decisions = store.select_decisions(values, experience.orders, experience.customers, is_training=False)

			scores = [self.extract_value(order, act, store, experience.time) for order in experience.previous_orders for act in decisions.values() if order.id in act['Orders']]

			# scores = [act['Total Cost'] for order in experience.previous_orders for act in decisions.values() if order.id in act['Orders']]
			supervised_targets = torch.tensor(np.array(scores).reshape((-1, 1)), dtype=torch.float32)
			assert len(scores) == len(experience.previous_orders)

			current_inputs = self._format_experience(experience, current_time = True)
			outputs = self.model(current_inputs)

			loss_function = torch.nn.MSELoss(reduction='none')
			loss = loss_function(outputs, supervised_targets)
			weighted_loss = (loss * weights[experience_idx]).mean()

			total_loss += float(weighted_loss)

			# Backward pass and optimization
			self.optimizer.zero_grad()
			weighted_loss.backward()
			self.optimizer.step()

			# Update replay buffer weights
			predicted_values = self.model(current_inputs)
			loss = float(torch.mean((predicted_values - supervised_targets) ** 2 + 1e-6))
			self.replay_buffer.update_priorities([batch_idx], [loss])

		self.soft_update()

		return total_loss / self.num_samples

	# def update(self, store):
	# 	if self.num_min_train_samples > len(self.replay_buffer):
	# 		return

	# 	experiences = self.replay_buffer.sample(self.num_samples)
	# 	total_loss = 0.0

	# 	for experience_idx, experience in enumerate(experiences):
	# 		experience = deepcopy(experience)
	# 		values = self.get_value(experience, use_target = True)
	# 		decisions = store.select_decisions(values, experience.orders, experience.customers, is_training=False)

	# 		scores = [act['Total Cost'] for order in experience.previous_orders for act in decisions.values() if order.id in act['Orders']]
	# 		supervised_targets = torch.tensor(np.array(scores).reshape((-1, 1)), dtype=torch.float32)
	# 		assert len(scores) == len(experience.previous_orders)

	# 		current_inputs = self._format_experience(experience, current_time = True)
	# 		outputs = self.model(current_inputs)

	# 		loss_function = torch.nn.MSELoss(reduction='none')
	# 		loss = loss_function(outputs, supervised_targets).mean()

	# 		total_loss += float(loss)

	# 		# Backward pass and optimization
	# 		self.optimizer.zero_grad()
	# 		loss.backward()
	# 		self.optimizer.step()

	# 	self.soft_update()

	# 	return total_loss / self.num_samples


