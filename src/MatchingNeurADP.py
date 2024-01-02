import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy

class NN(nn.Module):
	def __init__(self, num_destinations, emb_dim = 64):
		super(NN, self).__init__()
		self.destination_embed = nn.Embedding(num_destinations, emb_dim)
		self.fc1 = nn.Linear(3 + emb_dim, 64)
		self.fc2 = nn.Linear(64, 128)
		self.fc3 = nn.Linear(128, 64)
		self.output = nn.Linear(64, 1)

	def forward(self, x):
		current_time, destination, required_time, epochs_remaining = x[:, 0], x[:, 1].long(), x[:, 2], x[:, 3]
		destination_emb = self.destination_embed(destination)
		combined_input = torch.cat((current_time.unsqueeze(1), destination_emb, required_time.unsqueeze(1), epochs_remaining.unsqueeze(1)), 1)
		x = F.relu(self.fc1(combined_input))
		x = F.relu(self.fc2(x))
		x = F.relu(self.fc3(x))
		return self.output(x)

class MatchingNeurADP():
	def __init__(self, envt, load_model_loc=''):
		self.envt = envt
		self.delay_cost = 2.5
		self.gamma = 1.0
		self.model = NN(self.envt.num_locations)
		self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
		self.target = NN(self.envt.num_locations)
		self.target.load_state_dict(self.model.state_dict())

	def get_value(self, experience, use_target = False):
		formatted_experience = self._format_experience(experience)
		output = self.target(formatted_experience) if use_target else self.model(formatted_experience)
		downstream_values = {i: (float(v[0]) if i in experience.orders_used else 0) for i, v in enumerate(output)}
		actions = []
		for order_id, order_actions in experience.order_feasible_actions.items():
			for action in order_actions:
				total_cost = self._get_direct_cost(action) + self.gamma * (downstream_values[order_id] if action[1] is None else 0)
				label = self._get_action_label(action, order_id)
				actions.append((label, total_cost))
		actions = list(set(actions))
		return actions

	def _get_direct_cost(self, action):
		return self.delay_cost if action[0] is None else (action[1] / 10)

	def _get_action_label(self, action, order_id):
		return f'delay-{order_id}' if action[0] is None else '-'.join(str(order.id) for order in action[0]) + f'_{action[2].id}'
		
	def _format_experience(self, experience, current_time = False):
		if (experience.formatting_next is None) or (experience.formatting_current is None):
			experience.orders_used, experience.formatting_next = self._get_next_state_input(experience)
			experience.formatting_current = self._get_current_state_input(experience)
		return deepcopy(experience.formatting_current) if current_time else deepcopy(experience.formatting_next)

	def _get_next_state_input(self, experience):
		delayed_orders = {}
		for order in experience.orders:
			if order.epochs_remaining > 0:
				next_time_order = deepcopy(order)
				next_time_order.epochs_remaining -= 1
				delayed_orders[next_time_order.id] = next_time_order
		next_time = experience.time + self.envt.epoch_length
		return self._format_nn_input(delayed_orders, next_time)

	def _get_current_state_input(self, experience):
		orders = {order.id : deepcopy(order) for order in experience.orders if order.id in experience.orders_used}
		return self._format_nn_input(orders, experience.time)

	def _format_nn_input(self, orders, time):
		inputs = []
		orders_used = list(orders.keys())
		for order_id, order in orders.items():
			time_input = time / self.envt.stop_epoch
			destination_input = order.destination
			deadline_input = order.deadline / self.envt.stop_epoch
			epochs_remaining_input = order.epochs_remaining / ((self.envt.stop_epoch - self.envt.start_epoch) / self.envt.epoch_length)
			inputs.append([time_input, destination_input, deadline_input, epochs_remaining_input])
		return orders_used, torch.tensor(inputs).float()






