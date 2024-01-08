import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from copy import deepcopy
from ReplayBuffer import SimpleReplayBuffer, PrioritizedReplayBuffer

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
		self.delay_cost = 20.5
		self.gamma = 1.0
		self.not_serving_cost = 10.0
		self.comp_per_order_cost = 2.0
		self.deviation_multiplier_cost = 1.0
		self.model = NN(self.envt.num_locations)
		self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
		self.target = NN(self.envt.num_locations)
		self.target.load_state_dict(self.model.state_dict())

		self.num_min_train_samples = 100
		self.num_samples = 50

		# Get Replay Buffer
		min_len_replay_buffer = 10000
		epochs_in_episode = (self.envt.stop_epoch - self.envt.start_epoch) / self.envt.epoch_length
		len_replay_buffer = max((min_len_replay_buffer, epochs_in_episode))
		self.replay_buffer = PrioritizedReplayBuffer(MAX_LEN=int(len_replay_buffer))

	def get_value(self, experience, use_target = False):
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
			direct_cost = self.not_serving_cost if not action['Order'].epochs_remaining else 5.0
			downstream_cost = downstream_values.get(action['Order'].id, 0)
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
		return self._format_nn_input(delayed_orders, next_time)

	def _get_current_state_input(self, experience):
		orders = {order.id : deepcopy(order) for order in experience.orders if order.id in experience.orders_used}
		return self._format_nn_input(orders, experience.time)

	def _format_nn_input(self, orders, time):
		inputs, orders_used = [], list(orders.keys())
		for order_id, order in orders.items():
			time_input = time / self.envt.stop_epoch
			destination_input = order.destination
			deadline_input = order.deadline / self.envt.stop_epoch
			epochs_remaining_input = order.epochs_remaining / ((self.envt.stop_epoch - self.envt.start_epoch) / self.envt.epoch_length)
			inputs.append([time_input, destination_input, deadline_input, epochs_remaining_input])
		return orders_used, torch.tensor(inputs).float()

	def remember(self, experience):
		self.replay_buffer.add(experience)

	def update(self, store):
		if self.num_min_train_samples > len(self.replay_buffer):
			return

		beta = min(1, 0.4 + 0.6 * (self.envt.num_days_trained / 200.0))
		experiences, weights, batch_idxes = self.replay_buffer.sample(self.num_samples, beta)

		for experience_idx, (experience, batch_idx) in enumerate(zip(experiences, batch_idxes)):
			experience = deepcopy(experience)
			values = self.get_value(experience, use_target = True)
			decisions = store.select_decisions(values, experience.orders, experience.customers, is_training=False)

			print(decisions)
			# print(values)
			exit()

		print("HERE")
		exit()

		# Sample experiences from the replay buffer
		if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
		    # If using prioritized replay, calculate the beta value for sampling
		    beta = min(1, 0.4 + 0.6 * (self.envt.num_days_trained / 200.0))
		    experiences, weights, batch_idxes = self.replay_buffer.sample(self.num_samples, beta)
		else:
		    # For simple replay buffer
		    experiences = self.replay_buffer.sample(self.num_samples)
		    weights = None

		# Iteratively update the policy based on each sampled experience
		for experience_idx, (experience, batch_idx) in enumerate(zip(experiences, batch_idxes)):
		    # Apply weights to the experiences if using a prioritized replay buffer
		    w = np.array([weights[experience_idx]] * self.envt.num_agents) if weights is not None else None

		    # Get the temporal-difference target (TD-target)
		    scored_actions_all_agents = self.get_value([experience], network=self.target_model)
		    final_pairings, id_to_pairings = self.pair_scores(scored_actions_all_agents, experience.feasible_actions_all_agents)
		    _, scores = central_agent.choose_actions(final_pairings, id_to_pairings, len(experience.agents), experience.request_ids, is_training=False)
		    value_next_state = [scores[i] for i in range(len(scores))]
		    supervised_targets = np.array(value_next_state).reshape((-1, 1))

		    # Update the neural network based on the TD-target
		    action_inputs_all_agents, _ = self._format_experiences([experience], is_current=True)
		    self.model.fit(action_inputs_all_agents, supervised_targets, batch_size=self.batch_size_fit, sample_weight=w, verbose=0)

		    # If using a prioritized replay buffer, update the priorities based on the new loss
		    if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
		        predicted_values = self.model.predict(action_inputs_all_agents, batch_size=self.batch_size_predict)
		        loss = np.mean((predicted_values - supervised_targets) ** 2 + 1e-6)
		        self.replay_buffer.update_priorities([batch_idx], [loss])

		    # Perform a soft update of the target model using the weights from the trained model
		    self.update_target_model([])




