import sys
sys.dont_write_bytecode = True
import argparse
import pickle
from copy import deepcopy
from Generator import Generator
from Environment import Environment
from CentralStore import CentralStore
from MatchingNeurADP import MatchingNeurADP
from Experience import Experience
from tqdm import tqdm
import numpy as np
import json
import torch

def run(envt, store, neuradp, set_orders, set_customers, generator, is_training):
	envt.current_time = envt.start_epoch
	epochs = int((envt.stop_epoch - envt.start_epoch) / envt.epoch_length)
	global_order_id, global_customer_id = 0, 0
	previous_orders, previous_auxiliary = [], [0,0]
	set_orders, set_customers = deepcopy(set_orders), deepcopy(set_customers)
	total_delayed, total_served, total_lost, total_cost = 0, 0, 0, 0

	for decision_epoch in range(epochs):

		# Get new batch of orders and customers
		new_orders = generator.get_orders(decision_epoch) if is_training else set_orders[decision_epoch]
		customers = generator.get_customers(decision_epoch) if is_training else set_customers[decision_epoch]

		# Assign information to incoming orders and customers
		global_order_id, global_customer_id = store.add_information(new_orders, customers, global_order_id, global_customer_id)

		# Combine previous orders with new orders
		orders = previous_orders + new_orders

		# Extract auxiliary information
		auxiliary = store.get_auxiliary_information(orders, customers)

		# Get feasible actions for each order
		feasible_actions = store.get_feasible_actions(orders, customers)

		# Define experience
		experience = Experience(deepcopy(previous_orders), deepcopy(orders), deepcopy(customers), deepcopy(feasible_actions), deepcopy(auxiliary), deepcopy(previous_auxiliary), envt.current_time)

		# Get values associated with each action
		values = neuradp.get_value(deepcopy(experience))

		# Use ILP to select actions
		decisions = store.select_decisions(values, orders, customers, is_training=is_training)

		# Update NN if training
		if is_training:
			if len(experience.previous_orders):
				neuradp.remember(experience)
			loss = neuradp.update(store)
			if loss is not None:
				total_loss.append(loss)

		# Execute decisions
		previous_orders, delayed, served, lost, cost = store.execute_decisions(decisions)
		previous_auxiliary = auxiliary

		total_delayed += delayed
		total_served += served
		total_lost += lost
		total_cost += cost
		envt.current_time += envt.epoch_length

	if is_training:
		envt.num_days_trained += 1

	return [total_served, total_delayed, total_lost, total_cost]

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('-data', '--data', type=str, choices=['Bangalore', 'Chicago', 'Brooklyn', 'Iowa'], default='Brooklyn')
	parser.add_argument('-epoch_length', '--epoch_length', type=int , default=5)
	parser.add_argument('-horizon_length', '--horizon_length', type=int , default=10 * 60)
	parser.add_argument('-dead_period', '--dead_period', type=int , default=2 * 60)
	parser.add_argument('-dt', '--delaytime', type=float, default=120)
	parser.add_argument('-vehicle_cap', '--capacity', type=int, default=1)
	parser.add_argument('-train_days', '--train_days', type=int, default=120)
	parser.add_argument('-test_days', '--test_days', type=int, default=20)
	parser.add_argument('-test_every', '--test_every', type=int, default=5)
	parser.add_argument('-seed', '--seed', type=int , default=1)
	args = parser.parse_args()

	run_iterations = [i for i in range(args.test_every,args.train_days + 1, args.test_every)]
	total_loss = []

	# Initialize necessary class objects
	filename = f"{args.data}_{args.epoch_length}_{args.horizon_length}_{args.dead_period}_{args.seed}"
	generator = pickle.load(open(f'../data/generations/{filename}/data_{filename}.pickle','rb'))
	envt = Environment(args.epoch_length, args.horizon_length, args.dead_period, args.capacity, args.data)
	store = CentralStore(envt, args.delaytime, args.capacity, args.train_days)
	neuradp = MatchingNeurADP(envt, args.train_days)

	# Pre-load testing data
	test_orders = generator.create_test_scenarios(args.test_days, True)
	test_customers = generator.create_test_scenarios(args.test_days, False)
	
	# Myopic results
	results = np.array([run(envt, store, neuradp, test_orders[test_day], test_customers[test_day], generator, False) for test_day in range(args.test_days)])
	results = np.mean(results, axis = 0)
	print(results)

	with open('train_data.txt', 'w') as file:
		file.write(json.dumps(results.tolist()) + '\n')

	# Training
	for train_day in tqdm(range(1, args.train_days + 1)):
		_ = run(envt, store, neuradp, None, None, generator, True)
		if train_day in run_iterations:
			results = np.array([run(envt, store, neuradp, test_orders[test_day], test_customers[test_day], generator, False) for test_day in range(args.test_days)])
			results = np.mean(results, axis = 0)
			print(results)

			with open('train_data.txt', 'a') as file:
				file.write(json.dumps(results.tolist()) + '\n')

			with open('loss_data.txt', 'w') as file:
				file.write(json.dumps(total_loss))

	torch.save(neuradp.model.state_dict(), f'weights_{filename}.pth')


