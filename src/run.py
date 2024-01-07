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

def run(envt, store, neuradp, set_orders, set_customers, generator, is_training):
	envt.current_time = envt.start_epoch
	epochs = int((envt.stop_epoch - envt.start_epoch) / envt.epoch_length)
	global_order_id, global_customer_id = 0, 0
	previous_orders = []
	set_orders, set_customers = deepcopy(set_orders), deepcopy(set_customers)
	total_delayed, total_served, total_lost = 0, 0, 0

	for decision_epoch in tqdm(range(epochs)):

		# Get new batch of orders and customers
		new_orders = generator.get_orders(decision_epoch) if is_training else set_orders[decision_epoch]
		customers = generator.get_customers(decision_epoch) if is_training else set_customers[decision_epoch]

		# Assign information to incoming orders and customers
		global_order_id, global_customer_id = store.add_information(new_orders, customers, global_order_id, global_customer_id)

		# Combine previous orders with new orders
		orders = previous_orders + new_orders

		# print(f'Number of New Orders: {len(new_orders)}')
		# print(f'Number of Orders in Queue: {len(orders)}')
		# print(f'Number of Customers: {len(customers)}')

		# Get feasible actions for each order
		order_feasible_actions, customer_feasible_actions, feasible_actions = store.get_feasible_actions(orders, customers)

		# for cust, acts in customer_feasible_actions.items():
		# 	print(f'Customer {cust} has {len(acts)} feasible actions')
		# print(customer_feasible_actions)

		# Define experience
		experience = Experience(deepcopy(orders), deepcopy(customers), deepcopy(order_feasible_actions), deepcopy(customer_feasible_actions), deepcopy(feasible_actions), envt.current_time)

		# Get values associated with each action
		values = neuradp.get_value(experience)

		# Use ILP to select actions
		decisions = store.select_decisions(experience.order_feasible_actions, experience.customer_feasible_actions, experience.feasible_actions, values, is_training=is_training)

		# Execute decisions
		previous_orders, delayed, served, lost = store.execute_decisions(decisions)

		total_delayed += delayed
		total_served += served
		total_lost += lost

		envt.current_time += envt.epoch_length

		# print(f'Number of Orders Served: {served}')
		# print(f'Number of Orders Delayed: {delayed}')
		# print(f'Number of Orders Lost: {lost}')

	print('Orders Seen', global_order_id)
	print('Total Served:', total_served)
	print('Total Delayed', total_delayed)
	print('Total Lost', total_lost)
		# print('====')
	exit()

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('-data', '--data', type=str, choices=['Bangalore', 'Chicago', 'Brooklyn', 'Iowa'], default='Brooklyn')
	parser.add_argument('-epoch_length', '--epoch_length', type=int , default=5)
	parser.add_argument('-horizon_length', '--horizon_length', type=int , default=10 * 60)
	parser.add_argument('-dead_period', '--dead_period', type=int , default=2 * 60)
	parser.add_argument('-dt', '--delaytime', type=float, default=120)
	parser.add_argument('-vehicle_cap', '--capacity', type=int, default=2)
	parser.add_argument('-train_days', '--train_days', type=int, default=60)
	parser.add_argument('-test_days', '--test_days', type=int, default=20)
	parser.add_argument('-test_every', '--test_every', type=int, default=5)
	parser.add_argument('-seed', '--seed', type=int , default=1)
	args = parser.parse_args()

	# Initialize necessary class objects
	filename = f"{args.data}_{args.epoch_length}_{args.horizon_length}_{args.dead_period}_{args.seed}"
	generator = pickle.load(open(f'../data/generations/{filename}/data_{filename}.pickle','rb'))
	envt = Environment(args.epoch_length, args.horizon_length, args.dead_period, args.capacity, args.data)
	store = CentralStore(envt, args.delaytime, args.capacity)
	neuradp = MatchingNeurADP(envt)

	# Pre-load testing data
	test_orders = generator.create_test_scenarios(args.test_days, True)
	test_customers = generator.create_test_scenarios(args.test_days, False)
	
	# Myopic results
	for day in range(args.test_days):
		results = run(envt, store, neuradp, test_orders[day], test_customers[day], generator, False)

