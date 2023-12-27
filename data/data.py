import sys
sys.dont_write_bytecode = True
import argparse
import numpy
import pandas as pd
import matplotlib.pyplot as plt
import ast
import os
import pickle
from Generator import Generator

class Data():
	def __init__(self, initial_vars):
		for key in initial_vars:
			setattr(self, key, initial_vars[key])
		self.travel_data = self.load_travel_data()
		self.coordinate_data = self.load_coordinate_data()
		self.order_location_distribution = self.get_location_distribution_poisson()
		self.customer_location_distribution = self.get_location_distribution_poisson()
		self.order_arrival_distribution = self.create_order_distribution_means(self.order_alpha, self.order_beta, self.order_multiplier, True)
		self.customer_arrival_distribution = self.create_order_distribution_means(self.customer_alpha, self.customer_beta, self.customer_multiplier, False)

	def load_travel_data(self):
		return pd.read_csv(f'datasets/{self.data}/travel_time_20.csv', header=None).values

	def load_coordinate_data(self):
		df = pd.read_csv(f'datasets/{self.data}/coordinates.csv')
		df['coordinates'] = df['coordinates'].apply(lambda s: tuple(float(num) for num in ast.literal_eval(s)))
		return df.coordinates.values

	def get_location_distribution_poisson(self):
		dist = {t : np.poisson(1.0, len(self.travel_data) - 1) for t in range(int(self.horizon_length / self.epoch_length))}
		return {t : probability / numpy.sum(probability) for t, probability in dist.items()}

	def create_order_distribution_means(self, alpha, beta, mult, orders):
		X = int(self.horizon_length / self.epoch_length)
		hist, bin_edges = numpy.histogram(np.beta(alpha, beta, 10000), bins=1000, density=True)
		cum_sum = numpy.cumsum(hist) / hist.sum()
		indices = numpy.linspace(0, 1, X+2)[1:-1]
		y = numpy.array([hist[numpy.searchsorted(bin_edges[:-1], bin_edges[numpy.searchsorted(cum_sum, i)])] for i in indices]) * mult
		if orders:
			y[-int(self.dead_period / self.epoch_length):] = 0
		return y

	def plot_location_distributions(self, time=0):
		def prepare_data(values):
			dictionary = {self.coordinate_data[loc]: prob for loc, prob in enumerate(values)}
			return zip(*[(k[0], k[1], v) for k, v in dictionary.items()])

		def plot_scatter(subplt, x, y, probabilities, title):
			plt.subplot(1, 2, subplt)
			sc = plt.scatter(x[1:], y[1:], c=probabilities[1:], cmap='hot', s=10, marker='o')
			plt.scatter(x[0], y[0], c='blue', marker='x', s=50, label='Store Location')

			cbar = plt.colorbar(sc)
			cbar.set_label('Arrival Probability' if subplt == 2 else '', fontsize=self.fontsize)
			cbar.ax.tick_params(labelsize=self.fontsize)

			plt.gca().set_facecolor('#f2f2f2')
			plt.grid(True, linestyle='--', color='grey', alpha=0.5)

			plt.title(title, fontsize=self.fontsize)
			plt.xticks(fontsize=self.fontsize)
			plt.yticks(fontsize=self.fontsize)
			plt.xlabel('Latitude', fontsize=self.fontsize)
			plt.ylabel('Longitude' if subplt == 1 else '', fontsize=self.fontsize)
			plt.legend(fontsize=self.fontsize)
			return sc

		orders_values = numpy.hstack(([0], self.order_location_distribution[time]))
		customers_values = numpy.hstack(([0], self.customer_location_distribution[time]))
		x_orders, y_orders, order_probabilities = prepare_data(orders_values)
		x_customers, y_customers, customer_probabilities = prepare_data(customers_values)

		plt.figure(figsize=(15, 8))
		plot_scatter(1, x_orders, y_orders, order_probabilities, f'Order Distribution: t={time}')
		plot_scatter(2, x_customers, y_customers, customer_probabilities, f'Customer Distribution: t={time}')
		plt.tight_layout(pad=1.0)
		plt.savefig(f'plots/{self.data}_location_distributions.pdf')
		# plt.show()
		plt.close()
	
	def plot_arrival_distributions(self):
		x = numpy.arange(0, self.horizon_length, self.epoch_length)
		dead = self.horizon_length - self.dead_period
		plt.figure(figsize=(8, 4))
		plt.title('Order and Customer Arrival Distributions')
		plt.axvspan(dead, max(x), color='lightcoral', alpha=0.3)
		plt.plot(x, self.order_arrival_distribution, label='Order Arrivals', linestyle='-')
		plt.plot(x, self.customer_arrival_distribution, color = 'green', label='Customer Arrivals', linestyle='--')
		plt.axvline(x=dead, color='red', linestyle='-.', label='Cut-off Time')
		plt.xticks(fontsize=self.fontsize)
		plt.yticks(fontsize=self.fontsize)
		plt.xlabel('Time (in Minutes)', fontsize=self.fontsize)
		plt.ylabel('Number of Arrivals', fontsize=self.fontsize)
		plt.legend(fontsize=self.fontsize)
		plt.gca().set_facecolor('#f2f2f2')
		plt.grid(True, linestyle='--', color='grey', alpha=0.5)
		plt.tight_layout(pad=1.0)
		plt.savefig(f'plots/arrival_distributions.pdf')
		# plt.show()
		plt.close()

if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('-data', '--data', type=str, choices=['Bangalore', 'Chicago', 'Brooklyn', 'Iowa'], default='Brooklyn')
	parser.add_argument('-epoch_length', '--epoch_length', type=int, default=5)
	parser.add_argument('-horizon_length', '--horizon_length', type=int, default=10 * 60)
	parser.add_argument('-dead_period', '--dead_period', type=int, default=2 * 60)
	parser.add_argument('-order_multiplier', '--order_multiplier', type=int, default=10)
	parser.add_argument('-customer_multiplier', '--customer_multiplier', type=int, default=10)
	parser.add_argument('-order_alpha', '--order_alpha', type=int, default=5)
	parser.add_argument('-customer_alpha', '--customer_alpha', type=int, default=3)
	parser.add_argument('-order_beta', '--order_beta', type=int, default=2)
	parser.add_argument('-customer_beta', '--customer_beta', type=int, default=2)
	parser.add_argument('-plotting', '--plotting', type=int, default=1)
	parser.add_argument('-fontsize', '--fontsize', type=int, default=10)
	parser.add_argument('-seed', '--seed', type=int , default=1)
	args = parser.parse_args()

	np = numpy.random.RandomState(args.seed)
	prep = Data(vars(args))
	filename = f'{args.data}_{args.epoch_length}_{args.horizon_length}_{args.dead_period}_{args.seed}'

	if prep.plotting:
		if not os.path.exists('plots'):
			os.makedirs('plots')
		prep.plot_location_distributions()
		prep.plot_arrival_distributions()

	G = Generator(prep.travel_data, prep.order_location_distribution, prep.customer_location_distribution, prep.order_arrival_distribution, prep.customer_arrival_distribution, args.horizon_length, args.epoch_length, args.seed)

	if not os.path.exists(f'generations/{filename}'):
		os.makedirs(f'generations/{filename}')

	with open(f'generations/{filename}/data_{filename}.pickle', 'wb') as handle:
		pickle.dump(G, handle, protocol=pickle.HIGHEST_PROTOCOL)


		
	 