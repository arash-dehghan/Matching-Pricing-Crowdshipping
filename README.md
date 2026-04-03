# Matching and Pricing for Crowdshipping

This repository contains the code for a Neural Approximate Dynamic Programming (NeurADP) approach to jointly optimizing **order-to-driver matching** and **dynamic pricing** in crowdshipping systems.

The system learns to match incoming delivery orders with available crowdshippers and set compensation multipliers to maximize acceptance probability while minimizing total operational cost. Decisions are made sequentially over a finite time horizon, with neural networks approximating the downstream value of current actions.

## Method

The approach combines two neural networks with an Integer Linear Program (ILP):

- **Matching Network** -- Estimates the future value of holding or assigning each order, given its destination, deadline, and remaining time. These value estimates feed into the ILP objective.
- **Pricing Network** -- Selects a compensation multiplier (0.8x to 1.2x of base rate) for each order-customer pair. During training, actions are sampled via a Boltzmann distribution; during evaluation, the greedy action is selected.
- **ILP Solver** -- Given feasibility constraints (vehicle capacity, deadline feasibility, detour limits), the ILP selects the cost-minimizing matching and pricing decisions at each epoch.

Both networks are trained using Approximate Dynamic Programming with prioritized experience replay and soft target network updates.

## Project Structure

```
src/
    run.py              # Main training and evaluation loop
    NeurADP.py          # Neural network models and training logic
    CentralStore.py     # Environment, feasibility checks, ILP solver, decision execution
    Customer.py         # Customer (crowdshipper) representation
    Order.py            # Delivery order representation
    Generator.py        # Synthetic order and customer arrival generation
    ReplayBuffer.py     # Prioritized experience replay buffer
    MatchingExperience.py   # Experience tuples for matching network
    PricingExperience.py    # Experience tuples for pricing network
data/
    Customer.py         # Customer data class
    Order.py            # Order data class
    Generator.py        # Data generation utilities
    data.py             # City data loading (travel time matrices)
```

## Requirements

- Python 3.8+
- IBM CPLEX (for solving the ILP)
- Dependencies listed in `requirements.txt`

Install Python dependencies:

```bash
pip install -r requirements.txt
```

CPLEX must be installed separately. See the [IBM CPLEX documentation](https://www.ibm.com/products/ilog-cplex-optimization-studio) for installation instructions.

## Usage

Run training and evaluation from the `src/` directory:

```bash
python run.py \
  -data Brooklyn \
  -epoch_length 5 \
  -horizon_length 780 \
  -dead_period 120 \
  -delaytime 90 \
  -capacity 1 \
  -delay_cost 0.0 \
  -not_serving_cost 8.0 \
  -comp_per_order_cost 5.0 \
  -deviation_multiplier_cost 0.1 \
  -train_days 500 \
  -test_days 50 \
  -test_every 50 \
  -seed 1
```

### Key Arguments

| Argument | Description | Default |
|---|---|---|
| `-data` | City dataset (Bangalore, Chicago, Brooklyn, Iowa) | -- |
| `-epoch_length` | Decision interval in minutes | 5 |
| `-horizon_length` | Total simulation horizon in minutes | 780 |
| `-dead_period` | Maximum delay before an order is lost (minutes) | 120 |
| `-capacity` | Maximum orders per crowdshipper | 1 |
| `-delay_cost` | Per-minute delay penalty | 0.0 |
| `-not_serving_cost` | Penalty for unserved orders | 8.0 |
| `-comp_per_order_cost` | Base compensation per order | 5.0 |
| `-deviation_multiplier_cost` | Cost multiplier for route deviation | 0.1 |
| `-train_days` | Number of training episodes | 500 |
| `-test_days` | Number of test episodes per evaluation | 50 |
| `-test_every` | Evaluate every N training episodes | 50 |
| `-seed` | Random seed | 1 |

### Output

Training produces:
- Matching network weights: `matching_weights_<config>.pth`
- Pricing network weights: `pricing_weights_<config>.pth`
- Training and test metrics logged to text files
