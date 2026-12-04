"""Hands-on: train a neural network to drive the vehicles, and watch it.

    .venv/bin/python hands_on.py

The script does four things:
  1. it builds the model with the settings below;
  2. it collects situations, and finds out for each which move is best, by
     simulating every move many times (Deep Controlled Learning);
  3. it trains a neural network to pick that best move (a graph network,
     with one node per cell of the grid);
  4. it compares the network with the simple rule "drive to the nearest
     order", and writes one episode of each to watch in the browser.

Change the settings and run it again. Lower cost is better.
"""
import dynaplex as dp

from featurizer_graph import GridGraphFeaturizer
from mdp import ActionEncoding, MyopicPolicy, VehicleRoutingMDP
from visualize import AgentPolicy, write_episode

# ---- the problem: change these to make it your own ------------------------
GRID_SIZE = 10            # the grid is GRID_SIZE x GRID_SIZE cells
N_VEHICLES = 5            # number of vehicles
CAPACITY = 5              # units a vehicle carries before it returns to the depot
ORDER_PROBABILITY = 0.5   # chance that a unit of demand arrives in a period
HOLDING_COST = 1.0        # cost per waiting unit per period
DEPOT_ROW = 0             # where the depot is: row and column, counted from 0,
DEPOT_COL = 0             # so (0, 0) is the top left corner

# ---- how much work to put into learning ------------------------------------
# With these numbers the script takes 6 to 7 minutes on a fast laptop. With
# much less, the network does not learn to beat the simple rule.
N_STATES = 10000          # situations to learn from
ROLLOUTS = 500            # simulations per possible move in each situation
EPOCHS = 200              # passes of the network over the situations

mdp = VehicleRoutingMDP(
    grid_size=GRID_SIZE, n_vehicles=N_VEHICLES, capacity=CAPACITY,
    order_probability=ORDER_PROBABILITY, holding_cost=HOLDING_COST,
    depot_row=DEPOT_ROW, depot_col=DEPOT_COL,
    action_encoding=ActionEncoding.CELL)
nearest_order = MyopicPolicy(mdp)

# steps 2 and 3: collect and train
dcl = dp.DCL(mdp, nearest_order, n=N_STATES, m=ROLLOUTS, h=100, seed=0, torch_threads=1)
dcl.collect_gen0()
network = dcl.train_policy(
    features=GridGraphFeaturizer,
    network=dp.Net("networks.gin_factory", d_model=64, n_layers=6),
    train=dict(epochs=EPOCHS, patience=60, lr=1e-3))

# step 4: compare on the same 256 episodes, and write one episode of each
comparer = dp.PolicyComparer(
    mdp, number_of_trajectories=256, warmup_time=100, horizon=500, seed=42)
print()
print(comparer.compare(
    {"nearest order": nearest_order, "network": network},
    benchmark="nearest order"))
print()
write_episode(mdp, nearest_order, "nearest order", out="episode_nearest_order.html")
write_episode(mdp, AgentPolicy(mdp, network), "trained network", out="episode_network.html")
