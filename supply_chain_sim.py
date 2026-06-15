import numpy as np
import random
import matplotlib.pyplot as plt
from collections import defaultdict
from pulp import *

# -----------------------------
# GLOBAL PARAMETERS
# -----------------------------
DAYS = 300
BASE_DEMAND = 100
BASE_CAPACITY = 100
BASE_LEAD_TIME = 30

# -----------------------------
# RL AGENT (Q-LEARNING)
# -----------------------------
actions = ["increase_prod", "decrease_prod", "reroute", "stock_up", "do_nothing"]
Q = defaultdict(float)

def get_Q(state, action):
    return Q[(tuple(state), action)]

def choose_action(state, epsilon=0.1):
    if random.random() < epsilon:
        return random.choice(actions)
    return max(actions, key=lambda a: get_Q(state, a))

def update_Q(state, action, reward, next_state, alpha=0.1, gamma=0.9):
    best_next = max(get_Q(next_state, a) for a in actions)
    Q[(tuple(state), action)] += alpha * (reward + gamma * best_next - get_Q(state, action))

# -----------------------------
# SIMULATION CORE
# -----------------------------
def simulate(event, policy="baseline"):
    inventory = 500
    backlog = 0
    pipeline = []

    history_backlog = []

    for day in range(DAYS):
        # --- Disruption ---
        if day < event["duration"]:
            capacity = BASE_CAPACITY * event["capacity"]
            demand = np.random.poisson(BASE_DEMAND * event["demand_multiplier"])
            lead_time = int(np.random.normal(event["lead_time"], 10))
            risk = event["risk"]
        else:
            capacity = BASE_CAPACITY
            demand = np.random.poisson(BASE_DEMAND)
            lead_time = BASE_LEAD_TIME
            risk = 0.1

        # random shock
        if random.random() < risk:
            capacity *= random.uniform(0.5, 0.8)

        state = [int(inventory/50), int(backlog/50), int(demand/50)]

        # ---------------- POLICY ----------------
        if policy == "rl":
            action = choose_action(state)

        elif policy == "heuristic":
            if backlog > 200:
                action = "increase_prod"
            elif inventory < 100:
                action = "stock_up"
            else:
                action = "do_nothing"

        elif policy == "optimization":
            model = LpProblem("SupplyChain", LpMinimize)
            prod = LpVariable('prod', 0, 200)
            inv = LpVariable('inv', 0, 1000)

            model += prod + inv
            model += prod <= capacity
            model += inv >= demand

            model.solve()

            capacity = prod.value()
            action = "optimized"

        else:
            action = "do_nothing"

        # ---------------- APPLY ACTION ----------------
        if action == "increase_prod":
            capacity *= 1.3
        elif action == "decrease_prod":
            capacity *= 0.8
        elif action == "reroute":
            lead_time = max(1, int(lead_time * 0.7))
        elif action == "stock_up":
            inventory += 100

        # ---------------- PRODUCTION ----------------
        produced = capacity
        arrival_day = day + max(1, lead_time)
        pipeline.append((arrival_day, produced))

        # receive goods
        arrivals = [p for p in pipeline if p[0] == day]
        for a in arrivals:
            inventory += a[1]
        pipeline = [p for p in pipeline if p[0] > day]

        # demand fulfillment
        total_demand = demand + backlog

        if inventory >= total_demand:
            inventory -= total_demand
            backlog = 0
        else:
            backlog = total_demand - inventory
            inventory = 0

        # reward
        reward = -backlog * 2 - inventory * 0.5

        next_state = [int(inventory/50), int(backlog/50), int(demand/50)]

        if policy == "rl":
            update_Q(state, action, reward, next_state)

        history_backlog.append(backlog)

    # ---------------- CALCULATE RECOVERY ----------------
    # Recovery = first day backlog drops below 10
    recovery = next((day for day, b in enumerate(history_backlog) if b < 10), None)
    return history_backlog, recovery

# -----------------------------
# DEFINE EVENTS
# -----------------------------
events = {
    "COVID": {
        "capacity": 0.6,
        "demand_multiplier": 1.8,
        "lead_time": 120,
        "risk": 0.7,
        "duration": 200
    },
    "SUEZ": {
        "capacity": 0.8,
        "demand_multiplier": 1.5,
        "lead_time": 60,
        "risk": 0.5,
        "duration": 50
    }
}

# -----------------------------
# TRAIN RL AGENT
# -----------------------------
for _ in range(50):
    simulate(events["COVID"], "rl")

# -----------------------------
# RUN SIMULATIONS & PLOT
# -----------------------------
for event_name, event in events.items():
    baseline, baseline_rec = simulate(event, "baseline")
    heuristic, heuristic_rec = simulate(event, "heuristic")
    rl, rl_rec = simulate(event, "rl")
    opt, opt_rec = simulate(event, "optimization")

    # Print metrics
    print(f"--- {event_name} SCENARIO ---")
    print(f"Baseline: Avg={np.mean(baseline):.2f}, Max={np.max(baseline):.2f}, Recovery={baseline_rec}")
    print(f"Heuristic: Avg={np.mean(heuristic):.2f}, Max={np.max(heuristic):.2f}, Recovery={heuristic_rec}")
    print(f"RL: Avg={np.mean(rl):.2f}, Max={np.max(rl):.2f}, Recovery={rl_rec}")
    print(f"Optimization: Avg={np.mean(opt):.2f}, Max={np.max(opt):.2f}, Recovery={opt_rec}")

    # Plot
    plt.figure()
    plt.plot(baseline, label="Baseline")
    plt.plot(heuristic, label="Heuristic")
    plt.plot(rl, label="RL Agent")
    plt.plot(opt, label="Optimization")
    plt.legend()
    plt.title(f"Backlog Comparison - {event_name}")
    plt.xlabel("Days")
    plt.ylabel("Backlog")
    plt.savefig(f"{event_name}_backlog.png")  # Save figure
    plt.show()