import numpy as np
import random
import matplotlib.pyplot as plt

# ==============================
# GRID WORLD SETUP
# ==============================

GRID_SIZE = 5
START_STATE = (1, 0)   # [2,1] in 0-index
GOAL_STATE = (4, 4)    # [5,5]

# Obstacles
OBSTACLES = [(1, 2), (2, 2), (3, 1)]

# Special jump
JUMP_FROM = (1, 3)
JUMP_TO = (3, 3)

# Actions: N, S, E, W
ACTIONS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, 1),
    3: (0, -1)
}

ACTION_SYMBOLS = ['↑', '↓', '→', '←']

# Rewards
STEP_REWARD = -1
GOAL_REWARD = 10
JUMP_REWARD = 5

# ==============================
# ENVIRONMENT FUNCTIONS
# ==============================

def is_valid(state):
    x, y = state
    if x < 0 or x >= GRID_SIZE or y < 0 or y >= GRID_SIZE:
        return False
    if state in OBSTACLES:
        return False
    return True

def step(state, action):
    # Special jump
    if state == JUMP_FROM:
        return JUMP_TO, JUMP_REWARD

    dx, dy = ACTIONS[action]
    next_state = (state[0] + dx, state[1] + dy)

    if not is_valid(next_state):
        next_state = state

    if next_state == GOAL_STATE:
        return next_state, GOAL_REWARD

    return next_state, STEP_REWARD

# ==============================
# EPSILON-GREEDY POLICY
# ==============================

def choose_action(state, Q, epsilon):
    if random.uniform(0, 1) < epsilon:
        return random.choice(list(ACTIONS.keys()))
    return np.argmax(Q[state[0], state[1]])

# ==============================
# Q-LEARNING TRAIN FUNCTION
# ==============================

def train_q_learning(alpha, gamma=0.9, epsilon=0.2, episodes=100):
    Q = np.zeros((GRID_SIZE, GRID_SIZE, 4))
    rewards_per_episode = []

    for episode in range(episodes):
        state = START_STATE
        total_reward = 0

        while True:
            action = choose_action(state, Q, epsilon)
            next_state, reward = step(state, action)

            best_next = np.max(Q[next_state[0], next_state[1]])

            # Q-learning update
            Q[state[0], state[1], action] += alpha * (
                reward + gamma * best_next - Q[state[0], state[1], action]
            )

            state = next_state
            total_reward += reward

            if state == GOAL_STATE:
                break

        rewards_per_episode.append(total_reward)

        # Early stopping condition
        if len(rewards_per_episode) > 30:
            avg_reward = np.mean(rewards_per_episode[-30:])
            if avg_reward > 10:
                print(f"Alpha {alpha}: Early stop at episode {episode}")
                break

    return Q, rewards_per_episode

# ==============================
# RUN EXPERIMENTS (TASK C)
# ==============================

alphas = [1.0, 0.5, 0.1]
results = {}

for alpha in alphas:
    print(f"\nTraining with alpha = {alpha}")
    Q, rewards = train_q_learning(alpha)
    results[alpha] = (Q, rewards)

# ==============================
# VISUALIZATION FUNCTIONS
# ==============================

def plot_rewards(results):
    for alpha, (_, rewards) in results.items():
        plt.plot(rewards, label=f'alpha={alpha}')
    plt.title("Rewards per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.legend()
    plt.show()

def show_policy(Q):
    grid = np.full((GRID_SIZE, GRID_SIZE), ' ')

    for i in range(GRID_SIZE):
        for j in range(GRID_SIZE):
            if (i, j) == GOAL_STATE:
                grid[i, j] = 'G'
            elif (i, j) in OBSTACLES:
                grid[i, j] = 'X'
            else:
                best_action = np.argmax(Q[i, j])
                grid[i, j] = ACTION_SYMBOLS[best_action]

    print("\nPolicy Grid:")
    for row in grid:
        print(' '.join(row))

def show_value_heatmap(Q):
    values = np.max(Q, axis=2)
    plt.imshow(values, cmap='cool')
    plt.colorbar()
    plt.title("State Value Heatmap")
    plt.show()

# ==============================
# DISPLAY RESULTS (TASK F)
# ==============================

# Plot reward comparison
plot_rewards(results)

# Show policy and values for best alpha (1.0)
best_Q = results[1.0][0]

print("\nFinal Q-Table (alpha=1.0):")
print(best_Q)

show_policy(best_Q)
show_value_heatmap(best_Q)