# README.md

## Q-Learning Grid World Environment

This project implements a **Q-Learning Reinforcement Learning Agent** to solve a **5×5 Grid World Environment** using Python. The agent learns the optimal path from a starting state to a goal state while avoiding obstacles and maximising cumulative rewards.

This implementation was developed for the **COM762: Deep Learning and Its Application** coursework.

---

# Project Features

* 5×5 Grid World Environment
* Q-Learning Algorithm
* Epsilon-Greedy Exploration Strategy
* Q-Table Representation
* Reward-Based Learning
* Obstacles and Special Jump State
* Multiple Learning Rate Experiments
* Policy Visualisation
* State Value Heatmap
* Reward per Episode Graph

---

# Environment Configuration

## Grid Size

* 5 × 5 grid

## Start State

* [2,1]

## Goal State

* [5,5]
* Reward: +10

## Special Jump

* From [2,4] → [4,4]
* Reward: +5

## Obstacles

Example obstacle positions:

* (2,3)
* (3,3)
* (4,2)

## Movement Actions

| Action | Direction |
| ------ | --------- |
| 0      | North     |
| 1      | South     |
| 2      | East      |
| 3      | West      |

## Rewards

| Event        | Reward |
| ------------ | ------ |
| Reach Goal   | +10    |
| Special Jump | +5     |
| Normal Move  | -1     |

---

# Technologies Used

* Python 3
* NumPy
* Matplotlib

---

# Installation

## Step 1: Install Python

Download and install Python 3:

* Python Official Website

## Step 2: Install Required Libraries

Open terminal or command prompt and run:

```bash
pip install numpy matplotlib
```

---

# How to Run the Program

## Step 1

Open the project in **PyCharm** or any Python IDE.

## Step 2

Save the Python code as:

```bash
gridworld_qlearning.py
```

## Step 3

Run the program:

```bash
python gridworld_qlearning.py
```

---

# Training Configuration

| Parameter            | Value         |
| -------------------- | ------------- |
| Episodes             | 100           |
| Discount Factor (γ)  | 0.9           |
| Exploration Rate (ε) | 0.2           |
| Learning Rates (α)   | 1.0, 0.5, 0.1 |

---

# Output Generated

The program produces:

1. Final Q-Table
2. Policy Grid
3. State Value Heatmap
4. Reward per Episode Graph

---

# Example Policy Grid

```text
→ → → ↓ ↓
↑ X → ↓ ↓
↑ X → → ↓
↑ → → → ↓
↑ ↑ ↑ → G
```

Legend:

* `↑` = Move North
* `↓` = Move South
* `→` = Move East
* `←` = Move West
* `X` = Obstacle
* `G` = Goal State

---

# Q-Learning Update Equation

The Q-values are updated using:

Q(s,a) = Q(s,a) + \alpha \left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]

Where:

* α = Learning Rate
* γ = Discount Factor
* r = Reward
* s′ = Next State

---

# Stopping Condition

Training stops early if:

* Average cumulative reward > 10
* Over the last 30 consecutive episodes

---

# File Structure

```text
Project Folder
│
├── gridworld_qlearning.py
├── README.md
└── screenshots/
```

---

# Learning Outcomes

This project demonstrates:

* Reinforcement Learning fundamentals
* Exploration vs Exploitation
* Q-Learning implementation
* Policy optimisation
* Reward-based learning
* Hyperparameter tuning

---

# Future Improvements

Possible future enhancements include:

* SARSA implementation
* Deep Q-Networks (DQN)
* Larger environments
* Dynamic obstacles
* Adaptive epsilon decay
* Multi-agent reinforcement learning
