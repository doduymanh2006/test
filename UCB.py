import numpy as np
import random
import matplotlib.pyplot as plt

clickpb = np.array([0.20, 0.30, 0.15, 0.35, 0.05, 0.10, 0.18, 0.12, 0.25, 0.22])
k = len(clickpb)
n_bandit = 200
n_pulls = 1000

def get_reward(a):
    return 1 if random.random() < clickpb[a] else 0

c_list = [0.1, 2, 5]
colors = ['r', 'g', 'k']

fig = plt.figure().add_subplot(111)

for c, color in zip(c_list, colors):

    avg_rewards = np.zeros(n_pulls)

    for _ in range(n_bandit):

        Q = np.zeros(k)
        N = np.ones(k)

        total_reward = 0

        for t in range(1, n_pulls+1):

            # --- UCB1 ---
            ucb = Q + c * np.sqrt(np.log(t) / N)
            a = np.argmax(ucb)

            # Lấy reward
            r = get_reward(a)

            # Cập nhật
            N[a] += 1
            Q[a] += (r - Q[a]) / N[a]

            total_reward += r
            avg_rewards[t-1] += total_reward / t

    avg_rewards /= n_bandit
    fig.plot(avg_rewards, color=color, label=f"c={c}")

plt.legend()
plt.show()
