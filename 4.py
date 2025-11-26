import numpy as np
import random
import matplotlib.pyplot as plt

# =========================
#   GLOBAL SETTINGS
# =========================
k = 10           # số arms
n_steps = 1000   # số bước
n_bandit = 500   # số môi trường song song (tăng lên cho mượt hơn)

np.random.seed(0)
random.seed(0)

def generate_bandits(n_bandit, k):
    """
    Tạo 10-armed bandit chuẩn:
    q_true ~ N(0,1), reward ~ N(q_true, 1)
    """
    q_true = np.random.normal(0, 1, (n_bandit, k))
    opt_actions = np.argmax(q_true, axis=1)
    return q_true, opt_actions

q_true, opt_actions = generate_bandits(n_bandit, k)

# =========================
#   HELPER
# =========================
def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

# =========================
#   ALGORITHMS
# =========================

def run_eps_greedy(q_true, eps):
    nb, k = q_true.shape
    Q = np.zeros((nb, k))
    N = np.zeros((nb, k))
    total_reward = 0.0

    for t in range(n_steps):
        for b in range(nb):
            # chọn action
            if random.random() < eps:
                a = random.randrange(k)
            else:
                a = int(np.argmax(Q[b]))

            # sinh reward
            r = np.random.normal(q_true[b, a], 1)
            total_reward += r

            # update sample-average
            N[b, a] += 1
            Q[b, a] += (r - Q[b, a]) / N[b, a]

    return total_reward / (nb * n_steps)

def run_gradient_bandit(q_true, alpha):
    """
    Gradient bandit with baseline (average reward per bandit)
    """
    nb, k = q_true.shape
    H = np.zeros((nb, k))       # preferences
    baseline = np.zeros(nb)     # average reward
    total_reward = 0.0

    for t in range(1, n_steps + 1):
        for b in range(nb):
            pi = softmax(H[b])
            a = np.random.choice(k, p=pi)

            r = np.random.normal(q_true[b, a], 1)
            total_reward += r

            # update baseline
            baseline[b] += (r - baseline[b]) / t

            one_hot = np.zeros(k)
            one_hot[a] = 1
            # gradient ascent update
            H[b] += alpha * (r - baseline[b]) * (one_hot - pi)

    return total_reward / (nb * n_steps)

def run_ucb(q_true, c):
    nb, k = q_true.shape
    Q = np.zeros((nb, k))
    N = np.zeros((nb, k))
    total_reward = 0.0

    # init: kéo mỗi arm 1 lần
    t = 0
    for a in range(k):
        for b in range(nb):
            r = np.random.normal(q_true[b, a], 1)
            total_reward += r
            N[b, a] += 1
            Q[b, a] += (r - Q[b, a]) / N[b, a]
        t += 1

    # UCB từ bước k trở đi
    for t in range(k, n_steps):
        for b in range(nb):
            ucb_values = Q[b] + c * np.sqrt(np.log(t + 1) / (N[b] + 1e-9))
            a = int(np.argmax(ucb_values))

            r = np.random.normal(q_true[b, a], 1)
            total_reward += r

            N[b, a] += 1
            Q[b, a] += (r - Q[b, a]) / N[b, a]

    return total_reward / (nb * n_steps)

def run_greedy_optimistic(q_true, Q0, alpha=0.1):
    """
    Greedy (epsilon=0) với optimistic initialization Q0
    """
    nb, k = q_true.shape
    Q = np.ones((nb, k)) * Q0
    total_reward = 0.0

    for t in range(n_steps):
        for b in range(nb):
            a = int(np.argmax(Q[b]))
            r = np.random.normal(q_true[b, a], 1)
            total_reward += r
            # constant step-size
            Q[b, a] += alpha * (r - Q[b, a])

    return total_reward / (nb * n_steps)

# =========================
#   PARAMETER GRIDS
# =========================

eps_list   = [1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1]
alpha_list = [1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1]
c_list     = [1/16, 1/8, 1/4, 1/2, 1, 2, 4]
Q0_list    = [0.0, 1.0, 2.0, 4.0]   # optimistic initial values

# =========================
#   RUN EXPERIMENTS
# =========================

avg_eps = []
for eps in eps_list:
    print(f"Running epsilon-greedy, eps={eps}")
    avg_eps.append(run_eps_greedy(q_true, eps))

avg_alpha = []
for a in alpha_list:
    print(f"Running gradient bandit, alpha={a}")
    avg_alpha.append(run_gradient_bandit(q_true, a))

avg_ucb = []
for c in c_list:
    print(f"Running UCB, c={c}")
    avg_ucb.append(run_ucb(q_true, c))

avg_Q0 = []
for q0 in Q0_list:
    print(f"Running optimistic greedy, Q0={q0}")
    avg_Q0.append(run_greedy_optimistic(q_true, q0))

# =========================
#   PLOT LIKE THE BOOK
# =========================

plt.figure(figsize=(9,5))

# vẽ từng đường
plt.plot(eps_list,   avg_eps,   'r-', label='ε-greedy (ε)')
plt.plot(alpha_list, avg_alpha, 'g-', label='gradient bandit (α)')
plt.plot(c_list,     avg_ucb,   'b-', label='UCB (c)')
plt.plot(Q0_list,    avg_Q0,    'k-', label='greedy optimistic (Q₀, α=0.1)')

plt.xscale('log', base=2)
plt.xlabel('parameter value (log scale)')
plt.ylabel('Average reward over first 1000 steps')
plt.title('Comparison of Bandit Algorithms')
plt.legend()
plt.grid(True, which='bo')
