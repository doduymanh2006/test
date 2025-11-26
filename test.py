import numpy as np
import matplotlib.pyplot as plt
import random

# --------------------------
#  Gradient Bandit Algorithm
# --------------------------

k = 10                   # số hành động (10 ads)
n_bandit = 2000          # số môi trường song song để giảm nhiễu
n_steps = 1000           # số bước
alphas = [0.1, 0.4]      # learning rates

true_values = np.array([0.20, 0.30, 0.15, 0.35, 0.05, 
                        0.10, 0.18, 0.12, 0.25, 0.22])

optimal_action = np.argmax(true_values)

def get_reward(a):
    return 1 if random.random() < true_values[a] else 0

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

# =============================
#      Running Experiment
# =============================
results = {}  # lưu % optimal action theo từng setting

for alpha in alphas:
    # With baseline
    pe_baseline = np.zeros(n_steps)
    # Without baseline
    pe_no_base = np.zeros(n_steps)

    for bandit in range(n_bandit):
        H_base = np.zeros(k)
        H_no = np.zeros(k)

        avg_reward = 0  # baseline = average reward

        for t in range(n_steps):

            # ---------- WITH BASELINE ----------
            pi = softmax(H_base)
            a = np.random.choice(k, p=pi)
            r = get_reward(a)
            if a == optimal_action:
                pe_baseline[t] += 1

            avg_reward += (r - avg_reward) / (t+1)  # update baseline

            for i in range(k):
                if i == a:
                    H_base[i] += alpha * (r - avg_reward) * (1 - pi[i])
                else:
                    H_base[i] -= alpha * (r - avg_reward) * pi[i]

            # ---------- WITHOUT BASELINE ----------
            pi2 = softmax(H_no)
            a2 = np.random.choice(k, p=pi2)
            r2 = get_reward(a2)
            if a2 == optimal_action:
                pe_no_base[t] += 1

            for i in range(k):
                if i == a2:
                    H_no[i] += alpha * (r2 - 0) * (1 - pi2[i])
                else:
                    H_no[i] -= alpha * (r2 - 0) * pi2[i]

    # Normalize (% optimal)
    pe_baseline = (pe_baseline / n_bandit) * 100
    pe_no_base = (pe_no_base / n_bandit) * 100

    results[(alpha, True)] = pe_baseline
    results[(alpha, False)] = pe_no_base


# =============================
#      SMOOTHING FUNCTION
# =============================
def smooth_curve(x, w=10):
    return np.convolve(x, np.ones(w)/w, mode='valid')


# =============================
#            PLOT
# =============================
plt.figure(figsize=(10,5))
window = 10  # smoothing window

for alpha in alphas:
    # with baseline
    smooth_with = smooth_curve(results[(alpha, True)], window)
    plt.plot(smooth_with, label=f"a = {alpha} (with baseline)")

    # without baseline
    smooth_without = smooth_curve(results[(alpha, False)], window)
    plt.plot(smooth_without, label=f"a = {alpha} (without baseline)")

plt.title("Gradient Bandit Algorithms\nWith vs Without Baseline (Smoothed)")
plt.xlabel("Steps")
plt.ylabel("% Optimal action")
plt.legend()
plt.grid(True)
plt.show()
