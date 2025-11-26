import numpy as np
import random
import matplotlib.pyplot as plt

clickpb = np.array([0.10, 0.05, 0.30, 0.25, 0.08,
                    0.15, 0.20, 0.12, 0.18, 0.22])
k = len(clickpb)

n_steps = 1000   # số bước trong 1 run
n_runs  = 200    # số lần lặp để lấy trung bình

def get_reward(action):
    """Trả về 1 nếu user click, 0 nếu không click."""
    return 1 if random.random() < clickpb[action] else 0

# ----- SOFTMAX -----
def softmax(H):
    x = H - np.max(H)     # chống tràn số
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x)

def run_gradient_bandit(alpha, use_baseline, n_steps):
    H = np.zeros(k)       # preference cho từng action
    baseline = 0.0        # R̄_t

    optimal_hist = np.zeros(n_steps)          # 1 nếu lần đó chọn "optimal" (theo reward hiện tại)
    total_reward_per_arm = np.zeros(k)        # tổng reward mỗi arm để tự suy ra optimal

    for t in range(n_steps):
        # 1) tính phân phối chọn action
        pi = softmax(H)

        # 2) chọn action theo pi
        action = np.random.choice(k, p=pi)

        # 3) nhận reward
        r = get_reward(action)
        total_reward_per_arm[action] += r     # cập nhật reward tích lũy của arm này

        # 4) advantage
        if use_baseline:
            baseline += (r - baseline) / (t + 1)   # cập nhật R̄_t
            adv = r - baseline
        else:
            adv = r

        # 5) cập nhật H(a) theo gradient bandit
        for a in range(k):
            if a == action:
                H[a] += alpha * adv * (1 - pi[a])
            else:
                H[a] -= alpha * adv * pi[a]

        # 6) optimal action dựa trên reward tích lũy đến thời điểm hiện tại
        optimal_action = np.argmax(total_reward_per_arm)
        optimal_hist[t] = 1 if action == optimal_action else 0

    return optimal_hist   # mảng 0/1 cho từng bước

# ----- CHẠY NHIỀU LẦN ĐỂ LẤY ĐƯỜNG TRUNG BÌNH % OPTIMAL ACTION -----
def avg_curve(alpha, use_baseline):
    all_runs = np.zeros(n_steps)
    for _ in range(n_runs):
        all_runs += run_gradient_bandit(alpha, use_baseline, n_steps)
    # % chọn action (hiện tại đang được xem là optimal) trung bình
    return (all_runs / n_runs) * 100.0

# ----- TÍNH 4 ĐƯỜNG CURVE -----
curve_wb_01 = avg_curve(alpha=0.1, use_baseline=True)
curve_wb_04 = avg_curve(alpha=0.4, use_baseline=True)
curve_nb_01 = avg_curve(alpha=0.1, use_baseline=False)
curve_nb_04 = avg_curve(alpha=0.4, use_baseline=False)

# ----- VẼ ĐỒ THỊ % "OPTIMAL ACTION" (THEO REWARD TÍCH LŨY) -----
plt.figure(figsize=(8,5))

plt.plot(curve_wb_01, label='α = 0.1  (with baseline)',  linewidth=1)
plt.plot(curve_wb_04, label='α = 0.4  (with baseline)',  linewidth=1)
plt.plot(curve_nb_01, label='α = 0.1  (without baseline)', linewidth=1)
plt.plot(curve_nb_04, label='α = 0.4  (without baseline)', linewidth=1)

plt.xlabel("Steps")
plt.ylabel("% Optimal action (theo reward tích lũy)")
plt.title("Gradient Bandit Algorithms\nWith vs Without Baseline")
plt.legend()
plt.grid(True)
plt.show()
