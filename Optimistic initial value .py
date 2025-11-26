import numpy as np
import random
import matplotlib.pyplot as plt

k = 10            # 10 quảng cáo
n_users = 1000   # 1000 người dùng (1000 bandits)
n_pulls = 10000   # mỗi người dùng xem 1000 lần

# Xác suất click thật cho từng quảng cáo
clickpb = np.array([0.10, 0.05, 0.30, 0.25, 0.08, 0.15, 0.20, 0.12, 0.18, 0.22])

def get_reward(ad_index):
    """Trả về 1 nếu người dùng click, 0 nếu không."""
    return 1 if random.random() < clickpb[ad_index] else 0

epsilon = [0, 0.01, 0.1, 0.2, 1]
colors = ['r', 'g', 'k', 'b', 'y']

plt.figure(figsize=(10,5))

for eps, color in zip(epsilon, colors):
    # Mảng lưu CTR trung bình của 1000 người dùng
    all_rewards = np.zeros((n_users, n_pulls))
    
    for user in range(n_users):
        Q = np.full(k, 5.0)  
        N = np.zeros(k)
        
        for t in range(n_pulls):
            # ε-greedy chọn quảng cáo
            if random.random() < eps:
                a = random.randint(0, k-1)
            else:
                a = np.argmax(Q)
            
            # Reward cho người dùng này
            r = get_reward(a)
            N[a] += 1
            Q[a] += (r - Q[a]) / N[a]
            
            all_rewards[user, t] = r
    
    # Trung bình CTR tích lũy trên tất cả người dùng
    avg_rewards = np.cumsum(np.mean(all_rewards, axis=0)) / (np.arange(n_pulls) + 1)
    plt.plot(avg_rewards, label=f"ε={eps}", color=color)

plt.title("ε-Greedy (1000 người dùng, 10000 quảng cáo)")
plt.xlabel("Lần hiển thị (steps)")
plt.ylabel("CTR trung bình tích lũy")
plt.legend()
plt.show()
