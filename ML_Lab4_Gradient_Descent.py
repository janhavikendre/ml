# ML Lab Assignment: Gradient Descent
# Janhavi Kendre | PEC2026106 | ML Lab (24PCMEC103L)
# Paste into one Colab/Jupyter cell (or one cell per section) and run.

from IPython.display import display


# ===== 1. Import libraries =====
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# ===== 2. Load the dataset (Google ML Crash Course) =====
X = np.array([3.5, 3.69, 3.44, 3.43, 4.34, 4.42, 2.37])   # weight (1000s of lbs)
y = np.array([18, 15, 18, 16, 15, 14, 24], dtype=float)   # miles per gallon
m = len(X)

print("Number of examples:", m)
for xi, yi in zip(X, y):
    print(f"Weight = {xi} -> MPG = {yi}")

plt.scatter(X, y, color="tab:blue")
plt.xlabel("Car weight (1000s of lbs)")
plt.ylabel("Miles per gallon")
plt.title("Fuel efficiency dataset")
plt.grid(True)
plt.show()


# ===== 3. Define the cost (loss) function =====
def compute_cost(X, y, w, b):
    y_pred = w * X + b
    cost = (1 / len(X)) * np.sum((y_pred - y) ** 2)   # MSE
    return cost

print("Cost when w = 0 and b = 0:", round(compute_cost(X, y, 0, 0), 2))


# ===== 4. Gradient descent algorithm (Batch gradient descent) =====
def gradient_descent(X, y, learning_rate, iterations, print_every=None):
    w, b = 0.0, 0.0                  # Step 1: initialize
    m = len(X)
    cost_history = []
    path = []                        # store (w, b, cost) for 3D plot

    for i in range(iterations):
        y_pred = w * X + b                           # Step 2: predict
        cost = compute_cost(X, y, w, b)              # Step 3: loss
        cost_history.append(cost)
        path.append((w, b, cost))

        dw = (2 / m) * np.sum((y_pred - y) * X)      # Step 4: gradients
        db = (2 / m) * np.sum(y_pred - y)

        w = w - learning_rate * dw                   # Step 5: update
        b = b - learning_rate * db

        if print_every and i % print_every == 0:
            print(f"Iteration {i:5d}: w = {w:8.4f}, b = {b:8.4f}, Cost = {cost:.4f}")

    return w, b, cost_history, path


# ===== 4.1 Check against the Google example (first 6 iterations, learning rate = 0.01) =====
_, _, _, first_steps = gradient_descent(X, y, learning_rate=0.01, iterations=6)
print(f"{'Iteration':>9} | {'Weight':>7} | {'Bias':>5} | {'Loss (MSE)':>10}")
for i, (w_i, b_i, c_i) in enumerate(first_steps, start=1):
    print(f"{i:>9} | {w_i:7.2f} | {b_i:5.2f} | {c_i:10.2f}")


# ===== 4.2 Run gradient descent until it converges =====
learning_rate = 0.01
iterations = 20000

w, b, cost_history, path = gradient_descent(X, y, learning_rate, iterations, print_every=2000)

print(f"\nFinal Parameters:\nw = {w:.4f}, b = {b:.4f}")
print(f"Final cost (MSE) = {cost_history[-1]:.4f}")

# Compare with the exact best answer (closed-form least squares)
w_exact, b_exact = np.polyfit(X, y, 1)
print(f"Exact best-fit line: w = {w_exact:.4f}, b = {b_exact:.4f}")


# ===== 5. Results and graphs =====
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# (a) Loss curve
axes[0].plot(cost_history, color="tab:red")
axes[0].set_xscale("log")
axes[0].set_xlabel("Iteration (log scale)")
axes[0].set_ylabel("Cost (MSE)")
axes[0].set_title("Loss curve")
axes[0].grid(True)

# (b) Fitted line
x_line = np.linspace(X.min() - 0.2, X.max() + 0.2, 100)
axes[1].scatter(X, y, color="tab:blue", label="Actual data")
axes[1].plot(x_line, w * x_line + b, color="tab:red", label=f"y = {w:.2f}x + {b:.2f}")
axes[1].set_xlabel("Car weight (1000s of lbs)")
axes[1].set_ylabel("Miles per gallon")
axes[1].set_title("Fitted regression line")
axes[1].legend()
axes[1].grid(True)
plt.tight_layout()
plt.show()

# Predict for a new car
new_weight = 3.0
print(f"Predicted MPG for a {new_weight*1000:.0f} lb car: {w * new_weight + b:.2f}")


# ===== 5.1 3D loss surface with the gradient descent path =====
W_grid, B_grid = np.meshgrid(np.linspace(-10, 5, 80), np.linspace(-5, 45, 80))
Cost_grid = np.array([[compute_cost(X, y, wi, bi) for wi, bi in zip(wr, br)]
                      for wr, br in zip(W_grid, B_grid)])

path_arr = np.array(path)
idx = np.unique(np.geomspace(1, len(path_arr), 60).astype(int) - 1)   # sample points along the path

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(W_grid, B_grid, Cost_grid, cmap="viridis", alpha=0.6)
ax.plot(path_arr[idx, 0], path_arr[idx, 1], path_arr[idx, 2], "r.-", markersize=6, label="GD path")
ax.set_xlabel("Weight (w)")
ax.set_ylabel("Bias (b)")
ax.set_zlabel("Cost (MSE)")
ax.set_title("Loss surface and gradient descent path")
ax.legend()
plt.show()


# ===== 6. Effect of learning rate =====
plt.figure(figsize=(8, 4.5))
for lr in [0.001, 0.01, 0.05]:
    _, _, hist, _ = gradient_descent(X, y, lr, 3000)
    plt.plot(hist, label=f"learning rate = {lr}")
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Cost (MSE, log scale)")
plt.title("Bigger learning rate -> faster convergence (if not too big)")
plt.legend()
plt.grid(True)
plt.show()

_, _, hist_big, _ = gradient_descent(X, y, 0.1, 10)
print("With learning rate 0.1 the cost blows up:", [round(float(c), 1) for c in hist_big[:6]])


# ===== 7. Types of gradient descent: Batch vs Stochastic vs Mini-batch =====
def gd_variants(X, y, learning_rate, epochs, batch_size, seed=0):
    # batch_size = len(X) -> Batch GD, 1 -> Stochastic GD, in between -> Mini-batch GD
    rng = np.random.default_rng(seed)
    w, b = 0.0, 0.0
    m = len(X)
    cost_history = []
    for epoch in range(epochs):
        order = rng.permutation(m)                     # shuffle each epoch
        for start in range(0, m, batch_size):
            batch = order[start:start + batch_size]
            Xb, yb = X[batch], y[batch]
            err = (w * Xb + b) - yb
            dw = (2 / len(Xb)) * np.sum(err * Xb)
            db = (2 / len(Xb)) * np.sum(err)
            w -= learning_rate * dw
            b -= learning_rate * db
            cost_history.append(compute_cost(X, y, w, b))   # cost on full data after each update
    return w, b, cost_history

epochs = 3000
results = {
    "Batch GD (all 7)": gd_variants(X, y, 0.01, epochs, batch_size=len(X)),
    "Mini-batch GD (size 3)": gd_variants(X, y, 0.01, epochs, batch_size=3),
    "Stochastic GD (size 1)": gd_variants(X, y, 0.01, epochs, batch_size=1),
}

plt.figure(figsize=(9, 4.5))
for name, (w_v, b_v, hist) in results.items():
    plt.plot(hist, label=name, linewidth=1)
    print(f"{name:24s} -> w = {w_v:7.3f}, b = {b_v:7.3f}, final cost = {hist[-1]:.3f}, updates = {len(hist)}")
plt.yscale("log")
plt.xlabel("Number of parameter updates")
plt.ylabel("Cost (MSE, log scale)")
plt.title("Batch vs Mini-batch vs Stochastic gradient descent")
plt.legend()
plt.grid(True)
plt.show()


# ===== 8. Reference code from class: quadratic model $\hat{y} = w_1 x^2 + w_2 x + b$ =====
np.random.seed(42)
Xq = np.linspace(-5, 5, 50)
yq = Xq**2 + 3 + np.random.normal(0, 2, Xq.shape)

def compute_cost_q(X, y, w1, w2, b):
    y_pred = w1 * (X**2) + w2 * X + b
    return (1 / (2 * len(X))) * np.sum((y_pred - y) ** 2)

def gradient_descent_q(X, y, learning_rate, iterations):
    w1, w2, b = 0, 0, 0
    path = []          # store (w1, b, cost) for 3D plotting
    for i in range(iterations):
        y_pred = w1 * (X**2) + w2 * X + b
        dw1 = (1 / len(X)) * np.sum((y_pred - y) * (X**2))
        dw2 = (1 / len(X)) * np.sum((y_pred - y) * X)
        db  = (1 / len(X)) * np.sum(y_pred - y)
        w1 -= learning_rate * dw1
        w2 -= learning_rate * dw2
        b  -= learning_rate * db
        cost = compute_cost_q(X, y, w1, w2, b)
        path.append((w1, b, cost))
        if i % 1000 == 0:
            print(f"Iteration {i}: Cost = {cost:.4f}")
    return w1, w2, b, path

learning_rate_q = 0.005
iterations_q = 5000
w1, w2, bq, path_q = gradient_descent_q(Xq, yq, learning_rate_q, iterations_q)
print(f"\nFinal Parameters:\nw1 = {w1:.4f}, w2 = {w2:.4f}, b = {bq:.4f}")
print("(True values used to make the data: w1 = 1, w2 = 0, b = 3)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(Xq, yq, s=15, label="Data")
xs = np.linspace(-5, 5, 200)
axes[0].plot(xs, w1 * xs**2 + w2 * xs + bq, "r", label="Fitted curve")
axes[0].set_title("Quadratic fit using gradient descent")
axes[0].legend(); axes[0].grid(True)
axes[1].plot([p[2] for p in path_q], color="tab:red")
axes[1].set_xscale("log")
axes[1].set_title("Loss curve (quadratic model)")
axes[1].set_xlabel("Iteration (log scale)"); axes[1].set_ylabel("Cost")
axes[1].grid(True)
plt.tight_layout()
plt.show()
