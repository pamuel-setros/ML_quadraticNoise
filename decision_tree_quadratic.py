import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor

# Generate noisy quadratic data
np.random.seed(42)
X = np.linspace(-5, 5, 200).reshape(-1, 1)
y_true = 2 * X.squeeze() ** 2 + 3 * X.squeeze() + 5
y = y_true + np.random.normal(0, 4, size=X.shape[0])

# Fit a decision tree regressor
reg = DecisionTreeRegressor(max_depth=4)
reg.fit(X, y)
y_pred = reg.predict(X)

# Plotting
plt.figure(figsize=(10, 6))
plt.scatter(X, y, color='blue', label='Noisy Data', alpha=0.5)
plt.plot(X, y_true, color='green', label='True Quadratic', linewidth=2)
plt.plot(X, y_pred, color='red', label='Decision Tree Prediction', linewidth=2)
plt.xlim(-5, 5)
plt.ylim(-2, 15)
plt.xlabel('X')
plt.ylabel('y')
plt.title('Decision Tree on Noisy Quadratic Data')
plt.legend()
plt.grid(True)
plt.show()
