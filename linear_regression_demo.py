import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Create a simple dataset
x = pd.DataFrame({'x': [1, 2, 3, 4, 5]})
y = pd.DataFrame({'y': [2.1, 4.2, 6.0, 8.1, 10.2]})

# Train the linear regression model
model = LinearRegression()
model.fit(x, y)

# Predict values
pred = model.predict(x)

# Plot results
plt.scatter(x, y, color='red', label='Data Points')
plt.plot(x, pred, color='blue', label='Regression Line')
plt.title("Linear Regression on Mathematical Data")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()
