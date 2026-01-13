import numpy as np
from sklearn.linear_model import LogisticRegression

# Data
X = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Model
model = LogisticRegression()
model.fit(X, y)

# Predict
x_test = np.array([[2.8]])
prob = model.predict_proba(x_test)[0, 1]
pred = model.predict(x_test)[0]

# Print result
print("Xác suất đậu (sklearn) =", prob)
print("Kết luận:", "ĐẬU" if pred == 1 else "RỚT")