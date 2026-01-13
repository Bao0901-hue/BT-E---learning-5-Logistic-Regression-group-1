import numpy as np

# ================== DATA ==================
X = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# ================== INITIALIZE ==================
np.random.seed(0)          # để lần chạy nào cũng ra giống nhau
w = np.random.rand()
b = np.random.rand()

lr = 0.001
n_iter = 10

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ================== TRAIN ==================
for i in range(n_iter):
    z = w * X + b
    y_hat = sigmoid(z)

    dw = np.mean((y_hat - y) * X)
    db = np.mean(y_hat - y)

    w -= lr * dw
    b -= lr * db

# ================== PREDICT ==================
x_test = 2.8
prob = sigmoid(w * x_test + b)
y_pred = 1 if prob >= 0.5 else 0

# ================== PRINT RESULT ==================
print("Sau huấn luyện:")
print("w =", w)
print("b =", b)
print("Xác suất đậu khi học 2.8 giờ =", prob)
print("Kết luận:", "ĐẬU" if y_pred == 1 else "RỚT")