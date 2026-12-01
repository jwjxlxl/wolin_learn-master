# NumPy
import numpy as np
import torch
import time

# a = np.arange(6).reshape(2, 3)
# print(a)
# print(a.reshape(3, 2))
# print(a.T)
#
# # PyTorch
# t = torch.arange(6).reshape(2, 3)
# print(t.reshape(3, 2))
# print(t.T)

# start = time.time()
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # t = torch.rand(10000, 10000).to(device)
# t = torch.rand(10000, 10000)
# print(t.ndim)
# print(time.time() - start)

x = torch.tensor(2.0, requires_grad=True)
y = x**2 + 3*x + 1
y.backward()
print(x.grad)  # dy/dx = 2x+3 = 7