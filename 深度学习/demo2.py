import numpy as np
# 导入PyTorch 注意GPU的版本
import torch

# NumPy
a = np.arange(9).reshape(3, 3)
print(a)
print(a[0])      # 第一行
print(a[:, 1])   # 第二列
print(a[1:, ::2])

# PyTorch
t = torch.arange(9).reshape(3, 3)
print(t)
print(t[0])
print(t[:, 1])
print(t[1:, ::2])