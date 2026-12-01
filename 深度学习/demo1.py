import numpy as np
# 导入PyTorch 注意GPU的版本
import torch

a = np.random.rand(2, 3)
t = torch.rand(2, 3)

print(a.shape, t.shape)     # (2,3), torch.Size([2,3])
print(a.ndim, t.ndim)       # 维度数
print(a.size, t.numel())    # 元素总数
print(a.dtype, t.dtype)     # 数据类型