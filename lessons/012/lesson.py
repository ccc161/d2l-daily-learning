"""第012节：基础复习、线性模型与平方损失。自编CPU小实验。
依赖torch>=2.0；运行python lessons/012/lesson.py。
全部数据内置，CPU float64，种子42；不下载、不训练。
输出复习结果、预测、损失、广播反例与梯度核对，最后PASS。
"""
# 复习：轴、方差与自动微分
import torch

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
a = torch.arange(6, dtype=dtype, device=device).reshape(2, 3)
assert a.sum(dim=1, keepdim=True).shape == (2, 1)
assert torch.allclose(a.sum(dim=1), torch.tensor([3., 12.], dtype=dtype))
assert torch.var(torch.tensor([1., 2., 3.], dtype=dtype), correction=0).item() == 2/3
u = torch.tensor([1., 2.], dtype=dtype, requires_grad=True)
(u ** 2).sum().backward()
assert torch.allclose(u.grad, 2 * u.detach())
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("review row sums", a.sum(dim=1, keepdim=True).tolist())
print("review gradient", u.grad.tolist())


# 批量线性模型与逐样本损失
# 每行一个样本，每列一个特征。w与y均采用列向量约定。
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=dtype, device=device)
w = torch.tensor([[2.], [-1.]], dtype=dtype, device=device, requires_grad=True)
b = torch.tensor(0.5, dtype=dtype, device=device, requires_grad=True)
y = torch.tensor([[3.], [0.], [2.]], dtype=dtype, device=device)
pred = X @ w + b
assert X.shape == (3, 2) and w.shape == (2, 1)
assert pred.shape == y.shape == (3, 1)
residual = pred - y
per_example = residual.square() / 2
loss = per_example.mean()
loop_pred = torch.stack([(X[i] * w[:, 0]).sum() + b for i in range(len(X))]).reshape(-1, 1)
assert torch.allclose(pred, loop_pred)
assert torch.allclose(pred, torch.tensor([[2.5], [-0.5], [1.5]], dtype=dtype))
assert abs(loss.item() - 0.125) < 1e-12
mse = torch.nn.functional.mse_loss(pred, y)
assert torch.allclose(loss, mse / 2)
print("predictions", pred.detach().tolist())
print("residuals", residual.detach().tolist())
print("per-example half squared loss", per_example.detach().tolist())
print("mean half squared loss", loss.item(), "MSE", mse.item())


# 故意复现广播错误，再修复
# 故意的反例：此操作合法，却把每个预测与每个标签都配对了。
y_flat = y.reshape(-1)
wrong_residual = pred - y_flat
wrong_loss = wrong_residual.square().mean() / 2
assert wrong_residual.shape == (3, 3)
fixed_y = y_flat.reshape(-1, 1)
assert pred.shape == fixed_y.shape
fixed_loss = (pred - fixed_y).square().mean() / 2
assert torch.allclose(fixed_loss, loss)
assert not torch.allclose(wrong_loss, loss)
print("wrong residual shape", tuple(wrong_residual.shape))
print("wrong loss", round(wrong_loss.item(), 9), "fixed loss", fixed_loss.item())


# 用解析公式核对梯度，不提前训练
# L = sum_i (pred_i-y_i)^2 / (2*n)。此处只核对梯度，不更新参数。
loss.backward()
manual_w_grad = X.T @ residual.detach() / len(X)
manual_b_grad = residual.detach().mean()
assert torch.allclose(w.grad, manual_w_grad)
assert torch.allclose(b.grad, manual_b_grad)
assert torch.allclose(w.grad, torch.full((2, 1), -1/3, dtype=dtype))
assert abs(b.grad.item() + 0.5) < 1e-12
print("w gradient", w.grad.tolist(), "b gradient", b.grad.item())
print("PASS")
