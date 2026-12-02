"""第016节：从零SGD更新与nn.Linear+SGD等价核对。自编CPU实验。
依赖torch>=2.0；运行python lessons/016/lesson.py。
CPU float64，64条两维数据；特征42、噪声43、划分44、批次45种子。
48训练/16验证，批大小13（尾批9），学习率0.1，60轮240步；无外部数据。
输出检查点损失、参数、最小二乘参考差距及实现差异，最后PASS。
"""
# 固定数据、划分和每轮批次顺序
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
true_w = torch.tensor([[2.], [-3.4]], dtype=dtype)
true_b = 4.2
X = torch.randn((64, 2), generator=torch.Generator().manual_seed(42), dtype=dtype)
noise = 0.01 * torch.randn((64, 1), generator=torch.Generator().manual_seed(43), dtype=dtype)
y = X @ true_w + true_b + noise
split = torch.randperm(64, generator=torch.Generator().manual_seed(44))
train_ids, val_ids = split[:48], split[48:]
assert not set(train_ids.tolist()) & set(val_ids.tolist())
assert sorted(train_ids.tolist()+val_ids.tolist()) == list(range(64))
epochs, batch_size, lr = 60, 13, 0.1
order_generator = torch.Generator().manual_seed(45)
# 预先生成同一份ID计划，让两条实现严格使用相同的每一步数据。
schedule = []
for _ in range(epochs):
    order = train_ids[torch.randperm(len(train_ids), generator=order_generator)]
    schedule.append(list(order.split(batch_size)))
assert [len(ids) for ids in schedule[0]] == [13, 13, 13, 9]
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("train/val", len(train_ids), len(val_ids), "batch sizes", [len(i) for i in schedule[0]])


# 从零参数与nn.Linear对齐模型和损失
def predict(features, weights, bias):
    return features @ weights + bias

def half_mse(pred, target):
    assert pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 1
    return (pred - target).square().mean() / 2

w = torch.zeros((2, 1), dtype=dtype, requires_grad=True)
b = torch.zeros((), dtype=dtype, requires_grad=True)
net = nn.Linear(2, 1, dtype=dtype, device=device)
with torch.no_grad():
    net.weight.copy_(w.T)
    net.bias.copy_(b.reshape(1))
optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0, weight_decay=0)
mse = nn.MSELoss(reduction="mean")
assert net.weight.shape == (1, 2) and net.bias.shape == (1,)
assert torch.allclose(predict(X, w, b), net(X))

def evaluate(ids):
    with torch.no_grad():
        a = half_mse(predict(X[ids], w, b), y[ids]).item()
        c = (mse(net(X[ids]), y[ids]) / 2).item()
    assert abs(a-c) < 1e-10
    return a

initial_train = evaluate(train_ids)
history = [dict(epoch=0, train=initial_train, val=evaluate(val_ids))]
print("weight shapes scratch/Linear", tuple(w.shape), tuple(net.weight.shape))
print(f"epoch=0 train={initial_train:.9f} val={history[0]['val']:.9f}")


# 手动更新与优化器逐步核对
updates = 0
max_parameter_difference = 0.0
for epoch, batches in enumerate(schedule, start=1):
    net.train()
    for ids in batches:
        xb, yb = X[ids], y[ids]
        # loss已取mean，梯度包含批大小归一化，不再除以13或len(ids)。
        w.grad = None
        b.grad = None
        optimizer.zero_grad(set_to_none=True)
        scratch_loss = half_mse(predict(xb, w, b), yb)
        concise_loss = mse(net(xb), yb) / 2
        scratch_loss.backward()
        concise_loss.backward()
        assert torch.allclose(w.grad, net.weight.grad.T, atol=1e-10, rtol=1e-10)
        assert torch.allclose(b.grad.reshape(1), net.bias.grad, atol=1e-10, rtol=1e-10)
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        optimizer.step()
        with torch.no_grad():
            difference = max((w-net.weight.T).abs().max().item(),
                             (b-net.bias[0]).abs().item())
        max_parameter_difference = max(max_parameter_difference, difference)
        assert difference < 1e-10
        updates += 1
    # 用本轮结束后的固定参数重新评估全组，不平均更新中的批次loss。
    row = dict(epoch=epoch, train=evaluate(train_ids), val=evaluate(val_ids))
    history.append(row)
    if epoch in [1, 5, 10, 30, 60]:
        print(f"epoch={epoch} train={row['train']:.9f} val={row['val']:.9f}")
assert updates == epochs * 4 == 240
assert w.is_leaf and b.is_leaf


# 用训练集最小二乘参考检查接近程度
with torch.no_grad():
    # 增广一列常数1，同时求权重和偏置；只使用训练集。
    A = torch.cat([X[train_ids], torch.ones((len(train_ids), 1), dtype=dtype)], dim=1)
    assert torch.linalg.matrix_rank(A).item() == 3
    beta = torch.linalg.lstsq(A, y[train_ids]).solution
    least_squares_loss = half_mse(A @ beta, y[train_ids]).item()
    optimality_gap = history[-1]["train"] - least_squares_loss
    residual = predict(X[train_ids], w, b) - y[train_ids]
    full_gw = X[train_ids].T @ residual / len(train_ids)
    full_gb = residual.mean()
    gradient_norm = (full_gw.square().sum() + full_gb.square()).sqrt().item()
assert history[-1]["train"] < initial_train
assert -1e-10 <= optimality_gap < 1e-4
assert torch.isfinite(w).all() and torch.isfinite(b)
print("updates", updates, "maximum parameter difference", max_parameter_difference)
print("learned w", w.detach().reshape(-1).tolist(), "b", b.item())
print("true w", true_w.reshape(-1).tolist(), "b", true_b)
print(f"least-squares train loss {least_squares_loss:.9f} gap {optimality_gap:.3e}")
print("full training gradient norm", gradient_norm)
print("PASS")
