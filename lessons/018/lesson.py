"""第018节：L2正则化与普通SGD权重衰减。自编CPU小实验。
依赖torch>=2.0；运行python lessons/018/lesson.py。CPU float64，无下载。
种子42/43/44/45控制特征/噪声/划分/共同初始权重。
180条20维样本：12训练/40验证/128测试；4个系数，每个1500次小型全批次更新。
输出一步等价、预测误差与范数表、验证选型和选中模型测试误差，最后PASS。
"""
# 手算L2梯度，并与SGD权重衰减核对
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")

def data_loss(pred, target):
    assert pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 1
    return (pred-target).square().mean()/2

small_X = torch.eye(2, dtype=dtype)
small_y = torch.tensor([[1.], [0.]], dtype=dtype)
w = torch.tensor([[1.], [-2.]], dtype=dtype, requires_grad=True)
b = torch.tensor(0.5, dtype=dtype, requires_grad=True)
lam, lr = 0.2, 0.1
net = nn.Linear(2, 1, dtype=dtype)
with torch.no_grad():
    net.weight.copy_(w.T)
    net.bias.copy_(b.reshape(1))
opt = torch.optim.SGD([
    {"params": [net.weight], "weight_decay": lam},
    {"params": [net.bias], "weight_decay": 0.0}
], lr=lr, momentum=0)
# 路径A：显式L2损失；路径B：纯数据损失+优化器weight_decay，不可双加。
objective = data_loss(small_X@w+b, small_y) + lam*w.square().sum()/2
objective.backward()
assert torch.allclose(w.grad, torch.tensor([[0.45], [-1.15]], dtype=dtype))
assert abs(b.grad.item()+0.5)<1e-12
opt.zero_grad(set_to_none=True)
data_loss(net(small_X), small_y).backward()
with torch.no_grad():
    w -= lr*w.grad
    b -= lr*b.grad
opt.step()
assert torch.allclose(w, net.weight.T) and torch.allclose(b.reshape(1), net.bias)
assert torch.allclose(w, torch.tensor([[0.955], [-1.885]], dtype=dtype))
assert abs(b.item()-0.55)<1e-12
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("one-step weight", w.detach().reshape(-1).tolist(), "bias", b.item())
print("explicit L2 equals plain SGD weight_decay; bias decay disabled")


# 固定小样本高维任务与所有候选的起点
X = torch.randn((180, 20), generator=torch.Generator().manual_seed(42), dtype=dtype)
true_w = torch.full((20, 1), 0.1, dtype=dtype)
y = X@true_w + 0.5 + 0.1*torch.randn((180, 1), generator=torch.Generator().manual_seed(43), dtype=dtype)
perm = torch.randperm(180, generator=torch.Generator().manual_seed(44))
tr, va, te = perm[:12], perm[12:52], perm[52:]
sets = [set(i.tolist()) for i in (tr, va, te)]
assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
assert sorted(tr.tolist()+va.tolist()+te.tolist())==list(range(180))
initial_w = 0.5*torch.randn((20, 1), generator=torch.Generator().manual_seed(45), dtype=dtype)
candidates = [0.0, 0.1, 1.0, 10.0]
steps, learning_rate = 1500, 0.03
print("train/validation/test sizes", len(tr), len(va), len(te), "features", X.shape[1])


# 只衰减权重，比较纯预测误差与范数
def fit(weight_decay):
    model = nn.Linear(20, 1, dtype=dtype)
    with torch.no_grad():
        model.weight.copy_(initial_w.T)
        model.bias.zero_()
    optimizer = torch.optim.SGD([
        {"params": [model.weight], "weight_decay": weight_decay},
        {"params": [model.bias], "weight_decay": 0.0}
    ], lr=learning_rate, momentum=0)
    # 固定训练集全批次梯度下降，每个候选同样1500次更新。
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = data_loss(model(X[tr]), y[tr])
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train = data_loss(model(X[tr]), y[tr]).item()
        val = data_loss(model(X[va]), y[va]).item()
        norm = model.weight.norm().item()
        penalty = weight_decay*model.weight.square().sum().item()/2
    assert torch.isfinite(model.weight).all() and torch.isfinite(model.bias).all()
    return model, dict(lam=weight_decay, train=train, val=val,
                       weight_norm=norm, penalty=penalty, train_objective=train+penalty)

models, rows = {}, []
for coefficient in candidates:
    model, row = fit(coefficient)
    models[coefficient] = model
    rows.append(row)
    print(f"lambda={coefficient:g} train_data={row['train']:.6f} "
          f"validation_data={row['val']:.6f} weight_norm={row['weight_norm']:.6f} "
          f"train_objective={row['train_objective']:.6f}")


# 验证选系数，定型后仅测选中模型
selected = min(rows, key=lambda row: (row["val"], row["lam"]))
chosen_lambda = selected["lam"]
chosen_model = models[chosen_lambda]
# 不把训练惩罚项加到验证/测试指标里，不用测试集选lambda。
with torch.no_grad():
    test_loss = data_loss(chosen_model(X[te]), y[te]).item()
assert chosen_lambda in candidates
print("selected by validation lambda", chosen_lambda)
print(f"selected-model test half MSE={test_loss:.6f}")
print("regularization strength is a validation-selected hyperparameter, not a guarantee")
print("PASS")
