"""第030节 Dropout 与正则化。运行 python lesson.py。
依赖 Python 3.10+、PyTorch 2.0+。默认 CPU float64，数据在本机生成。
输入为固定激活和带噪 XOR，输出掩码统计、训练与验证指标。
"""
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
dtype = torch.float64

# %% 从掩码到训练与评估模式
def inverted_dropout(x, p, training, generator=None):
    """CPU 教学实现，显式处理 p=0 与 p=1。"""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    if not training or p == 0:
        return x
    if p == 1:
        return x * 0
    keep = torch.rand(x.shape, dtype=x.dtype, device=x.device, generator=generator) >= p
    return x * keep / (1 - p)


fixed = torch.tensor([1.0, 2.0, -3.0, 4.0], dtype=dtype)
samples = inverted_dropout(
    fixed.expand(8192, -1), 0.25, True, torch.Generator().manual_seed(38)
)
sample_mean = samples.mean(dim=0)
drop_fraction = (samples == 0).to(dtype).mean().item()
assert torch.allclose(sample_mean, fixed, rtol=0, atol=0.10)
assert abs(drop_fraction - 0.25) < 0.02
assert torch.equal(inverted_dropout(fixed, 0, True), fixed)
assert torch.equal(inverted_dropout(fixed, 1, True), torch.zeros_like(fixed))
assert torch.equal(inverted_dropout(fixed, 1, False), fixed)

torch.manual_seed(39)
layer = nn.Dropout(0.25)
probe = torch.ones((16, 32), dtype=dtype, requires_grad=True)
layer.train()
masked = layer(probe)
masked.sum().backward()
# sum 的上游梯度是1。被遮住的位置梯度是0，其余为1/(1-p)。
assert torch.equal(probe.grad, masked.detach())
with torch.no_grad():
    first = layer(probe)
    second = layer(probe)
assert not torch.equal(first, second)
layer.eval()
assert torch.equal(layer(probe), probe)
assert layer(probe).requires_grad
print("PyTorch", torch.__version__, "device", fixed.device, "dtype", dtype)
print("mask probe mean", sample_mean.tolist(), "drop fraction", drop_fraction)

# %% 复用上一节的数据机制与初始权重
def make_data(count, seed):
    generator = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand((count, 2), generator=generator, dtype=dtype) - 1
    clean = ((x[:, 0] * x[:, 1]) < 0).long()
    flips = torch.rand(count, generator=generator, dtype=dtype) < 0.2
    return x, clean ^ flips.long()


def make_model(p):
    return nn.Sequential(
        nn.Linear(2, 32, dtype=dtype),
        nn.Tanh(),
        nn.Dropout(p),
        nn.Linear(32, 32, dtype=dtype),
        nn.Tanh(),
        nn.Dropout(p),
        nn.Linear(32, 2, dtype=dtype),
    )


train_x, train_y = make_data(24, 35)
val_x, val_y = make_data(160, 36)
assert not set(map(tuple, train_x.tolist())) & set(map(tuple, val_x.tolist()))
torch.manual_seed(37)
baseline = make_model(0)
regularized = make_model(0.25)
regularized.load_state_dict(baseline.state_dict())
assert sum(p.numel() for p in baseline.parameters()) == 1218
for left, right in zip(baseline.parameters(), regularized.parameters()):
    assert torch.equal(left, right)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    logits = model(x)
    return {
        "ce": F.cross_entropy(logits, y).item(),
        "accuracy": (logits.argmax(dim=1) == y).to(dtype).mean().item(),
    }


assert evaluate(baseline, val_x, val_y) == evaluate(regularized, val_x, val_y)

# %% 固定预算比较两组并记录指标
def train_model(model, steps=400):
    torch.manual_seed(40)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03)
    history = []
    for step in range(steps + 1):
        train_metrics = evaluate(model, train_x, train_y)
        val_metrics = evaluate(model, val_x, val_y)
        history.append({"step": step, "train": train_metrics, "validation": val_metrics})
        if step == steps:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(train_x), train_y)
        loss.backward()
        optimizer.step()
    return history


histories = {
    "p=0": train_model(baseline),
    "p=0.25": train_model(regularized),
}
for name, history in histories.items():
    for step in [0, 50, 100, 200, 400]:
        print(name, history[step])
    best = min(history, key=lambda row: (row["validation"]["ce"], row["step"]))
    print(name, "minimum validation CE", best["validation"]["ce"], "step", best["step"])
print("PASS")
