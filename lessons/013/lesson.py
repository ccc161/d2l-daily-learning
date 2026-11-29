"""第013节：手算一次梯度下降与Module/DataModule/Trainer分工。
依赖torch>=2.0；运行python lessons/013/lesson.py。CPU float64，种子42。
全部输入内置，仅两条确定数据、一次更新；无下载和外部服务。
输出梯度、手动更新、过大学习率反例和类组织后的同值更新，最后PASS。
"""
# 手算梯度，再核对自动微分
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
X = torch.tensor([[1.], [2.]], dtype=dtype, device=device)
y = torch.tensor([[2.], [4.]], dtype=dtype, device=device)
w = torch.zeros((1, 1), dtype=dtype, device=device, requires_grad=True)
b = torch.zeros((), dtype=dtype, device=device, requires_grad=True)

def half_mse(pred, target):
    assert pred.shape == target.shape, "先核对逐样本配对形状"
    return (pred - target).square().mean() / 2

before = half_mse(X @ w + b, y)
before.backward()
r = (X @ w + b - y).detach()
assert torch.allclose(w.grad, X.T @ r / len(X))
assert torch.allclose(b.grad, r.mean())
assert before.item() == 5.0
assert w.grad.item() == -5.0 and b.grad.item() == -3.0
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("before loss", before.item(), "grad w", w.grad.item(), "grad b", b.grad.item())


# 在no_grad中只更新一次
lr = 0.1
# 原地更新保留叶张量身份；不把参数更新加入下一次的计算图。
with torch.no_grad():
    w -= lr * w.grad
    b -= lr * b.grad
    after = half_mse(X @ w + b, y).item()
assert w.is_leaf and b.is_leaf and w.requires_grad and b.requires_grad
assert abs(w.item() - 0.5) < 1e-12
assert abs(b.item() - 0.3) < 1e-12
assert abs(after - 2.1825) < 1e-12
print("manual update w", w.item(), "b", round(b.item(), 9), "after loss", after)
# 更新不会自动清空grad。此处手动清空，避免下次反向传播累积旧值。
w.grad = None
b.grad = None
assert w.grad is None and b.grad is None
# 学习率过大反例：仍从相同零参数起步，不能接着上一步比较。
with torch.no_grad():
    large_lr_loss = half_mse(X * 5.0 + 3.0, y).item()
assert large_lr_loss == 29.25
print("same initial point, lr=1 loss", large_lr_loss)


# 把模型、数据与一步执行器分开
class Module(nn.Module):
    """本课自编最小模型；不是D2L或Lightning的完整Module。"""
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros((1, 1), dtype=dtype, device=device))
        self.b = nn.Parameter(torch.zeros((), dtype=dtype, device=device))

    def forward(self, features):
        return features @ self.w + self.b

    def training_step(self, batch):
        features, target = batch
        return half_mse(self(features), target)

    def configure_optimizers(self, learning_rate):
        return torch.optim.SGD(self.parameters(), lr=learning_rate)

class DataModule:
    """本课只返回一个全批次，不实现下载、验证集或多进程加载。"""
    def __init__(self, features, target):
        assert features.shape[0] == target.shape[0]
        self.features = features
        self.target = target

    def train_dataloader(self):
        return [(self.features, self.target)]

class Trainer:
    """只演示一个batch的一步；不实现完整多轮训练。"""
    def __init__(self, model, learning_rate):
        self.model = model
        self.optimizer = model.configure_optimizers(learning_rate)

    def step(self, batch):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.model.training_step(batch)
        loss.backward()
        self.optimizer.step()
        with torch.no_grad():
            new_loss = self.model.training_step(batch)
        return loss.item(), new_loss.item()


# 从同一起点比较两种实现
model = Module()
data = DataModule(X, y)
trainer = Trainer(model, learning_rate=0.1)
batch = next(iter(data.train_dataloader()))
old_loss, new_loss = trainer.step(batch)
assert list(dict(model.named_parameters())) == ["w", "b"]
assert old_loss == 5.0
assert abs(new_loss - after) < 1e-12
assert torch.allclose(model.w, w) and torch.allclose(model.b, b)
print("class update w", model.w.item(), "b", round(model.b.item(), 9))
print("class losses", old_loss, "->", new_loss)
print("registered parameter shapes", {name: tuple(p.shape) for name, p in model.named_parameters()})
print("PASS")
