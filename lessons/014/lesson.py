"""第014节：训练循环数据流与带噪声回归数据。自编最小CPU实验。
依赖torch>=2.0；运行python lessons/014/lesson.py。
CPU float64；特征种子42、噪声种子43，8条两维数据，3轮各一次全批次更新。
全部数据内存生成，无下载或外部服务。输出数据核对、噪声观察与训练轨迹，最后PASS。
"""
# 固定数据生成机制：信号加噪声
import torch
from torch import nn

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
true_w = torch.tensor([[2.], [-3.4]], dtype=dtype, device=device)
true_b = 4.2

def make_data(n=8, sigma=0.1, seed=42):
    assert n > 0 and sigma >= 0
    # 分开管理特征与噪声随机流；每次调用重建Generator以便同环境复现。
    gx = torch.Generator(device="cpu").manual_seed(seed)
    ge = torch.Generator(device="cpu").manual_seed(seed + 1)
    X = torch.randn((n, 2), generator=gx, dtype=dtype, device=device)
    clean = X @ true_w + true_b
    noise = sigma * torch.randn((n, 1), generator=ge, dtype=dtype, device=device)
    y = clean + noise
    assert X.shape == (n, 2) and y.shape == clean.shape == noise.shape == (n, 1)
    return X, y, clean, noise

X, y, clean, noise = make_data()
repeat = make_data()
assert all(torch.equal(a, b) for a, b in zip((X, y, clean, noise), repeat))
assert torch.allclose(y - clean, noise)
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("shapes", tuple(X.shape), tuple(y.shape))
print("first feature", X[0].tolist())
print("first clean/noise/label", clean[0].item(), noise[0].item(), y[0].item())
print("noise sample mean/std0", noise.mean().item(), noise.std(correction=0).item())


# 只改变噪声规模，保持特征与抽样基底
X0, y0, clean0, noise0 = make_data(sigma=0.0)
X2, y2, clean2, noise2 = make_data(sigma=0.2)
assert torch.equal(X, X0) and torch.equal(X, X2)
assert torch.equal(y0, clean0) and torch.count_nonzero(noise0).item() == 0
assert torch.allclose(noise2, 2 * noise)
assert torch.allclose(y2 - clean2, 2 * (y - clean))
# 真参数预测无噪声信号，对观测标签仍有噪声残差。
true_parameter_loss = ((clean - y) ** 2).mean() / 2
assert torch.allclose(true_parameter_loss, noise.square().mean() / 2)
print("true parameter half MSE", true_parameter_loss.item())
print("same draws, doubled sigma: noise scaling verified")


# 三类衔接与可追踪的训练循环
class DataModule:
    def __init__(self, features, target):
        self.X = features
        self.y = target

    def train_dataloader(self):
        # 本节每轮只给一个全批次；下一节再拆小批量和训练/验证集。
        return [(self.X, self.y)]

class Module(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros((2, 1), dtype=dtype, device=device))
        self.b = nn.Parameter(torch.zeros((), dtype=dtype, device=device))

    def forward(self, features):
        return features @ self.w + self.b

    def training_step(self, batch):
        features, target = batch
        pred = self(features)
        assert pred.shape == target.shape
        return (pred - target).square().mean() / 2

class Trainer:
    def __init__(self, lr=0.05, max_epochs=3):
        self.lr = lr
        self.max_epochs = max_epochs
        self.trace = []

    def fit(self, model, data):
        self.trace = []
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        for epoch in range(1, self.max_epochs + 1):
            model.train()
            # 每轮重新取得可迭代批次；数据已在循环外生成，不重新抽标签。
            for batch_idx, batch in enumerate(data.train_dataloader(), start=1):
                features, target = batch
                optimizer.zero_grad(set_to_none=True)
                loss = model.training_step(batch)
                loss.backward()
                grad_norm = sum(p.grad.square().sum() for p in model.parameters()).sqrt().item()
                optimizer.step()
                with torch.no_grad():
                    after = model.training_step(batch).item()
                row = dict(epoch=epoch, batch=batch_idx, n=len(features),
                           x_shape=tuple(features.shape), y_shape=tuple(target.shape),
                           before=loss.item(), grad_norm=grad_norm, after=after)
                self.trace.append(row)
                print(f"epoch={epoch} batch={batch_idx} n={len(features)} "
                      f"X={tuple(features.shape)} y={tuple(target.shape)} "
                      f"before={loss.item():.6f} grad_norm={grad_norm:.6f} after={after:.6f}")
        return self.trace


# 运行并核对epoch、更新次数与数据不变
data = DataModule(X, y)
model = Module()
trainer = Trainer(lr=0.05, max_epochs=3)
saved_X, saved_y = X.clone(), y.clone()
trace = trainer.fit(model, data)
assert len(trace) == 3
assert [row["epoch"] for row in trace] == [1, 2, 3]
assert all(row["batch"] == 1 and row["n"] == 8 for row in trace)
assert torch.equal(X, saved_X) and torch.equal(y, saved_y)
assert torch.isfinite(model.w).all() and torch.isfinite(model.b)
print("updates", len(trace), "epochs", trainer.max_epochs)
print("learned w", model.w.detach().reshape(-1).tolist(), "b", model.b.item())
print("true w", true_w.reshape(-1).tolist(), "b", true_b)
print("PASS")
