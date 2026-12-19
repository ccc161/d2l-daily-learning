"""第033节：共享层与参数冻结。依赖本机 PyTorch 2.x。

运行 python lesson.py，或传 --device cuda / --device mps。
输入为种子固定的两组 6×3 合成张量。输出为形状、参数与更新检查。
"""

# %% 导入与设备选择
import argparse

import torch
from torch import nn


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("本机 CUDA 不可用，请运行 python lesson.py --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("本机 MPS 不可用，请运行 python lesson.py --device cpu")
    return torch.device(name)


# %% 自定义双分支前向
class TwinRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 4)
        self.shared = nn.Linear(4, 4)
        self.activation = nn.LeakyReLU(0.1)
        self.head = nn.Linear(4, 1)

    def encode(self, x):
        hidden = self.activation(self.stem(x))
        return self.activation(self.shared(hidden))

    def forward(self, left, right):
        # 两次调用同一个 encode，复用同一对线性层。
        left_features = self.encode(left)
        right_features = self.encode(right)
        features = (left_features + right_features) / 2
        return self.head(features)


# %% 验证共享梯度
def check_shared_gradient(device):
    # 两条路径共用一项权重，初值为 1。输出求和，梯度为 2 + 3。
    layer = nn.Linear(1, 1, bias=False).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        layer.weight.fill_(1)
    left = torch.tensor([[2.0]], device=device, dtype=torch.float32)
    right = torch.tensor([[3.0]], device=device, dtype=torch.float32)
    (layer(left) + layer(right)).sum().backward()
    torch.testing.assert_close(layer.weight.grad, torch.full_like(layer.weight, 5))
    print(f"共享标量权重的梯度: {layer.weight.grad.item():.1f}")


# %% 检查参数并比较训练步
def run_demo(device_name="cpu"):
    device = choose_device(device_name)
    torch.manual_seed(33)
    model = TwinRegressor().to(device=device, dtype=torch.float32)

    # 从 CPU 生成合成数据，便于在不同设备复用同一输入。
    generator = torch.Generator().manual_seed(33)
    left, right = [
        torch.randn(6, 3, generator=generator, dtype=torch.float32).to(device)
        for _ in range(2)
    ]
    print(f"设备: {device}")
    modules = dict(model.named_parameters())
    assert list(modules) == [
        "stem.weight", "stem.bias", "shared.weight", "shared.bias",
        "head.weight", "head.bias",
    ]
    for name, parameter in modules.items():
        print(f"{name:14} {str(tuple(parameter.shape)):8} trainable={parameter.requires_grad}")
    count = sum(p.numel() for p in model.parameters())
    assert count == 41
    print(f"独立参数元素: {count}")

    with torch.no_grad():
        initial = model(left, right)
        assert initial.shape == (6, 1)
        torch.testing.assert_close(initial, model(right, left))
        # 固定人工目标，让第一次训练步的预测残差为 -1。
        target = initial + 1
    print(f"输入 {tuple(left.shape)} + {tuple(right.shape)} → 输出 {tuple(initial.shape)}")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = nn.MSELoss()
    optimizer.zero_grad(set_to_none=True)
    loss_fn(model(left, right), target).backward()
    assert model.shared.weight.grad is not None
    before_warmup = model.shared.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(model.shared.weight, before_warmup)

    # 已训练过的参数可能有旧梯度。先清空，再冻结和反传。
    optimizer.zero_grad(set_to_none=True)
    model.shared.requires_grad_(False)
    frozen_before = [p.detach().clone() for p in model.shared.parameters()]
    head_before = model.head.bias.detach().clone()
    prediction = model(left, right)
    loss = loss_fn(prediction, target)
    loss.backward()

    assert all(p.grad is None for p in model.shared.parameters())
    stem_gradient = model.stem.weight.grad
    assert stem_gradient is not None and stem_gradient.abs().sum().item() > 0
    assert model.head.bias.grad is not None
    optimizer.step()
    assert all(torch.equal(p, before) for p, before in zip(model.shared.parameters(), frozen_before))
    assert not torch.equal(model.head.bias, head_before)
    assert list(dict(model.named_parameters())) == list(modules)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable == 21
    print("冻结后: shared 梯度为 None，权重与偏置原样保留")
    print("冻结后: stem 收到非零梯度，head 偏置已更新")
    print(f"可训练参数元素: {trainable}")

    check_shared_gradient(device)
    print("PASS")


# %% 命令行入口
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第033节：模块共享与冻结")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    run_demo(parser.parse_args().device)
