"""第 034 节：验证参数初始化和延后初始化，依赖本机 PyTorch 2.x。

运行 python lesson.py，可选 --device cuda 或 --device mps。
输入是两行三列的合成张量。输出为参数形状、初始化范围和自检结果。
"""

# %% 导入与设备
import argparse
import math

import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("本机 CUDA 不可用，请改用 --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("本机 MPS 不可用，请改用 --device cpu")
    return torch.device(name)


# %% 定义与验证两种初始化
def constant_linear(module):
    if isinstance(module, nn.Linear):
        nn.init.constant_(module.weight, 0.25)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def xavier_linear(module):
    if isinstance(module, nn.Linear):
        fan_out, fan_in = module.weight.shape
        bound = math.sqrt(6.0 / (fan_in + fan_out))
        # nn.init 函数会关闭梯度记录，直接填充已有参数。
        nn.init.uniform_(module.weight, -bound, bound)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def verify_xavier(module):
    fan_out, fan_in = module.weight.shape
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    max_abs = module.weight.detach().abs().max().item()
    assert 0 < max_abs <= bound + 1e-6
    assert torch.count_nonzero(module.bias).item() == 0
    print(f"权重 {(fan_out, fan_in)} 的 Xavier 边界: ±{bound:.6f}")


# %% 先物化形状，再初始化，再训练
def run_demo(device_name="cpu"):
    device = choose_device(device_name)
    torch.manual_seed(34)
    print(f"设备: {device}")
    features = torch.ones(2, 3, device=device, dtype=torch.float32)
    eager = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2)).to(
        device=device, dtype=torch.float32
    )
    eager.apply(constant_linear)
    with torch.no_grad():
        constant_y = eager(features)
    assert torch.equal(constant_y, torch.full_like(constant_y, 0.75))
    print(f"常数初始化输出: {constant_y.tolist()}")

    lazy = nn.Sequential(nn.LazyLinear(4), nn.ReLU(), nn.LazyLinear(2)).to(
        device=device, dtype=torch.float32
    )
    assert isinstance(lazy[0].weight, UninitializedParameter)
    assert isinstance(lazy[2].weight, UninitializedParameter)
    print("第一次前向前: 两层权重均未物化")
    with torch.no_grad():
        warmup = lazy(features)
    assert warmup.shape == (2, 2)
    assert lazy[0].weight.shape == (4, 3)
    assert lazy[2].weight.shape == (2, 4)
    print("第一次前向后: 权重 (4, 3)、(2, 4)，输出 (2, 2)")

    lazy.apply(xavier_linear)
    verify_xavier(lazy[0])
    verify_xavier(lazy[2])
    count = sum(parameter.numel() for parameter in lazy.parameters())
    assert count == 26
    print(f"参数元素数: {count}")

    # 批次行数可变，最后一轴必须与第一次物化的输入宽度一致。
    with torch.no_grad():
        assert lazy(features[:1]).shape == (1, 2)
        try:
            lazy(torch.ones(2, 5, device=device, dtype=features.dtype))
        except RuntimeError:
            print("输入最后一轴为 5: 形状不匹配")
        else:
            raise AssertionError("物化后，应使用 3 个输入特征")

    optimizer = torch.optim.SGD(lazy.parameters(), lr=0.05)
    optimizer.zero_grad(set_to_none=True)
    prediction = lazy(features)
    target = prediction.detach() + 1
    before = lazy[2].bias.detach().clone()
    (prediction - target).square().mean().backward()
    assert lazy[2].bias.grad is not None
    optimizer.step()
    assert not torch.equal(lazy[2].bias, before)
    print("自定义初始化后完成一次 SGD，输出层偏置已更新")
    print("PASS")


# %% 命令行入口
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第034节：参数初始化")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    run_demo(parser.parse_args().device)
