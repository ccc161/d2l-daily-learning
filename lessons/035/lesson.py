"""第 035 节：自定义层与本地模型保存。依赖本机 PyTorch 2.x。

运行 python lesson.py。可选 --device cuda 或 --device mps。
输入是固定的四行三列合成数据。输出目录为 lesson035_output/。
"""

# %% 导入与设备
import argparse
from pathlib import Path

import torch
from torch import nn


def choose_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("本机 CUDA 不可用，请使用 --device cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("本机 MPS 不可用，请使用 --device cpu")
    return torch.device(name)


# %% 无参数层与有参数层
class RowCenter(nn.Module):
    def forward(self, x):
        # 每一行减去自己的均值，keepdim 保留可广播的列轴。
        return x - x.mean(dim=-1, keepdim=True)


class Affine(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x):
        return x @ self.weight.T + self.bias


def make_model():
    return nn.Sequential(RowCenter(), Affine(3, 2))


# %% 使用合成数据训练并检查参数登记
def train_model(device):
    model = make_model().to(device=device, dtype=torch.float32)
    x = torch.tensor(
        [[1., 2., 3.], [3., 1., 2.], [2., 4., 1.], [4., 2., 3.]],
        device=device, dtype=torch.float32,
    )
    target = torch.tensor(
        [[2., -1.], [-1., 2.], [1., -2.], [-1., 2.]],
        device=device, dtype=torch.float32,
    )
    centered = model[0](x)
    assert centered.shape == x.shape
    torch.testing.assert_close(centered.mean(dim=-1), torch.zeros_like(x[:, 0]))
    assert list(model[0].parameters()) == []
    assert set(dict(model.named_parameters())) == {"1.weight", "1.bias"}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    initial_loss = (model(x) - target).square().mean().item()
    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(x) - target).square().mean()
        loss.backward()
        assert model[1].weight.grad is not None
        assert model[1].bias.grad is not None
        optimizer.step()

    model.eval()
    with torch.no_grad():
        prediction = model(x)
        final_loss = (prediction - target).square().mean().item()
    assert prediction.shape == (4, 2)
    assert final_loss < initial_loss
    print(f"MSE: {initial_loss:.6f} → {final_loss:.6f}")
    return model, x, prediction


# %% 保存 state_dict 并与重载预测比较
def run_demo(device_name="cpu"):
    device = choose_device(device_name)
    torch.manual_seed(35)
    model, x, prediction = train_model(device)
    print(f"设备: {device}；输入 {tuple(x.shape)} → 输出 {tuple(prediction.shape)}")
    print(f"登记的参数: {list(dict(model.named_parameters()))}")

    path = Path("lesson035_output") / "model_state.pt"
    path.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)

    # 先映射文件中的张量到 CPU，然后装进同结构的新模型。
    restored = make_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert set(state) == {"1.weight", "1.bias"}
    assert all(value.device.type == "cpu" for value in state.values())
    restored.load_state_dict(state, strict=True)
    restored.to(device=device, dtype=x.dtype).eval()
    with torch.no_grad():
        loaded_prediction = restored(x)
    torch.testing.assert_close(loaded_prediction, prediction, rtol=1e-5, atol=1e-6)
    error = (loaded_prediction - prediction).abs().max().item()
    print(f"重载预测最大绝对差: {error:.9g}")
    print(f"权重文件: {path.as_posix()}")
    print("PASS")


# %% 命令行入口
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="第035节：自定义层与模型保存")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    run_demo(parser.parse_args().device)
