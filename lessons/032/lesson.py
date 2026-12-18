"""第032节 本地房价预测流程与多层感知机复习。
本机执行 python lesson.py，依赖 Python 3.10+ 与 PyTorch 2.0+。
输入为第031节同机制的合成训练行与三条无标签样本，数据种子31。
默认 CPU float64。生成 lesson032_output/model.json 和 predictions.csv。
同名生成文件会在每次运行时更新。
"""
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
DTYPE = torch.float64
DATA_SEED = 31
PENALTY = 1e-3
FEATURES = ["area", "age", "district"]

# %% 重用031的数据和预处理
def make_homes(n=67, seed=31):
    rng = torch.Generator().manual_seed(seed)
    area = 50 + 150 * torch.rand(n, generator=rng, dtype=DTYPE)
    age = 45 * torch.rand(n, generator=rng, dtype=DTYPE)
    group = torch.randint(0, 3, (n,), generator=rng)
    districts = [["north", "central", "south"][i] for i in group.tolist()]
    premium = torch.tensor([-.12, .16, 0.], dtype=DTYPE)[group]
    districts[0] = "rare"
    premium[0] = .22
    log_price = (
        11.9 + .006 * (area - 100) - .012 * age + premium
        + .07 * torch.randn(n, generator=rng, dtype=DTYPE)
    )
    numerical = torch.stack((area, age), dim=1)
    numerical[::9, 0] = torch.nan
    numerical[::7, 1] = torch.nan
    for i in range(5, n, 11):
        districts[i] = None
    return numerical, districts, log_price.exp()


def fit_preprocessor(numerical, categories):
    observed = torch.isfinite(numerical)
    counts = observed.sum(dim=0)
    if (counts == 0).any():
        raise ValueError("Every numerical column needs an observed training value")
    mean = torch.where(observed, numerical, 0.).sum(dim=0) / counts
    filled = torch.where(observed, numerical, mean)
    std = filled.std(dim=0, correction=0)
    std = torch.where(std > 1e-12, std, 1.)
    vocabulary = {name: i for i, name in enumerate(sorted({c for c in categories if c is not None}))}
    return mean, std, vocabulary


def transform(numerical, categories, preprocessor):
    mean, std, vocabulary = preprocessor
    filled = torch.where(torch.isfinite(numerical), numerical, mean)
    standardized = (filled - mean) / std
    unknown = len(vocabulary)
    codes = torch.tensor([vocabulary.get(c, unknown) for c in categories], dtype=torch.long)
    indicators = F.one_hot(codes, num_classes=unknown + 1).to(numerical.dtype)
    return torch.cat((standardized, indicators), dim=1)


def with_intercept(features):
    return torch.cat((torch.ones_like(features[:, :1]), features), dim=1)


def fit_ridge(design, target, penalty=1e-3):
    # 最小化平方误差之和加正则，截距免罚。
    regularizer = penalty * torch.eye(design.shape[1], dtype=design.dtype)
    regularizer[0, 0] = 0.
    return torch.linalg.solve(design.T @ design + regularizer, design.T @ target)


# %% 固定模型方案，用全部有标签行拟合并保存
def fit_model(numbers, districts, prices):
    if not torch.isfinite(prices).all() or not (prices > 0).all():
        raise ValueError("Prices must be finite and positive")
    means, std, vocabulary = fit_preprocessor(numbers, districts)
    features = transform(numbers, districts, (means, std, vocabulary))
    weights = fit_ridge(with_intercept(features), prices.log(), penalty=PENALTY)
    return {
        "format_version": 1,
        "features": FEATURES,
        "data_seed": DATA_SEED,
        "penalty": PENALTY,
        "target_transform": "natural_log",
        "torch_version": str(torch.__version__),
        "means": means.tolist(),
        "std": std.tolist(),
        "vocabulary": list(vocabulary),
        "weights": weights.tolist(),
    }


def predict(model, numbers, districts, device="cpu"):
    if model["format_version"] != 1 or model["features"] != FEATURES:
        raise ValueError("Unexpected saved model format")
    means = torch.tensor(model["means"], dtype=DTYPE)
    std = torch.tensor(model["std"], dtype=DTYPE)
    vocabulary = {name: index for index, name in enumerate(model["vocabulary"])}
    design = with_intercept(transform(numbers, districts, (means, std, vocabulary)))
    target_device = torch.device(device)
    target_dtype = torch.float32 if target_device.type == "mps" else DTYPE
    weights = torch.tensor(model["weights"], dtype=target_dtype, device=target_device)
    log_prediction = design.to(device=target_device, dtype=target_dtype) @ weights
    prediction = log_prediction.exp()
    if not torch.isfinite(prediction).all() or not (prediction > 0).all():
        raise ValueError("Predicted prices must be finite and positive")
    return prediction.cpu()


train_numbers, train_districts, train_prices = make_homes(seed=DATA_SEED)
model = fit_model(train_numbers, train_districts, train_prices)

# 这些新行只用于预测。输入顺序由行号与特征一起携带。
ids = [2003, 2001, 2002]
new_numbers = torch.tensor([[120., 12.], [torch.nan, 30.], [160., torch.nan]], dtype=DTYPE)
new_districts = ["central", "unseen", None]
prediction_before = predict(model, new_numbers, new_districts)

output_dir = Path("lesson032_output")
output_dir.mkdir(exist_ok=True)
bundle_path = output_dir / "model.json"
bundle_path.write_text(
    json.dumps(model, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
    encoding="utf-8",
)
restored = json.loads(bundle_path.read_text(encoding="utf-8"))
prediction = predict(restored, new_numbers, new_districts)
assert torch.equal(prediction_before, prediction)

csv_path = output_dir / "predictions.csv"
with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(["Id", "SalePrice"])
    writer.writerows(zip(ids, [f"{value:.2f}" for value in prediction.tolist()]))
print("training rows", len(train_prices))
print("saved feature width", len(model["weights"]), "reloaded predictions equal", True)
print(csv_path.read_text(encoding="utf-8"), end="")


# %% 复习调试：检查回归形状与模块模式
def squared_error(predicted, target):
    if predicted.shape != target.shape:
        raise ValueError("Prediction and target shapes must match")
    return (predicted - target).square().mean()


torch.manual_seed(42)
mlp = nn.Sequential(nn.Linear(2, 8, dtype=DTYPE), nn.Tanh(), nn.Dropout(.5),
                    nn.Linear(8, 1, dtype=DTYPE))
probe = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=DTYPE)
target = torch.tensor([.2, .4, .6], dtype=DTYPE)
mlp.eval()
with torch.no_grad():
    output = mlp(probe)
    # (3,1) 与 (3,) 相减会广播为 (3,3)。
    assert (output - target).shape == (3, 3)
    loss = squared_error(output.squeeze(-1), target)
    assert torch.equal(output, mlp(probe))
assert output.shape == (3, 1) and not output.requires_grad
print("review corrected shape", tuple(output.squeeze(-1).shape), "loss", f"{loss.item():.6f}")
print("PASS")
