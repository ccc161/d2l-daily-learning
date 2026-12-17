"""第031节 房价清洗、基线与交叉验证。
Python 3.10+ 和 PyTorch 2.0+，本机运行 python lesson.py。
输入为本机合成的房价表，输出每折与合并折外 log RMSE。
核心使用 CPU float64，数据种子31，分折种子32。
"""
import math
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
DTYPE = torch.float64

# %% 合成房价表，保留缺失和稀有类别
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


numbers, districts, price = make_homes()
assert torch.isfinite(price).all() and (price > 0).all()
log_price = price.log()
print("rows", len(price), "missing numeric", numbers.isnan().sum(dim=0).tolist(),
      "missing category", districts.count(None))

# %% 只在训练折拟合清洗参数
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


# %% 五折预测与样本加权误差
def make_folds(n, k, seed):
    if not 2 <= k <= n:
        raise ValueError("Require 2 <= k <= n")
    permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    return permutation.tensor_split(k)


folds = make_folds(len(price), 5, 32)
oof_constant = torch.full_like(log_price, torch.nan)
oof_ridge = torch.full_like(log_price, torch.nan)
coverage = torch.zeros(len(price), dtype=torch.long)
fold_records = []
for fold_index, validation_ids in enumerate(folds):
    training_ids = torch.cat([ids for i, ids in enumerate(folds) if i != fold_index])
    training_categories = [districts[i] for i in training_ids.tolist()]
    validation_categories = [districts[i] for i in validation_ids.tolist()]
    preprocessor = fit_preprocessor(numbers[training_ids], training_categories)
    train_design = with_intercept(transform(numbers[training_ids], training_categories, preprocessor))
    val_design = with_intercept(transform(numbers[validation_ids], validation_categories, preprocessor))
    target = log_price[training_ids]
    oof_constant[validation_ids] = target.mean()
    oof_ridge[validation_ids] = val_design @ fit_ridge(train_design, target)
    coverage[validation_ids] += 1
    record = {"fold": fold_index + 1, "n": len(validation_ids)}
    for name, prediction in [("constant", oof_constant), ("ridge", oof_ridge)]:
        errors = prediction[validation_ids] - log_price[validation_ids]
        record[name] = errors.square().mean().sqrt().item()
    fold_records.append(record)
    print(f"fold {record['fold']} n={record['n']} constant={record['constant']:.6f} ridge={record['ridge']:.6f}")

assert torch.equal(coverage, torch.ones_like(coverage))
assert torch.isfinite(oof_constant).all() and torch.isfinite(oof_ridge).all()
pooled = {
    name: math.sqrt((prediction - log_price).square().mean().item())
    for name, prediction in [("constant", oof_constant), ("ridge", oof_ridge)]
}
print(f"pooled log RMSE constant={pooled['constant']:.6f} ridge={pooled['ridge']:.6f}")
print("PASS")
