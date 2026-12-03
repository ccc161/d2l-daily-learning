"""第017节：训练误差、泛化与验证集模型复杂度比较。自编CPU实验。
依赖torch>=2.0；运行python lessons/017/lesson.py。
CPU float64；180条一维数据，特征/噪声/划分种子42/43/44，12训练/40验证/128测试。
只拟合固定候选0、2、5次多项式，验证选型后仅评估选定模型的测试损失。
无下载或外部服务，输出比较表与选择结果，最后PASS。
"""
# 固定生成机制与三份样本归属
import torch

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
x = 2 * torch.rand((180, 1), generator=torch.Generator().manual_seed(42), dtype=dtype) - 1
clean = 1 + 2 * x - 0.7 * x.square()
noise = 0.2 * torch.randn((180, 1), generator=torch.Generator().manual_seed(43), dtype=dtype)
y = clean + noise
permutation = torch.randperm(180, generator=torch.Generator().manual_seed(44))
train_ids, val_ids, test_ids = permutation[:12], permutation[12:52], permutation[52:]
sets = [set(ids.tolist()) for ids in (train_ids, val_ids, test_ids)]
assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
assert sorted(train_ids.tolist()+val_ids.tolist()+test_ids.tolist()) == list(range(180))
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("train/validation/test sizes", len(train_ids), len(val_ids), len(test_ids))


# 把多项式变成线性于参数的模型
def features(values, degree):
    assert values.ndim == 2 and values.shape[1] == 1 and degree >= 0
    return torch.cat([values ** power for power in range(degree + 1)], dim=1)

def half_mse(pred, target):
    assert pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 1
    return (pred-target).square().mean() / 2

# 本节统一报告半均方损失，不同于默认MSE。
def score(pred, target):
    return half_mse(pred, target)

assert torch.equal(features(torch.tensor([[2.]], dtype=dtype), 2),
                   torch.tensor([[1., 2., 4.]], dtype=dtype))
degrees = [0, 2, 5]  # 本次固定候选，随后只按验证损失选型。
models, rows = {}, []


# 只用训练集拟合，同一验证集比较
for degree in degrees:
    A = features(x[train_ids], degree)
    assert torch.linalg.matrix_rank(A).item() == degree + 1
    # CPU SVD最小二乘，不显式求逆；排除学习率/未训练充分等主要混杂因素。
    beta = torch.linalg.lstsq(A, y[train_ids], driver="gelsd").solution
    assert beta.shape == (degree+1, 1)
    models[degree] = beta
    train_loss = score(A @ beta, y[train_ids]).item()
    val_loss = score(features(x[val_ids], degree) @ beta, y[val_ids]).item()
    row = dict(degree=degree, parameters=degree+1, train=train_loss,
               val=val_loss, val_minus_train=val_loss-train_loss,
               condition_number=torch.linalg.cond(A).item())
    rows.append(row)
    print(f"degree={degree} parameters={degree+1} train={train_loss:.6f} "
          f"validation={val_loss:.6f} gap={val_loss-train_loss:.6f} "
          f"condition={row['condition_number']:.3f}")
# 嵌套模型、相同训练集、足够精确最小二乘下，最优训练误差不增。
assert all(rows[i+1]["train"] <= rows[i]["train"] + 1e-10 for i in range(2))


# 验证集定型，再评估一个测试结果
selected = min(rows, key=lambda row: (row["val"], row["degree"]))
chosen_degree = selected["degree"]
chosen_beta = models[chosen_degree].clone()
# 测试集未进入拟合或选型；不逐个候选查看测试损失。
test_predictions = features(x[test_ids], chosen_degree) @ chosen_beta
test_loss = score(test_predictions, y[test_ids]).item()
assert torch.isfinite(test_predictions).all()
assert chosen_degree == min(rows, key=lambda row: (row["val"], row["degree"]))["degree"]
print("selected by validation degree", chosen_degree)
print(f"selected-model test half MSE={test_loss:.6f}")
print("test set estimates performance of the selected fixed model; not exact population risk")
print("PASS")
