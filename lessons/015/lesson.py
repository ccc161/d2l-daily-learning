"""第015节：小批量、训练验证划分、从零预测和损失。自编CPU实验。
依赖torch>=2.0；运行python lessons/015/lesson.py。
CPU float64；12条数据，特征42/噪声43/划分44/加载45种子；9训练、3验证，批大小4。
固定候选参数只评估、不训练；全部数据内置生成，无下载。输出划分、批次、损失核对，最后PASS。
"""
# 生成数据，固定训练与验证的样本归属
import torch
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
X = torch.randn((12, 2), generator=torch.Generator().manual_seed(42), dtype=dtype)
true_w = torch.tensor([[2.], [-3.4]], dtype=dtype)
noise = 0.1 * torch.randn((12, 1), generator=torch.Generator().manual_seed(43), dtype=dtype)
y = X @ true_w + 4.2 + noise
ids = torch.arange(len(X))
permutation = torch.randperm(len(X), generator=torch.Generator().manual_seed(44))
train_ids, val_ids = permutation[:9], permutation[9:]
assert len(set(train_ids.tolist()) & set(val_ids.tolist())) == 0
assert sorted(train_ids.tolist() + val_ids.tolist()) == list(range(12))
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("train IDs", train_ids.tolist(), "validation IDs", val_ids.tolist())


# TensorDataset保持配对，DataLoader构造小批量
def make_loader(selected_ids, shuffle, seed=45, drop_last=False):
    dataset = TensorDataset(X[selected_ids], y[selected_ids], ids[selected_ids])
    return DataLoader(dataset, batch_size=4, shuffle=shuffle, drop_last=drop_last,
                      num_workers=0, generator=torch.Generator().manual_seed(seed))

train_loader = make_loader(train_ids, shuffle=True)
val_loader = make_loader(val_ids, shuffle=False)
seen, train_sizes = [], []
for xb, yb, batch_ids in train_loader:
    assert xb.shape == (len(batch_ids), 2) and yb.shape == (len(batch_ids), 1)
    assert torch.equal(xb, X[batch_ids]) and torch.equal(yb, y[batch_ids])
    seen.extend(batch_ids.tolist())
    train_sizes.append(len(batch_ids))
    print("train batch", batch_ids.tolist(), "shapes", tuple(xb.shape), tuple(yb.shape))
assert train_sizes == [4, 4, 1]
assert sorted(seen) == sorted(train_ids.tolist()) and len(set(seen)) == 9
val_order = torch.cat([batch_ids for _, _, batch_ids in val_loader]).tolist()
assert val_order == val_ids.tolist()
assert [len(xb) for xb, _, _ in make_loader(train_ids, False, drop_last=True)] == [4, 4]
print("batch counts train/val", len(train_loader), len(val_loader))
print("drop_last=False sizes", train_sizes, "drop_last=True keeps 8 of 9")


# 只用张量从零实现预测与逐样本损失
def predict(features, weights, bias):
    assert features.ndim == 2 and weights.shape == (features.shape[1], 1)
    return features @ weights + bias

def squared_loss(pred, target):
    assert pred.shape == target.shape and pred.ndim == 2 and pred.shape[1] == 1
    return (pred - target).square() / 2

# 固定候选参数用于核对数据管线；本节不更新参数。
w = torch.tensor([[0.5], [-0.5]], dtype=dtype, requires_grad=True)
b = torch.tensor(0.1, dtype=dtype, requires_grad=True)
small_X = torch.tensor([[1., 2.], [3., 4.]], dtype=dtype)
small_w = torch.tensor([[2.], [-1.]], dtype=dtype)
small_y = torch.tensor([[1.], [2.]], dtype=dtype)
small_pred = predict(small_X, small_w, torch.tensor(0.5, dtype=dtype))
small_losses = squared_loss(small_pred, small_y)
assert torch.allclose(small_pred, torch.tensor([[0.5], [2.5]], dtype=dtype))
assert torch.allclose(small_losses, torch.full((2, 1), 0.125, dtype=dtype))
print("hand-check predictions", small_pred.tolist(), "half squared losses", small_losses.tolist())


# 固定参数评估：按样本累计，不平均批次均值
def evaluate(loader):
    total_loss, count, batch_means, observed_ids = 0.0, 0, [], []
    with torch.no_grad():
        for xb, yb, batch_ids in loader:
            losses = squared_loss(predict(xb, w, b), yb)
            total_loss += losses.sum().item()
            count += len(xb)
            batch_means.append(losses.mean().item())
            observed_ids.extend(batch_ids.tolist())
    assert count > 0
    return total_loss / count, count, batch_means, observed_ids

saved_w, saved_b = w.detach().clone(), b.detach().clone()
train_mean, train_count, batch_means, evaluated_train_ids = evaluate(train_loader)
val_mean, val_count, _, evaluated_val_ids = evaluate(val_loader)
with torch.no_grad():
    direct_train = squared_loss(predict(X[train_ids], w, b), y[train_ids]).mean().item()
    direct_val = squared_loss(predict(X[val_ids], w, b), y[val_ids]).mean().item()
assert abs(train_mean - direct_train) < 1e-12
assert abs(val_mean - direct_val) < 1e-12
assert train_count == 9 and val_count == 3
assert sorted(evaluated_train_ids) == sorted(train_ids.tolist())
assert evaluated_val_ids == val_ids.tolist()
assert torch.equal(w, saved_w) and torch.equal(b, saved_b)
assert w.grad is None and b.grad is None
print("fixed-parameter mean half MSE train/val", train_mean, val_mean)
print("batch means (this evaluation order)", batch_means)
print("unweighted mean of batch means", sum(batch_means)/len(batch_means))
# 可手算反例：5条样本的损失[1,1,1,1,9]，批大小4，尾批大小1。
toy_losses = torch.tensor([1., 1., 1., 1., 9.], dtype=dtype)
assert abs(toy_losses.mean().item() - 2.6) < 1e-12
assert (toy_losses[:4].mean() + toy_losses[4:].mean()).item() / 2 == 5.0
print("toy sample mean", toy_losses.mean().item(), "wrong batch-mean average", 5.0)
print("PASS")
