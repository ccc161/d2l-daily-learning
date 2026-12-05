"""第019节：回归与泛化复习，softmax类别概率。自编CPU实验。
依赖torch>=2.0；运行python lessons/019/lesson.py。CPU float64，种子42。
全部输入与参数内置，无下载；只复习一次回归更新并演示两样本三类别前向。
输出回顾结果、logits、逐行概率、类别索引与轴错误，最后PASS。
"""
# 回归复习：一次更新、广播和L2梯度
import torch
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
rx = torch.tensor([[1.], [2.]], dtype=dtype, device=device)
ry = torch.tensor([[2.], [4.]], dtype=dtype, device=device)
rw = torch.zeros((1, 1), dtype=dtype, requires_grad=True)
rb = torch.zeros((), dtype=dtype, requires_grad=True)
rpred = rx @ rw + rb
assert rpred.shape == ry.shape == (2, 1)
rloss = (rpred-ry).square().mean()/2
rloss.backward()
assert rloss.item() == 5 and rw.grad.item() == -5 and rb.grad.item() == -3
with torch.no_grad():
    rw -= 0.1*rw.grad
    rb -= 0.1*rb.grad
    regression_after = (rx@rw+rb-ry).square().mean().item()/2
assert abs(regression_after-2.1825) < 1e-12
assert (rpred-ry.reshape(-1)).shape == (2, 2)  # 故意展示广播反例，不用于训练。
probe = torch.tensor([[1.], [-2.]], dtype=dtype, requires_grad=True)
penalty = 0.2*probe.square().sum()/2
penalty_grad, = torch.autograd.grad(penalty, probe)
assert torch.allclose(penalty_grad, 0.2*probe)
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("review regression loss", 5.0, "->", regression_after)
print("review L2 penalty", penalty.item(), "gradient", penalty_grad.reshape(-1).tolist())


# 多个仿射输出，形成每个类别的分数
# 人为指定参数，只演示前向变换；这些不是训练得到的分类器。
X = torch.tensor([[1., 0.], [0., 1.]], dtype=dtype, device=device)
W = torch.tensor([[2., 1., 0.], [0., 1., 2.]], dtype=dtype, device=device)
bias = torch.zeros(3, dtype=dtype, device=device)
logits = X @ W + bias
assert X.shape == (2, 2) and W.shape == (2, 3) and bias.shape == (3,)
assert logits.shape == (2, 3)
assert torch.equal(logits, torch.tensor([[2., 1., 0.], [0., 1., 2.]], dtype=dtype))
print("logits", logits.tolist(), "shape", tuple(logits.shape))


# 沿类别轴计算softmax与类别索引
def row_softmax(scores):
    assert scores.ndim == 2 and scores.shape[0] > 0 and scores.shape[1] > 1
    assert scores.is_floating_point() and torch.isfinite(scores).all()
    shifted = scores-scores.max(dim=1, keepdim=True).values
    exps = shifted.exp()
    return exps/exps.sum(dim=1, keepdim=True)

probabilities = row_softmax(logits)
builtin = torch.softmax(logits, dim=1)
assert torch.allclose(probabilities, builtin)
assert probabilities.shape == logits.shape
assert torch.isfinite(probabilities).all() and (probabilities >= 0).all() and (probabilities <= 1).all()
assert torch.allclose(probabilities.sum(dim=1), torch.ones(2, dtype=dtype))
predicted_classes = probabilities.argmax(dim=1)
assert predicted_classes.tolist() == [0, 2]
assert torch.equal(predicted_classes, logits.argmax(dim=1))
# 标签索引与one-hot只是两种表达方式；本例不计算训练损失。
label_indices = torch.tensor([0, 2], dtype=torch.int64)
one_hot_labels = F.one_hot(label_indices, num_classes=3)
assert one_hot_labels.shape == (2, 3)
print("probabilities", [[round(p, 6) for p in row] for row in probabilities.tolist()])
print("row sums", probabilities.sum(dim=1).tolist())
print("predicted class IDs", predicted_classes.tolist())
print("one-hot labels", one_hot_labels.tolist())


# 调试归一化轴，核对平移不变性
wrong_axis = torch.softmax(logits, dim=0)
assert torch.allclose(wrong_axis.sum(dim=0), torch.ones(3, dtype=dtype))
assert not torch.allclose(wrong_axis.sum(dim=1), torch.ones(2, dtype=dtype))
# 每个样本自己的所有类别分数加同一常数，softmax分布不变。
row_offsets = torch.tensor([[1000.], [-1000.]], dtype=dtype)
shifted_probabilities = row_softmax(logits+row_offsets)
assert torch.allclose(probabilities, shifted_probabilities)
assert torch.allclose(row_softmax(logits[:1]), probabilities[:1])
uniform = row_softmax(torch.zeros((1, 3), dtype=dtype))
assert torch.allclose(uniform, torch.full((1, 3), 1/3, dtype=dtype))
print("wrong-axis row sums", wrong_axis.sum(dim=1).tolist())
print("row-offset invariance", torch.allclose(probabilities, shifted_probabilities))
print("equal-score distribution", uniform.tolist())
print("PASS")
