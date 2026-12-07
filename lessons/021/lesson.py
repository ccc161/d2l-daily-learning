"""第021节：准确率与基线，从零稳定softmax/交叉熵。自编CPU实验。
依赖torch>=2.0；运行python lessons/021/lesson.py。CPU float64，种子42。
五条固定三类示例、两维输入，无下载；只前向/梯度核对，不更新模型。
输出准确率、训练多数类基线、尾批汇总、损失与梯度，最后PASS。
"""
# 从零前向与正确样本计数
import torch
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")

def check_inputs(scores, labels):
    assert scores.ndim == 2 and scores.shape[0] > 0 and scores.shape[1] > 1
    assert scores.is_floating_point() and torch.isfinite(scores).all()
    assert labels.shape == (len(scores),) and labels.dtype == torch.int64
    assert scores.device == labels.device
    assert ((labels >= 0) & (labels < scores.shape[1])).all()

def correct_counts(scores, labels):
    check_inputs(scores, labels)
    predicted = scores.argmax(dim=1)
    return int((predicted == labels).sum().item()), len(labels)

# 固定人为参数，只核对前向、指标和梯度，不训练分类器。
X = torch.tensor([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.],[0.,0.]], dtype=dtype)
W = torch.tensor([[2.,-1.,0.],[-1.,2.,0.]], dtype=dtype, requires_grad=True)
b = torch.tensor([0.,0.,0.5], dtype=dtype, requires_grad=True)
labels = torch.tensor([0,1,2,1,2], dtype=torch.int64)
logits = X@W+b
correct, count = correct_counts(logits, labels)
accuracy = correct/count
assert logits.shape == (5,3) and logits.argmax(dim=1).tolist() == [0,1,1,0,2]
assert correct == 3 and count == 5 and accuracy == 0.6
print("PyTorch", torch.__version__, "device", device, "dtype", dtype)
print("predictions", logits.argmax(dim=1).tolist(), "labels", labels.tolist())
print("correct/total", correct, count, "accuracy", accuracy)


# 多数类与随机基线，按样本汇总尾批
train_labels = torch.tensor([0,0,0,0,0,1,1,2], dtype=torch.int64)
class_counts = torch.bincount(train_labels, minlength=3)
majority_class = class_counts.argmax().item()  # 只由训练标签确定。
baseline_predictions = torch.full_like(labels, majority_class)
majority_accuracy = (baseline_predictions == labels).double().mean().item()
assert majority_class == 0 and majority_accuracy == 0.2
uniform_random_expected_accuracy = 1/3  # 均匀独立随机猜测的期望，不是一次实测结果。
# 同一批5条拆成3+2；先加正确数/样本数，不能等权平均批准确率。
batch_records = []
for start in [0,3]:
    c,n = correct_counts(logits[start:start+3], labels[start:start+3])
    batch_records.append((c,n))
weighted_accuracy = sum(c for c,n in batch_records)/sum(n for c,n in batch_records)
wrong_batch_average = sum(c/n for c,n in batch_records)/len(batch_records)
assert batch_records == [(2,3),(1,2)] and weighted_accuracy == accuracy
assert abs(wrong_batch_average-7/12)<1e-12
print("training class counts", class_counts.tolist(), "frozen majority class", majority_class)
print("majority baseline eval accuracy", majority_accuracy)
print("uniform random expected accuracy", uniform_random_expected_accuracy)
print("batch correct/count", batch_records)
print("sample-weighted accuracy", weighted_accuracy, "wrong batch average", wrong_batch_average)


# 从零写稳定log_softmax、softmax与交叉熵
def log_softmax_scratch(scores):
    assert scores.ndim == 2 and scores.shape[0] > 0 and scores.shape[1] > 1
    assert scores.is_floating_point() and torch.isfinite(scores).all()
    shifted = scores-scores.max(dim=1, keepdim=True).values
    log_partition = shifted.exp().sum(dim=1, keepdim=True).log()
    return shifted-log_partition

def softmax_scratch(scores):
    return log_softmax_scratch(scores).exp()

def cross_entropy_scratch(scores, targets):
    check_inputs(scores, targets)
    log_probs = log_softmax_scratch(scores)
    return -log_probs.gather(1, targets.reshape(-1,1)).squeeze(1)

probabilities = softmax_scratch(logits)
losses = cross_entropy_scratch(logits, labels)
assert probabilities.shape == (5,3) and losses.shape == (5,)
assert torch.allclose(probabilities.sum(dim=1), torch.ones(5, dtype=dtype))
assert torch.allclose(probabilities, logits.softmax(dim=1))
assert torch.allclose(losses, F.cross_entropy(logits, labels, reduction="none"))
assert correct_counts(probabilities, labels) == (correct,count)
print("per-example CE", [round(v,6) for v in losses.tolist()])
print("mean CE", round(losses.mean().item(),6))


# 独立核对梯度，区分准确率与概率质量
losses.mean().backward()
residual = (probabilities.detach()-F.one_hot(labels,3).to(dtype))/len(labels)
assert torch.allclose(W.grad, X.T@residual)
assert torch.allclose(b.grad, residual.sum(dim=0))
# 参考路径只用来验证自编函数，主实现没有调用内置CE或log_softmax。
reference = logits.detach().clone().requires_grad_()
F.cross_entropy(reference, labels).backward()
assert torch.allclose(reference.grad, residual)
scaled = logits.detach()*2
scaled_accuracy = correct_counts(scaled, labels)[0]/count
scaled_ce = cross_entropy_scratch(scaled, labels).mean().item()
assert scaled_accuracy == accuracy
assert abs(scaled_ce-losses.mean().item()) > 1e-6
extreme = torch.tensor([[1000.,0.,-1000.]], dtype=dtype)
extreme_y = torch.tensor([2], dtype=torch.int64)
extreme_ce = cross_entropy_scratch(extreme, extreme_y)
assert torch.allclose(extreme_ce, torch.tensor([2000.],dtype=dtype))
assert torch.isfinite(extreme_ce).all()
print("gradient shapes", tuple(W.grad.shape), tuple(b.grad.shape))
print("same argmax accuracy", scaled_accuracy, "CE after scaling", round(scaled_ce,6))
print("stable extreme CE", extreme_ce.tolist())
print("PASS")
