"""第022节：小型分类器训练，与CrossEntropyLoss简洁实现逐步对齐。
依赖torch>=2.0；运行python lessons/022/lesson.py。CPU float64，无下载。
90条二维三类合成数据，63训练/27验证；种子42/43/44/45控制样本/划分/初值/批次。
25轮，批大小16，尾批15，两条实现各100步。输出损失/准确率轨迹与参数差异，最后PASS。
"""
# 生成本机小数据，固定划分与批次计划
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
device = torch.device("cpu")
centers = torch.tensor([[-2.,-1.],[2.,-1.],[0.,2.]],dtype=dtype)
y = torch.arange(3,dtype=torch.int64).repeat_interleave(30)
X = centers[y] + 0.8*torch.randn((90,2),generator=torch.Generator().manual_seed(42),dtype=dtype)
permutation = torch.randperm(90,generator=torch.Generator().manual_seed(43))
tr,va = permutation[:63],permutation[63:]
assert not set(tr.tolist())&set(va.tolist())
assert sorted(tr.tolist()+va.tolist())==list(range(90))
epochs,batch_size,lr = 25,16,0.15
g = torch.Generator().manual_seed(45)
schedule = []
for _ in range(epochs):
    order = tr[torch.randperm(len(tr),generator=g)]
    schedule.append(list(order.split(batch_size)))
assert [len(ids) for ids in schedule[0]]==[16,16,16,15]
majority = torch.bincount(y[tr],minlength=3).argmax().item()
baseline_val_accuracy = (torch.full_like(y[va],majority)==y[va]).double().mean().item()
print("PyTorch",torch.__version__,"device",device,"dtype",dtype)
print("synthetic 2D data; NOT Fashion-MNIST; train/val",len(tr),len(va))
print("training class counts",torch.bincount(y[tr],minlength=3).tolist(),"majority baseline val",baseline_val_accuracy)


# 从零稳定损失与简洁框架模型对齐
def scratch_losses(logits,targets):
    assert logits.ndim==2 and logits.shape[0]>0 and logits.shape[1]==3
    assert targets.shape==(len(logits),) and targets.dtype==torch.int64
    assert torch.isfinite(logits).all() and ((targets>=0)&(targets<3)).all()
    shifted = logits-logits.max(dim=1,keepdim=True).values
    log_probs = shifted-shifted.exp().sum(dim=1,keepdim=True).log()
    return -log_probs.gather(1,targets[:,None]).squeeze(1)

initial_W = 0.01*torch.randn((2,3),generator=torch.Generator().manual_seed(44),dtype=dtype)
W = initial_W.clone().requires_grad_()
b = torch.zeros(3,dtype=dtype,requires_grad=True)
net = nn.Linear(2,3,dtype=dtype)
with torch.no_grad():
    net.weight.copy_(W.T)
    net.bias.copy_(b)
criterion = nn.CrossEntropyLoss(reduction="mean")
optimizer = torch.optim.SGD(net.parameters(),lr=lr,momentum=0,weight_decay=0)
assert W.shape==(2,3) and net.weight.shape==(3,2)
assert torch.allclose(X@W+b,net(X))

def evaluate(ids):
    net.eval()
    with torch.no_grad():
        logits = X[ids]@W+b
        framework_logits = net(X[ids])
        losses = scratch_losses(logits,y[ids])
        framework_losses = F.cross_entropy(framework_logits,y[ids],reduction="none")
        assert torch.allclose(losses,framework_losses,atol=1e-10,rtol=1e-10)
        correct = (logits.argmax(dim=1)==y[ids]).sum().item()
        return dict(loss=losses.sum().item()/len(ids),accuracy=correct/len(ids))

history = [dict(epoch=0,train=evaluate(tr),val=evaluate(va))]
print(f"epoch=0 train_CE={history[0]['train']['loss']:.6f} train_acc={history[0]['train']['accuracy']:.4f} "
      f"val_CE={history[0]['val']['loss']:.6f} val_acc={history[0]['val']['accuracy']:.4f}")


# 同批次训练两条路径，逐步比较参数
updates = 0
max_parameter_difference = 0.0
for epoch,batches in enumerate(schedule,start=1):
    net.train()
    for ids in batches:
        xb,yb = X[ids],y[ids]
        W.grad = None
        b.grad = None
        optimizer.zero_grad(set_to_none=True)
        scratch_loss = scratch_losses(xb@W+b,yb).mean()
        concise_loss = criterion(net(xb),yb)  # 原始logits，不先softmax，不除以2。
        scratch_loss.backward()
        concise_loss.backward()
        assert torch.allclose(W.grad,net.weight.grad.T,atol=1e-10,rtol=1e-10)
        assert torch.allclose(b.grad,net.bias.grad,atol=1e-10,rtol=1e-10)
        with torch.no_grad():
            W -= lr*W.grad
            b -= lr*b.grad
        optimizer.step()
        with torch.no_grad():
            difference = max((W-net.weight.T).abs().max().item(),(b-net.bias).abs().max().item())
        assert difference<1e-10
        max_parameter_difference = max(max_parameter_difference,difference)
        updates += 1
    row = dict(epoch=epoch,train=evaluate(tr),val=evaluate(va))
    history.append(row)
    if epoch in [1,5,10,25]:
        print(f"epoch={epoch} train_CE={row['train']['loss']:.6f} train_acc={row['train']['accuracy']:.4f} "
              f"val_CE={row['val']['loss']:.6f} val_acc={row['val']['accuracy']:.4f}")
assert updates==100 and W.is_leaf and b.is_leaf
assert history[-1]['train']['loss']<history[0]['train']['loss']


# 读取最终预测，说明实测范围
with torch.no_grad():
    val_logits = net(X[va])
    val_predictions = val_logits.argmax(dim=1)
    probabilities = val_logits.softmax(dim=1)  # 只在需要概率展示时使用。
assert torch.allclose(probabilities.sum(dim=1),torch.ones(len(va),dtype=dtype))
assert torch.equal(val_predictions,(X[va]@W+b).argmax(dim=1))
assert torch.isfinite(W).all() and torch.isfinite(b).all()
wrong_ids = va[val_predictions!=y[va]].tolist()
print("updates per path",updates,"maximum parameter difference",max_parameter_difference)
print("first five validation predicted/true",val_predictions[:5].tolist(),y[va][:5].tolist())
print("validation wrong sample IDs",wrong_ids)
print("fixed synthetic experiment; validation is not a final independent test")
print("PASS")
