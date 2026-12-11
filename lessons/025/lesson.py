"""第025节：分类复习、隐藏层与非线性激活，自编离线实验。
依赖本机Python>=3.10、torch>=2.0；运行：python lesson.py
输入固定四点XOR与手工指定权重；输出隐藏表示、logits、CE、折叠检查和PASS。
CPU float64，无下载、无训练、无外部服务。种子25；安装时间另计。
"""
import torch
from torch import nn
import torch.nn.functional as F

torch.manual_seed(25)
torch.set_num_threads(1)
dtype=torch.float64
# 修复标签形状错误；CE接原始logits且mean后不再除批大小。
def checked_ce(logits,targets):
    assert logits.ndim==2 and len(logits)>0
    assert targets.shape==(len(logits),) and targets.dtype==torch.int64
    return F.cross_entropy(logits,targets)
review_logits=torch.tensor([[2.,0.],[0.,2.]],dtype=dtype)
review_y=torch.tensor([0,1],dtype=torch.int64)
try:
    checked_ce(review_logits,review_y[:,None])
except AssertionError:
    print('column labels correctly rejected')
else:
    raise AssertionError('bad label shape accepted')
review_ce=checked_ce(review_logits,review_y)
assert abs(float(review_ce)-float(F.cross_entropy(review_logits,review_y,reduction='sum'))/2)<1e-12
assert not set([1,2]) & set([3,4])  # 新实体评估要求实体集合隔离
# 协变量偏移：只改P(X)，保持P(Y|X)。
s=torch.tensor([[.45,.05],[.20,.30]],dtype=dtype)
px=s.sum(1);new_px=torch.tensor([.2,.8],dtype=dtype)
target=s/px[:,None]*new_px[:,None]
assert torch.allclose(s/px[:,None],target/new_px[:,None])
assert abs(float(target[0,1]+target[1,0])-.34)<1e-12
print('review CE',float(review_ce),'covariate target error',float(target[0,1]+target[1,0]))
print('PyTorch',torch.__version__,'CPU float64; fixed constructed weights, no training')


X=torch.tensor([[0.,0.],[0.,1.],[1.,0.],[1.,1.]],dtype=dtype)
y=torch.tensor([0,1,1,0],dtype=torch.int64)
# 行向量约定：W1(d,h)，W2(h,C)；偏置沿批次广播。
W1=torch.tensor([[1.,-1.],[-1.,1.]],dtype=dtype)
b1=torch.zeros(2,dtype=dtype)
W2=torch.tensor([[0.,2.],[0.,2.]],dtype=dtype)
b2=torch.tensor([0.,-1.],dtype=dtype)
preactivation=X@W1+b1
H=torch.relu(preactivation)
logits=H@W2+b2
pred=logits.argmax(1)
loss=checked_ce(logits,y)
assert H.shape==(4,2) and logits.shape==(4,2)
assert H.tolist()==[[0.,0.],[0.,1.],[1.,0.],[0.,0.]]
assert pred.tolist()==[0,1,1,0]
print('hidden H',H.tolist())
print('ReLU logits',logits.tolist())
print('ReLU predictions',pred.tolist(),'four-point accuracy',float((pred==y).double().mean()),'CE',float(loss))


net=nn.Sequential(nn.Linear(2,2,dtype=dtype),nn.ReLU(),nn.Linear(2,2,dtype=dtype))
with torch.no_grad():
    # Linear.weight为(out_features,in_features)，需转置复制。
    net[0].weight.copy_(W1.T);net[0].bias.copy_(b1)
    net[2].weight.copy_(W2.T);net[2].bias.copy_(b2)
    net.eval()
    framework_hidden=net[1](net[0](X))
    framework_logits=net(X)
assert torch.allclose(framework_hidden,H,atol=1e-12,rtol=0)
assert torch.allclose(framework_logits,logits,atol=1e-12,rtol=0)
assert sum(p.numel() for p in net.parameters())==12
assert net[0].weight.shape==(2,2) and net[2].weight.shape==(2,2)
print('framework maximum logit difference',float((framework_logits-logits).abs().max()),'parameters',sum(p.numel() for p in net.parameters()))


without_relu=(X@W1+b1)@W2+b2
collapsed_W=W1@W2
collapsed_b=b1@W2+b2
collapsed_logits=X@collapsed_W+collapsed_b
assert torch.allclose(without_relu,collapsed_logits,atol=1e-12,rtol=0)
assert without_relu.tolist()==[[0.,-1.]]*4
linear_pred=without_relu.argmax(1)
linear_loss=checked_ce(without_relu,y)
print('no-activation predictions',linear_pred.tolist(),'four-point accuracy',float((linear_pred==y).double().mean()),'CE',float(linear_loss))
print('collapsed W',collapsed_W.tolist(),'collapsed b',collapsed_b.tolist())
# 非对称尺寸的额外核对，避免方阵掩盖转置/广播错误。
g=torch.Generator().manual_seed(25)
probe=torch.randn((5,3),generator=g,dtype=dtype)
a=torch.randn((3,4),generator=g,dtype=dtype);u=torch.randn(4,generator=g,dtype=dtype)
b=torch.randn((4,2),generator=g,dtype=dtype);v=torch.randn(2,generator=g,dtype=dtype)
assert torch.allclose((probe@a+u)@b+v,probe@(a@b)+u@b+v,atol=1e-12,rtol=0)
assert logits.shape==(4,2) and y.shape==(4,)
print('This is a constructive representation example, not trained or independent-test performance.')
print('PASS')
