"""第026节：激活梯度与手写两层感知机，自编离线CPU实验。
依赖：本机Python>=3.10、torch>=2.0；运行：python lesson.py
输入：固定四条XOR训练样本；种子26/27。输出激活导数、训练指标、梯度核对和PASS。
CPU float64、2-8-2 tanh MLP、手动SGD；不依赖GPU、数据下载或云服务。安装耗时另计。
"""
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(26)
dtype=torch.float64
activation_results={}
for name,fn in [('relu',torch.relu),('sigmoid',torch.sigmoid),('tanh',torch.tanh)]:
    # 各激活使用新叶张量，避免.grad跨实验累加。
    x=torch.tensor([-10.,-1.,0.,1.,10.],dtype=dtype,requires_grad=True)
    values=fn(x)
    values.sum().backward()
    with torch.no_grad():
        if name=='relu':expected=(x>0).double()  # PyTorch在0处约定为0
        elif name=='sigmoid':expected=values*(1-values)
        else:expected=1-values.square()
    assert torch.allclose(x.grad,expected,atol=1e-12,rtol=0)
    activation_results[name]={'values':values.detach().tolist(),'grad':x.grad.tolist()}
    print(name,'values',values.detach().tolist(),'grad',x.grad.tolist())
print('PyTorch',torch.__version__,'CPU float64')


# 用{-1,+1}编码XOR，四条均为训练样本；没有独立验证或测试集。
X=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=dtype)
y=torch.tensor([0,1,1,0],dtype=torch.int64)
W1=(.5*torch.randn((2,8),generator=torch.Generator().manual_seed(26),dtype=dtype)).requires_grad_()
b1=torch.zeros(8,dtype=dtype,requires_grad=True)
W2=(.5*torch.randn((8,2),generator=torch.Generator().manual_seed(27),dtype=dtype)).requires_grad_()
b2=torch.zeros(2,dtype=dtype,requires_grad=True)
params=[W1,b1,W2,b2]
initial=[p.detach().clone() for p in params]
assert all(p.is_leaf and p.requires_grad for p in params)
assert sum(p.numel() for p in params)==42

def forward(inputs,parameters):
    a,c,b,d=parameters
    assert inputs.ndim==2 and inputs.shape[1]==2
    hidden=torch.tanh(inputs@a+c)
    return hidden@b+d

def checked_loss(logits,labels):
    assert logits.ndim==2 and logits.shape[1]==2
    assert labels.shape==(len(logits),) and labels.dtype==torch.int64
    return F.cross_entropy(logits,labels)

assert forward(X,params).shape==(4,2)
lr,steps=.2,300
history=[]


for step in range(steps+1):
    # 每次反向前清理梯度，防止累加；参数保持同一批叶张量。
    for p in params:p.grad=None
    logits=forward(X,params)
    loss=checked_loss(logits,y)
    accuracy=float((logits.argmax(1)==y).double().mean())
    history.append({'step':step,'ce':float(loss.detach()),'accuracy':accuracy})
    if step in [0,1,10,100,300]:
        print('step=%d train_CE=%.6f train_accuracy=%.2f'%(step,float(loss.detach()),accuracy))
    if step==steps:break
    loss.backward()
    assert all(p.grad is not None and p.grad.shape==p.shape and torch.isfinite(p.grad).all() for p in params)
    with torch.no_grad():
        for p in params:p-=lr*p.grad
assert history[-1]['ce']<history[0]['ce']
assert history[-1]['accuracy']==1.
print('parameters',sum(p.numel() for p in params),'updates',steps,'final training predictions',logits.argmax(1).tolist())


# 仍只用训练样本；独立核对softmax CE与tanh的链式法则。
q=[p.clone().requires_grad_() for p in initial]
checked_loss(forward(X,q),y).backward()
with torch.no_grad():
    h=torch.tanh(X@initial[0]+initial[1])
    z=h@initial[2]+initial[3]
    delta=(z.softmax(1)-F.one_hot(y,num_classes=2).to(dtype))/len(y)
    grad_W2=h.T@delta
    grad_b2=delta.sum(0)
    hidden_delta=(delta@initial[2].T)*(1-h.square())
    grad_W1=X.T@hidden_delta
    grad_b1=hidden_delta.sum(0)
    analytic=[grad_W1,grad_b1,grad_W2,grad_b2]
    maximum_gradient_difference=max(float((p.grad-g).abs().max()) for p,g in zip(q,analytic))
assert maximum_gradient_difference<1e-12
print('initial analytic/autograd maximum gradient difference',maximum_gradient_difference)
print('Only a four-sample fit; no validation selection, independent test or activation-ranking claim.')
print('PASS')
