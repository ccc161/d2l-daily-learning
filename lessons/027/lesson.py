"""第027节：Sequential与计算图，自编离线CPU实验。
依赖：本机Python>=3.10、torch>=2.0；运行：python lesson.py
种子26/27沿用026初值；四条XOR训练输入，无下载。输出节点形状、数值、一次SGD对齐及PASS。
CPU float64、2-8-2 tanh模型；不读取其他课文件、不依赖GPU或云服务。安装另计。
"""
from collections import OrderedDict
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(27)
dtype=torch.float64
X=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]],dtype=dtype)
y=torch.tensor([0,1,1,0],dtype=torch.int64)
# 与026相同的初值和架构，独立生成，不读取前一课文件。
W1=(.5*torch.randn((2,8),generator=torch.Generator().manual_seed(26),dtype=dtype)).requires_grad_()
b1=torch.zeros(8,dtype=dtype,requires_grad=True)
W2=(.5*torch.randn((8,2),generator=torch.Generator().manual_seed(27),dtype=dtype)).requires_grad_()
b2=torch.zeros(2,dtype=dtype,requires_grad=True)
params=[W1,b1,W2,b2]
initial=[p.detach().clone() for p in params]
net=nn.Sequential(OrderedDict([
    ('hidden',nn.Linear(2,8,dtype=dtype)),
    ('activation',nn.Tanh()),
    ('output',nn.Linear(8,2,dtype=dtype)),
]))
with torch.no_grad():
    # Linear.weight(out,in)，手写W(in,out)；copy_只复制数值。
    net.hidden.weight.copy_(W1.T);net.hidden.bias.copy_(b1)
    net.output.weight.copy_(W2.T);net.output.bias.copy_(b2)
assert sum(p.numel() for p in net.parameters())==42
print('PyTorch',torch.__version__,'CPU float64; same initial model as lesson 026')
print('named parameter shapes',[(name,list(p.shape)) for name,p in net.named_parameters()])


def scratch_trace(inputs,parameters):
    assert inputs.ndim==2 and inputs.shape[1]==2
    a=torch.matmul(inputs,parameters[0])+parameters[1]
    h=torch.tanh(a)
    z=h@parameters[2]+parameters[3]
    return a,h,z

def checked_ce(logits,labels):
    assert logits.ndim==2 and logits.shape[1]==2
    assert labels.shape==(len(logits),) and labels.dtype==torch.int64
    return F.cross_entropy(logits,labels)

A,H,Z=scratch_trace(X,params)
trace={};value=X
for name,layer in net.named_children():
    value=layer(value)
    trace[name]=value
for manual,framework in zip([A,H,Z],trace.values()):
    assert torch.allclose(manual,framework,atol=1e-12,rtol=0)
assert torch.allclose(net(X),Z,atol=1e-12,rtol=0)
loss_manual=checked_ce(Z,y)
loss_framework=checked_ce(trace['output'],y)
before_ce=float(loss_manual.detach())
print('forward node shapes',{'X':list(X.shape),'A':list(A.shape),'H':list(H.shape),'Z':list(Z.shape),'L':list(loss_manual.shape)})
print('first-row A',A[0].detach().tolist())
print('first-row H',H[0].detach().tolist())
print('initial logits',Z.detach().tolist())
print('initial CE',before_ce,'predictions',Z.argmax(1).tolist())


optimizer=torch.optim.SGD(net.parameters(),lr=.2,momentum=0,weight_decay=0)
optimizer.zero_grad(set_to_none=True)
for p in params:p.grad=None
loss_manual.backward()
loss_framework.backward()
framework_params=[net.hidden.weight,net.hidden.bias,net.output.weight,net.output.bias]
# 将框架权重梯度转置回手写约定；偏置不用转置。
framework_gradients=[framework_params[0].grad.T,framework_params[1].grad,
                     framework_params[2].grad.T,framework_params[3].grad]
max_gradient_difference=max(float((p.grad-g).abs().max()) for p,g in zip(params,framework_gradients))
assert max_gradient_difference<1e-12
with torch.no_grad():
    for p in params:p-=.2*p.grad
optimizer.step()
framework_values=[net.hidden.weight.T,net.hidden.bias,net.output.weight.T,net.output.bias]
max_parameter_difference=max(float((p-q).abs().max().detach()) for p,q in zip(params,framework_values))
assert max_parameter_difference<1e-12
with torch.no_grad():
    updated_logits=scratch_trace(X,params)[2]
    assert torch.allclose(updated_logits,net(X),atol=1e-12,rtol=0)
    after_ce=float(checked_ce(net(X),y))
assert after_ce<before_ce
print('gradient maximum difference',max_gradient_difference)
print('one-update parameter maximum difference',max_parameter_difference)
print('CE before/after one SGD update',before_ce,after_ce)


net.eval()
# eval只切换层的行为，不关闭自动求导。
eval_logits=net(X)
assert eval_logits.requires_grad
with torch.no_grad():
    inference_logits=net(X)
assert not inference_logits.requires_grad
assert torch.allclose(eval_logits,inference_logits,atol=1e-12,rtol=0)
# 本模型只有Linear/Tanh，train/eval前向数值不变；有Dropout等时不可推广。
net.train()
assert torch.allclose(net(X),inference_logits,atol=1e-12,rtol=0)
with torch.no_grad():
    for size in [1,3,4]:
        pieces=[net(batch) for batch in X.split(size)]
        assert torch.allclose(torch.cat(pieces),net(X),atol=1e-12,rtol=0)
print('eval requires_grad',eval_logits.requires_grad,'no_grad requires_grad',inference_logits.requires_grad)
print('One-update equivalence on four training rows; no validation/test or generalization claim.')
print('PASS')
