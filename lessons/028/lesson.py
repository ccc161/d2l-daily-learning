"""第028节：反向计算图与梯度尺度，自编离线CPU实验。
依赖本机Python>=3.10、torch>=2.0；运行：python lesson.py
固定两条输入和17个参数，种子28备用；输出节点梯度、解析核对和深度探针结果。
CPU float64，无训练、无参数更新、无下载或云服务；安装耗时另计。
"""
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(28)  # 本课固定数值，不依赖随机采样
DTYPE=torch.float64
X=torch.tensor([[1.,-1.],[0.,2.]],dtype=DTYPE,requires_grad=True)
y=torch.tensor([1,0],dtype=torch.int64)
W1=torch.tensor([[.2,-.1,.3],[.4,.5,-.2]],dtype=DTYPE,requires_grad=True)
b1=torch.tensor([.1,-.2,.05],dtype=DTYPE,requires_grad=True)
W2=torch.tensor([[.3,-.1],[.2,.4],[-.5,.2]],dtype=DTYPE,requires_grad=True)
b2=torch.tensor([.05,-.05],dtype=DTYPE,requires_grad=True)
params=[W1,b1,W2,b2]
initial=[p.detach().clone() for p in params]
lam=.1
A=X@W1+b1
H=torch.tanh(A)
Z=H@W2+b2
L=F.cross_entropy(Z,y)  # mean CE，不额外除N或2
R=lam/2*(W1.square().sum()+W2.square().sum())  # 不惩罚偏置
J=L+R
nodes={'A':A,'H':H,'Z':Z,'L':L,'R':R}
for value in nodes.values():value.retain_grad()
# 每个实验是新图，仅反向一次；不需要retain_graph=True。
J.backward()
print('PyTorch',torch.__version__,'CPU float64; no training or parameter update')
print('L/R/J',float(L.detach()),float(R.detach()),float(J.detach()))
print('node shapes',{k:list(v.shape) for k,v in nodes.items()})
print('dJ/dL and dJ/dR',float(L.grad),float(R.grad))


with torch.no_grad():
    dZ=(Z.softmax(1)-F.one_hot(y,num_classes=2).to(DTYPE))/len(y)
    dH=dZ@W2.T
    dA=dH*(1-H.square())
    dW2=H.T@dZ+lam*W2
    db2=dZ.sum(0)
    dW1=X.T@dA+lam*W1
    db1=dA.sum(0)
    dX=dA@W1.T
    expected={'A':dA,'H':dH,'Z':dZ,'W1':dW1,'b1':db1,'W2':dW2,'b2':db2,'X':dX}
    actual={'A':A.grad,'H':H.grad,'Z':Z.grad,'W1':W1.grad,'b1':b1.grad,'W2':W2.grad,'b2':b2.grad,'X':X.grad}
    max_gradient_difference=max(float((actual[k]-expected[k]).abs().max()) for k in expected)
    for k in expected:
        assert actual[k].shape==expected[k].shape
        assert torch.isfinite(actual[k]).all()
        assert torch.allclose(actual[k],expected[k],atol=1e-12,rtol=0)
        print('gradient',k,'shape',list(actual[k].shape),'norm',float(actual[k].norm()))
assert float(L.grad)==1. and float(R.grad)==1.
assert max_gradient_difference<1e-12
print('maximum manual/autograd gradient difference',max_gradient_difference)


def linear_chain(gain,depth):
    x=torch.tensor(1.,dtype=DTYPE,requires_grad=True)
    values=[x]
    for _ in range(depth):
        out=values[-1]*gain
        out.retain_grad()
        values.append(out)
    values[-1].backward()  # 目标就是末端输出，上游梯度为1
    expected=gain**depth
    assert abs(float(x.grad)-expected)<=1e-12*max(abs(expected),1e-300)
    # 第k节点梯度应是后续depth-k个gain的乘积。
    for k,v in enumerate(values):
        assert torch.isfinite(v) and torch.isfinite(v.grad)
        assert abs(float(v.grad)-gain**(depth-k))<=1e-12*max(abs(gain**(depth-k)),1e-300)
    return {'gain':gain,'depth':depth,'input_gradient':float(x.grad),'output':float(values[-1].detach())}
chain_results=[]
for gain in [.5,1.,2.]:
    for depth in [1,10,40]:
        result=linear_chain(gain,depth);chain_results.append(result)
        print('linear chain',result)


sx=torch.tensor(0.,dtype=DTYPE,requires_grad=True)
sv=sx
sigmoid_derivatives=[]
for _ in range(10):
    sv=torch.sigmoid(sv)
    sigmoid_derivatives.append(float((sv*(1-sv)).detach()))
sv.backward()
product=1.
for derivative in sigmoid_derivatives:product*=derivative
assert abs(float(sx.grad)-product)<1e-18
assert 0<float(sx.grad)<=.25**10
print('ten sigmoid layers input gradient',float(sx.grad),'product',product)
print('All tested numbers finite: small/large gradients here are not underflow/overflow.')
print('Fixed differentiation probes only: no training, validation, independent test or convergence claim.')
print('PASS')
