"""第029节：初始化激活分布与过拟合诊断，自编离线CPU实验。
依赖本机Python>=3.10、torch>=2.0；运行：python lesson.py
种子29输入、30-34初始化方向、35训练、36验证、37模型；CPU float64。
输出5层激活统计与400步小模型训练/验证记录和PASS，无下载/云账号/付费服务。
绘图成品diagnostics.svg可直接打开；运行核心代码不依赖绘图库。安装耗时另计。
"""
import math
import copy
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
DTYPE=torch.float64
probe_X=torch.randn((128,16),generator=torch.Generator().manual_seed(29),dtype=DTYPE)
# 每层共享基础高斯方向，只改变尺度；不是独立抽三组方向。
base_weights=[torch.randn((16,16),generator=torch.Generator().manual_seed(30+i),dtype=DTYPE) for i in range(5)]
scales={'small':.01,'xavier':math.sqrt(2/(16+16)),'large':1.}
probe_results={}
probe_activations={}
with torch.no_grad():
    for name,scale in scales.items():
        h=probe_X
        records=[];activations=[]
        for layer,base in enumerate(base_weights,1):
            a=h@(base*scale)  # 零偏置；行向量W(in,out)
            h=torch.tanh(a)
            record={'layer':layer,'pre_std':float(a.std(correction=0)),
                    'activation_mean':float(h.mean()),'activation_std':float(h.std(correction=0)),
                    'saturation':float((h.abs()>.95).double().mean()),
                    'mean_local_derivative':float((1-h.square()).mean())}
            assert torch.isfinite(a).all() and torch.isfinite(h).all()
            records.append(record);activations.append(h.clone())
        probe_results[name]=records;probe_activations[name]=activations
        print('initialization',name,'sigma',scale,'layer1',records[0],'layer5',records[-1])
print('PyTorch',torch.__version__,'CPU float64')


def make_data(count,seed):
    g=torch.Generator().manual_seed(seed)
    x=2*torch.rand((count,2),generator=g,dtype=DTYPE)-1
    clean=((x[:,0]*x[:,1])<0).long()
    flip=torch.rand(count,generator=g,dtype=DTYPE)<.2
    return x,clean^flip.long(),flip
train_X,train_y,train_flip=make_data(24,35)
val_X,val_y,val_flip=make_data(160,36)
assert not set(map(tuple,train_X.tolist())) & set(map(tuple,val_X.tolist()))
# 两集合遵循同一机制；噪声概率同为.2，实际翻转比例可不同。
torch.manual_seed(37)
net=nn.Sequential(nn.Linear(2,32,dtype=DTYPE),nn.Tanh(),
                  nn.Linear(32,32,dtype=DTYPE),nn.Tanh(),nn.Linear(32,2,dtype=DTYPE))
assert sum(p.numel() for p in net.parameters())==1218
initial_state={k:v.detach().clone() for k,v in net.state_dict().items()}
optimizer=torch.optim.Adam(net.parameters(),lr=.03)
# 预声明：固定400步，逐步报告；以验证CE最小选检查点，同分取最早。
steps=400
history=[];best_ce=float('inf');best_step=None;best_state=None
@torch.no_grad()
def evaluate(model,x,y):
    model.eval()
    z=model(x)
    return {'ce':float(F.cross_entropy(z,y)),
            'accuracy':float((z.argmax(1)==y).double().mean())}


for step in range(steps+1):
    tr=evaluate(net,train_X,train_y)
    va=evaluate(net,val_X,val_y)
    history.append({'step':step,'train':tr,'validation':va})
    if va['ce']<best_ce:
        best_ce=va['ce'];best_step=step
        # 必须clone：不保存随之后续更新一起改变的浅引用。
        best_state={k:v.detach().clone() for k,v in net.state_dict().items()}
    if step in [0,10,50,100,200,400]:
        print('step',step,'train',tr,'validation',va)
    if step==steps:break
    net.train()
    optimizer.zero_grad(set_to_none=True)
    loss=F.cross_entropy(net(train_X),train_y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    optimizer.step()
selected_net=copy.deepcopy(net)
selected_net.load_state_dict(best_state)
selected_validation=evaluate(selected_net,val_X,val_y)
assert abs(selected_validation['ce']-best_ce)<1e-12
assert history[-1]['train']['ce']<history[10]['train']['ce']
assert history[-1]['validation']['ce']>best_ce+.5
print('selected checkpoint',best_step,'validation',selected_validation)
print('actual label flips train/validation',int(train_flip.sum()),int(val_flip.sum()))


final=history[-1]
ce_gap=final['validation']['ce']-final['train']['ce']
print('final CE gap',ce_gap)
print('Final and selected models have the same 1218-parameter architecture.')
print('Checkpoint chosen using validation CE, so this validation score is not an independent test.')
print('Initialization probe has no labels or fitting; training is a separate experiment.')
print('One fixed noisy synthetic run; no universal model-size, initializer or generalization claim.')
print('PASS')
