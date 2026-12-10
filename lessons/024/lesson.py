"""第024节：分布偏移与泄漏，自编离线PyTorch实验。
依赖：本机Python>=3.10、torch>=2.0。运行：python lesson.py
输入固定，无下载；输出精确风险、分组泄漏/预处理/时点检查与PASS。
CPU float64基线，无需加速硬件、云账号或付费服务；安装另计时。
"""
import torch

torch.manual_seed(24)  # 输入固定，种子供扩展复现
torch.set_num_threads(1)
dtype = torch.float64
# 每个表为P(X,Y)，行X=0/1，列Y=0/1；不是混淆矩阵。
source = torch.tensor([[.45,.05],[.20,.30]],dtype=dtype)
def validate_joint(j):
    assert j.shape==(2,2) and torch.isfinite(j).all()
    assert (j>=0).all() and abs(float(j.sum())-1)<1e-12

def conditionals(j):
    validate_joint(j)
    px,py=j.sum(1),j.sum(0)
    assert (px>0).all() and (py>0).all()
    return px,py,j/px[:,None],j/py[None,:]

sx,sy,sy_given_x,sx_given_y=conditionals(source)
covariate = torch.tensor([.2,.8],dtype=dtype)[:,None]*sy_given_x
label = sx_given_y*torch.tensor([.2,.8],dtype=dtype)[None,:]
concept = torch.tensor([[.05,.45],[.30,.20]],dtype=dtype)
cx,cy,cy_given_x,cx_given_y=conditionals(covariate)
lx,ly,ly_given_x,lx_given_y=conditionals(label)
kx,ky,ky_given_x,kx_given_y=conditionals(concept)
assert not torch.allclose(sx,cx) and torch.allclose(sy_given_x,cy_given_x)
assert not torch.allclose(sy,ly) and torch.allclose(sx_given_y,lx_given_y)
assert torch.allclose(sx,kx) and not torch.allclose(sy_given_x,ky_given_x)
print('PyTorch',torch.__version__,'CPU float64; known synthetic distributions')
for name,j in [('source',source),('covariate',covariate),('label',label),('concept',concept)]:
    print(name,'joint',j.tolist())


# 固定分类器h(X)=X，错误单元格是(X=0,Y=1)和(X=1,Y=0)。
error_cells = torch.tensor([[0.,1.],[1.,0.]],dtype=dtype)
def risk(j):
    validate_joint(j)
    return float((j*error_cells).sum())
risks={name:risk(j) for name,j in [('source',source),('covariate',covariate),('label',label),('concept',concept)]}
# exact expectation：概率质量已包含权重，不再对4个格子取mean。
wx=cx/sx
wy=ly/sy
weighted_cov=float((source*wx[:,None]*error_cells).sum())
weighted_label=float((source*wy[None,:]*error_cells).sum())
assert abs(weighted_cov-risks['covariate'])<1e-12
assert abs(weighted_label-risks['label'])<1e-12
# 概念变化时X边际未变，X权重全1，无法修正条件规则变化。
wrong_concept_correction=float((source*(kx/sx)[:,None]*error_cells).sum())
assert abs(wrong_concept_correction-risks['concept'])>.4
print('fixed h(X)=X risks',risks)
print('covariate weights',wx.tolist(),'weighted risk',weighted_cov)
print('label weights',wy.tolist(),'weighted risk',weighted_label)
print('concept: X-only weighting gives',wrong_concept_correction,'target risk',risks['concept'])

def safe_ratio(target,original):
    assert target.shape==original.shape and (target>=0).all() and (original>=0).all()
    if ((target>0)&(original==0)).any():
        raise ValueError('target support missing from source')
    return torch.where(original>0,target/original.clamp_min(1e-300),torch.zeros_like(original))
try:
    safe_ratio(torch.tensor([.5,.5],dtype=dtype),torch.tensor([1.,0.],dtype=dtype))
except ValueError:
    print('support mismatch correctly rejected')
else:
    raise AssertionError('unsupported ratio accepted')


# 六个合成实体，各有两条完全重复记录。标签交替，仅用身份编码作最近邻。
groups=torch.arange(6).repeat_interleave(2)
features=(groups*10).double()[:,None]
labels=(groups%2).long()
def nearest_accuracy(train_idx,val_idx):
    distance=(features[val_idx,None,:]-features[train_idx][None,:,:]).square().sum(2)
    pred=labels[train_idx][distance.argmin(1)]
    return float((pred==labels[val_idx]).double().mean())
def overlap(train_idx,val_idx):
    return sorted(set(groups[train_idx].tolist())&set(groups[val_idx].tolist()))
record_train=torch.arange(0,12,2)
record_val=torch.arange(1,12,2)
group_train=torch.arange(6)  # 实体0、1、2的全部记录
group_val=torch.arange(6,12)  # 新实体3、4、5
assert overlap(record_train,record_val)==[0,1,2,3,4,5]
assert overlap(group_train,group_val)==[]
record_acc=nearest_accuracy(record_train,record_val)
group_acc=nearest_accuracy(group_train,group_val)
assert record_acc==1. and abs(group_acc-1/3)<1e-12
print('record split accuracy',record_acc,'shared groups',overlap(record_train,record_val))
print('group split accuracy',group_acc,'shared groups',overlap(group_train,group_val))
print('Only a duplicate-entity illustration, not a universal score-drop estimate.')


train_values=torch.tensor([0.,2.],dtype=dtype)
val_values=torch.tensor([100.,102.],dtype=dtype)
train_mean=train_values.mean()
leaked_mean=torch.cat([train_values,val_values]).mean()
assert float(train_mean)==1. and float(leaked_mean)==51.
# 只有训练集fit；验证/测试只能使用冻结的训练统计量transform。
transformed_val=val_values-train_mean
assert transformed_val.tolist()==[99.,101.]
print('train-only mean',float(train_mean),'leaked full-data mean',float(leaked_mean))
# 合成特征可用时刻；预测时刻之后的信息不能用于该次预测。
prediction_time=10
available_at={'age_at_request':2,'past_count':9,'final_outcome':12}
forbidden=sorted(k for k,t in available_at.items() if t>prediction_time)
assert forbidden==['final_outcome']
print('unavailable at prediction time',forbidden)
print('Known distributions demonstrate assumptions; unlabeled drift alone cannot identify every shift.')
print('PASS')
