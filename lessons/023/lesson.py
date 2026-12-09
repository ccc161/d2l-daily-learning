"""第023节：分类误差、交叉熵与错误分析，自编离线实验。
依赖：本机Python>=3.10、PyTorch>=2.0；运行：python lesson.py
输入：固定二类预测，无下载；输出：指标、混淆矩阵、错误ID和PASS。
CPU float64基线；安装耗时不计入40分钟，无GPU或云服务要求。
"""
import torch
import torch.nn.functional as F

torch.manual_seed(23)  # 输入完全固定，种子供扩展复现
torch.set_num_threads(1)
dtype = torch.float64
y = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
ids = torch.tensor([100, 101, 102, 103])
probabilities = {
    'A': [[.6,.4],[.4,.6],[.6,.4],[.6,.4]],
    'B': [[.9,.1],[.1,.9],[.9,.1],[.99,.01]],
    'C': [[.51,.49],[.49,.51],[.51,.49],[.49,.51]],
}
# log(p)是合法logits；softmax(log(p))=p。本例不是训练模型输出。
logits_by_name = {k:torch.tensor(v,dtype=dtype).log() for k,v in probabilities.items()}
print('PyTorch',torch.__version__,'CPU float64; synthetic validation predictions')


@torch.no_grad()
def measure(logits, targets, sample_ids):
    assert logits.ndim == 2 and len(logits) > 0
    n, classes = logits.shape
    assert targets.shape == (n,) and targets.dtype == torch.int64
    assert sample_ids.shape == (n,) and len(set(sample_ids.tolist())) == n
    assert torch.isfinite(logits).all()
    assert ((targets>=0)&(targets<classes)).all()
    losses = F.cross_entropy(logits, targets, reduction='none')
    pred = logits.argmax(1)
    wrong = pred != targets
    # 行=真实类别，列=预测类别
    cm = torch.bincount(targets*classes+pred,minlength=classes**2).reshape(classes,classes)
    support = cm.sum(1)
    recall = torch.where(support>0,cm.diag().double()/support.clamp_min(1),torch.nan)
    probs = logits.softmax(1)
    rows = [dict(id=int(sample_ids[i]),true=int(targets[i]),pred=int(pred[i]),
                 confidence=float(probs[i,pred[i]]),ce=float(losses[i]))
            for i in torch.where(wrong)[0].tolist()]
    return dict(ce=float(losses.mean()),error=float(wrong.double().mean()),
                accuracy=float((~wrong).double().mean()),confusion=cm,recall=recall,wrong=rows)

results = {k:measure(z,y,ids) for k,z in logits_by_name.items()}
for k,r in results.items():
    print(k,'CE=%.6f error=%.2f accuracy=%.2f'%(r['ce'],r['error'],r['accuracy']))
    print('confusion true rows / predicted columns',r['confusion'].tolist())
    print('wrong samples',r['wrong'])
assert results['A']['error']==results['B']['error']==.25
assert results['A']['ce']<results['B']['ce']
assert results['C']['error']<results['A']['error']
assert results['C']['ce']>results['A']['ce']


# 两种不同任务目标的教学比较；实际项目须在查看分数前选定规则。
# 假设类别错误代价相同：error优先，CE破同分。
selected_for_decisions = min(results,key=lambda k:(results[k]['error'],results[k]['ce'],k))
# 若预先确定任务是概率预测：CE优先，error破同分。
selected_for_probabilities = min(results,key=lambda k:(results[k]['ce'],results[k]['error'],k))
assert selected_for_decisions=='C' and selected_for_probabilities=='A'
print('decision objective ->',selected_for_decisions,'probability objective ->',selected_for_probabilities)
z = logits_by_name['B']
loss_sum,wrong_count,count = 0.,0,0
batch_means = []
for zb,yb in zip(z.split(3),y.split(3)):
    losses = F.cross_entropy(zb,yb,reduction='none')
    loss_sum += float(losses.sum())
    wrong_count += int((zb.argmax(1)!=yb).sum())
    count += len(yb)
    batch_means.append(float(losses.mean()))
assert abs(loss_sum/count-results['B']['ce'])<1e-12
assert wrong_count/count==results['B']['error']
incorrect_mean = sum(batch_means)/len(batch_means)
assert abs(incorrect_mean-results['B']['ce'])>.5
print('B sample-weighted CE=%.6f; incorrect equal-batch mean=%.6f'%(loss_sum/count,incorrect_mean))


imbalanced_y = torch.tensor([0]*9+[1],dtype=torch.int64)
majority_logits = torch.tensor([[2.,0.]]*10,dtype=dtype)
baseline = measure(majority_logits,imbalanced_y,torch.arange(10))
assert baseline['accuracy']==.9 and baseline['recall'][1]==0
print('majority baseline accuracy',baseline['accuracy'],'recall',baseline['recall'].tolist())
# 缺失类别的召回率未定义，应为NaN。
missing = measure(majority_logits[:2],imbalanced_y[:2],torch.arange(2))
assert torch.isnan(missing['recall'][1])
extreme = F.cross_entropy(torch.tensor([[-1000.,1000.]],dtype=dtype),torch.tensor([0]))
assert float(extreme)==2000. and torch.isfinite(extreme)
print('stable extreme-logit CE',float(extreme))
print('No training, calibration fit, independent test or population guarantee in this illustration.')
print('PASS')
