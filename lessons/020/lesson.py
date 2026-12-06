"""第020节：稳定交叉熵与Fashion-MNIST小批量。CPU小规模自编实验。
依赖torch>=2.0，无需torchvision。默认完全离线：python lessons/020/lesson.py。
真实数据：python lessons/020/lesson.py --data fashion --download。
缓存默认data/fashion-mnist；后续去掉--download。数据不入Git。
读取官方测试集前16条，仅检查加载契约，不训练或调参；首批8条。
"""
# 用logits和整数类别计算交叉熵
import torch
import torch.nn.functional as F
from pathlib import Path

torch.manual_seed(42)
torch.set_num_threads(1)
dtype = torch.float64
logits = torch.tensor([[2., 1., 0.], [0., 1., 2.]], dtype=dtype, requires_grad=True)
targets = torch.tensor([0, 1], dtype=torch.int64)
assert logits.shape == (2, 3) and targets.shape == (2,)
per_example = F.cross_entropy(logits, targets, reduction="none")
manual = torch.logsumexp(logits, dim=1)-logits[torch.arange(2), targets]
assert torch.allclose(per_example, manual)
mean_loss = per_example.mean()
mean_loss.backward()
expected_grad = (logits.detach().softmax(dim=1)-F.one_hot(targets,3).to(dtype))/2
assert torch.allclose(logits.grad, expected_grad)
print("PyTorch", torch.__version__, "device cpu")
print("per-example CE", [round(v, 6) for v in per_example.tolist()])
print("mean CE", round(mean_loss.item(), 6))


# 概率下溢反例与稳定log概率
extreme = torch.tensor([[1000., 0., -1000.], [0., -1000., 1000.]], dtype=dtype)
extreme_targets = torch.tensor([2, 2], dtype=torch.int64)
probabilities = extreme.softmax(dim=1)
naive_losses = -probabilities[torch.arange(2), extreme_targets].log()
stable_losses = F.cross_entropy(extreme, extreme_targets, reduction="none")
log_probs = F.log_softmax(extreme, dim=1)
assert not torch.isfinite(naive_losses[0])
assert torch.isfinite(stable_losses).all()
assert torch.allclose(stable_losses, -log_probs[torch.arange(2), extreme_targets])
assert torch.allclose(stable_losses, torch.tensor([2000., 0.], dtype=dtype))
shift = torch.tensor([[10000.], [-10000.]], dtype=dtype)
assert torch.allclose(F.cross_entropy(extreme+shift, extreme_targets, reduction="none"), stable_losses)
wrong_double_softmax = F.cross_entropy(probabilities, extreme_targets, reduction="none")
assert not torch.allclose(wrong_double_softmax, stable_losses)
print("naive softmax then log", naive_losses.tolist())
print("stable CE", stable_losses.tolist())
print("wrong probability-as-logits CE", [round(v,6) for v in wrong_double_softmax.tolist()])


# 本地Fashion缓存读取与明确的离线替代
import gzip
import struct
import hashlib
import urllib.request
from torch.utils.data import TensorDataset, DataLoader

FILES = {
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
BASE_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

def read_idx_prefix(image_path, label_path, limit=16):
    if limit < 1:
        raise ValueError("limit must be positive")
    with gzip.open(image_path, "rb") as fi, gzip.open(label_path, "rb") as fl:
        image_header, label_header = fi.read(16), fl.read(8)
        if len(image_header)!=16 or len(label_header)!=8:
            raise ValueError("truncated IDX header")
        magic, count, height, width = struct.unpack(">IIII", image_header)
        label_magic, label_count = struct.unpack(">II", label_header)
        if magic!=2051 or label_magic!=2049 or count!=label_count or count<1 or (height,width)!=(28,28):
            raise ValueError("invalid Fashion IDX metadata")
        n = min(limit, count)
        pixels, labels = fi.read(n*28*28), fl.read(n)
        if len(pixels)!=n*28*28 or len(labels)!=n:
            raise ValueError("truncated IDX prefix")
    images = torch.frombuffer(bytearray(pixels), dtype=torch.uint8).clone().reshape(n,1,28,28).float()/255
    targets = torch.frombuffer(bytearray(labels), dtype=torch.uint8).clone().long()
    if not ((targets>=0)&(targets<10)).all():
        raise ValueError("class index outside 0..9")
    return images, targets

def fashion_prefix(cache_root, download=False):
    cache_root = Path(cache_root)
    if download:
        cache_root.mkdir(parents=True, exist_ok=True)
    for name, checksum in FILES.items():
        path = cache_root/name
        if not path.exists():
            if not download:
                raise FileNotFoundError("Fashion cache missing; use --download or --data synthetic")
            # 官方公开数据，无需账号。首次约4.4MB，以后复用缓存。
            with urllib.request.urlopen(BASE_URL+name, timeout=30) as response:
                data = response.read(8_000_001)
            if len(data)>8_000_000 or hashlib.md5(data).hexdigest()!=checksum:
                raise ValueError("download checksum mismatch")
            temporary = path.with_suffix(path.suffix+".partial")
            temporary.write_bytes(data)
            temporary.replace(path)
        if hashlib.md5(path.read_bytes()).hexdigest()!=checksum:
            raise ValueError("cached checksum mismatch; inspect cache before retry")
    return read_idx_prefix(cache_root/"t10k-images-idx3-ubyte.gz",
                           cache_root/"t10k-labels-idx1-ubyte.gz")

def synthetic_prefix():
    # 仅形状/类型替代，不是Fashion图像，标签也不代表真实服饰。
    images = torch.rand((16,1,28,28), generator=torch.Generator().manual_seed(42))
    targets = torch.arange(16, dtype=torch.int64)%10
    return images, targets

import argparse
parser = argparse.ArgumentParser(description="020: stable CE and a local image batch")
parser.add_argument("--data", choices=["synthetic","fashion"], default="synthetic")
parser.add_argument("--cache-root", default="data/fashion-mnist")
parser.add_argument("--download", action="store_true")
args = parser.parse_args()
MODE, CACHE_ROOT, ALLOW_DOWNLOAD = args.data, Path(args.cache_root), args.download

if MODE == "fashion":
    images, labels = fashion_prefix(CACHE_ROOT, download=ALLOW_DOWNLOAD)
    data_source = "Fashion-MNIST official test prefix (inspection only; no training)"
else:
    images, labels = synthetic_prefix()
    data_source = "synthetic shape-only substitute; NOT Fashion-MNIST"
loader = DataLoader(TensorDataset(images, labels), batch_size=8, shuffle=False, num_workers=0)
xb, yb = next(iter(loader))
assert xb.shape == (8,1,28,28) and xb.dtype == torch.float32
assert yb.shape == (8,) and yb.dtype == torch.int64
assert (xb>=0).all() and (xb<=1).all() and ((yb>=0)&(yb<10)).all()
flat = xb.flatten(start_dim=1)
assert flat.shape == (8,784)
# 未训练的固定小权重只核对输入/损失契约，不报告模型表现。
weights = 0.01*torch.randn((784,10), generator=torch.Generator().manual_seed(43))
batch_logits = flat@weights
batch_ce = F.cross_entropy(batch_logits, yb)
assert batch_logits.shape == (8,10) and torch.isfinite(batch_ce)
print("data source:", data_source)
print("batch image shape/dtype", tuple(xb.shape), str(xb.dtype))
print("batch target shape/dtype", tuple(yb.shape), str(yb.dtype))
print("label IDs", yb.tolist())
if MODE == "fashion":
    print("class names", [CLASS_NAMES[i] for i in yb.tolist()])
print("flattened/logits shapes", tuple(flat.shape), tuple(batch_logits.shape))
print("untrained contract-check batch CE", round(batch_ce.item(),6))
print("PASS")
