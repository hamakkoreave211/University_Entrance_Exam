"""NekoOCR prototype. Full teacher CTC vocabulary, compact quantization-ready network.
No data, model weights, or inference claims are included in this module."""
import torch
from torch import nn
from torch.nn import functional as F
class Conv(nn.Sequential):
 def __init__(self,a,b,k=3,stride=(1,1),groups=1):
  super().__init__(nn.Conv2d(a,b,k,stride,k//2,groups=groups,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
class DS(nn.Sequential):
 def __init__(self,a,b,stride=(1,1)):
  super().__init__(Conv(a,a,3,stride,a),Conv(a,b,1))
class Recognition(nn.Module):
 """Input BGR normalized 3x48xW; output W/8 CTC frames and all 18,710 labels."""
 def __init__(self,vocab=18710,rank=32):
  super().__init__()
  self.body=nn.Sequential(Conv(3,16,3,(2,2)),DS(16,24,(2,2)),DS(24,32,(2,2)),DS(32,48,(2,1)),DS(48,64),DS(64,64),DS(64,64))
  self.context=nn.Sequential(nn.Conv1d(64,64,5,padding=2,groups=64,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.Conv1d(64,64,1,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True))
  self.factor=nn.Linear(64,rank,bias=False);self.classifier=nn.Linear(rank,vocab)
  with torch.no_grad():self.classifier.bias.zero_();self.classifier.bias[0]=2.
 def forward(self,x):
  z=self.body(x).mean(dim=2);z=z+self.context(z)
  return self.classifier(self.factor(z.transpose(1,2)))
class Detection(nn.Module):
 """Input BGR ImageNet-normalized page; output full-size teacher probability logits."""
 def __init__(self):
  super().__init__()
  self.stem=Conv(3,16,3,(2,2))
  self.body=nn.Sequential(DS(16,24,(2,2)),DS(24,32),DS(32,48),DS(48,48),DS(48,48))
  self.fuse=nn.Sequential(DS(64,24),DS(24,24))
  self.out=nn.Conv2d(24,1,1)
 def forward(self,x):
  a=self.stem(x);b=F.interpolate(self.body(a),size=a.shape[-2:],mode='bilinear',align_corners=False)
  return F.interpolate(self.out(self.fuse(torch.cat((a,b),1))),size=x.shape[-2:],mode='bilinear',align_corners=False)
