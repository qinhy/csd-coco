"""Frozen multi-label COCO linear probe: original, mask-only, or distilled."""
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from .data import CocoLabels
from .model import make_student
from .utils import seed_all, atomic_save


@torch.no_grad()
def extract(model, data, device, pooling):
    xs, ys=[],[]
    for images, labels in data:
        h=model(images.to(device))
        x=h.mean(1) if pooling=='mean' else h[:,-1]
        xs.append(x.float().cpu()); ys.append(labels)
    return torch.cat(xs), torch.cat(ys)


def mean_ap(logits, targets):
    # Non-interpolated image-level AP; ties grouped at the same score.
    ap=[]
    for s,t in zip(logits.T,targets.T):
        positives=t.sum()
        if not positives:
            continue
        scores, idx=s.sort(descending=True)
        y=t[idx]
        ends=torch.cat([scores[:-1]!=scores[1:],torch.ones(1,dtype=torch.bool,device=s.device)])
        tp=y.cumsum(0)[ends]
        ranks=torch.arange(1,len(y)+1,device=s.device)[ends]
        delta=torch.diff(tp,prepend=tp.new_zeros(1))
        ap.append(((tp/ranks)*delta).sum()/positives)
    return torch.stack(ap).mean().item() if ap else float('nan')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['repo','weights','coco']:
        p.add_argument('--'+n,required=True)
    p.add_argument('--arch',default='dinov3_vits16')
    p.add_argument('--mode',choices=['original','mask-only','distilled'],default='distilled')
    p.add_argument('--checkpoint')
    p.add_argument('--pooling',choices=['mean','last'],default='mean')
    p.add_argument('--size',type=int,default=224)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--train-limit',type=int,default=0)
    p.add_argument('--val-limit',type=int,default=0)
    p.add_argument('--output',default='probe.pt')
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    a=p.parse_args(argv)
    if (a.mode=='distilled') != bool(a.checkpoint):
        p.error('--checkpoint is required only for distilled mode')
    seed_all(a.seed)
    model=make_student(a.repo,a.weights,a.arch,a.checkpoint,causal=a.mode!='original').eval().requires_grad_(False).to(a.device)
    train=CocoLabels(a.coco,'train2017',a.size,a.train_limit)
    val=CocoLabels(a.coco,'val2017',a.size,a.val_limit)
    if train.category_ids!=val.category_ids:
        raise ValueError('Category mismatch')
    def dl(d):
        return DataLoader(d,batch_size=a.batch_size,num_workers=a.workers,shuffle=False)
    x,y=extract(model,dl(train),a.device,a.pooling)
    vx,vy=extract(model,dl(val),a.device,a.pooling)
    del model
    head=nn.Linear(x.shape[-1],y.shape[-1]).to(a.device)
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr)
    # Reset seed so all probe modes use identical shuffles/head initialization.
    seed_all(a.seed)
    head.reset_parameters()
    batches=DataLoader(TensorDataset(x,y),batch_size=256,shuffle=True,generator=torch.Generator().manual_seed(a.seed))
    for epoch in range(a.epochs):
        for z,t in batches:
            loss=F.binary_cross_entropy_with_logits(head(z.to(a.device)),t.to(a.device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        logits=torch.cat([head(z.to(a.device)).cpu() for z in vx.split(1024)])
    score=mean_ap(logits,vy)
    result={'mode':a.mode,'pooling':a.pooling,'image_level_map':score,'classes':len(train.category_ids),'train_images':len(x),'val_images':len(vx)}
    print(json.dumps(result,indent=2))
    atomic_save({'head':head.state_dict(),'category_ids':train.category_ids,'metrics':result,'config':vars(a)},a.output)

if __name__=='__main__':
    main()
