"""Extract causal patch representations without a teacher."""
import argparse
from PIL import Image
import torch
from .model import make_student, causal_check
from .data import transform
from .utils import atomic_save


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['repo','weights','checkpoint','image']:
        p.add_argument('--'+name,required=True)
    p.add_argument('--arch',default='dinov3_vits16')
    p.add_argument('--size',type=int,default=224)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='features.pt')
    p.add_argument('--check',action='store_true')
    a=p.parse_args(argv)
    model=make_student(a.repo,a.weights,a.arch,a.checkpoint).eval().to(a.device)
    with Image.open(a.image) as im:
        x=transform(a.size)(im.convert('RGB')).unsqueeze(0).to(a.device)
    if a.check:
        print(causal_check(model,x,atol=2e-4,rtol=2e-4))
    with torch.no_grad():
        h=model(x).cpu()
    atomic_save({'patch_tokens':h,'last_token':h[:,-1],'mean_tokens':h.mean(1)},a.output)
    print(f'{tuple(h.shape)} -> {a.output}')

if __name__=='__main__':
    main()
