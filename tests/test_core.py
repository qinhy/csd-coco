from copy import deepcopy
import json
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from csd.model import enable_causal_attention, PatchEncoder, next_loss, causal_check, make_student
from csd.train import lr_at, main as train_main, student_features
from csd.probe import mean_ap
from PIL import Image


class Attention(nn.Module):
    def __init__(self, d=16):
        super().__init__(); self.num_heads=4
        self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
    def apply_rope(self,q,k,rope):
        # Simple test hook; real upstream RoPE is preserved by the patch.
        return q,k
    def compute_attention(self,qkv,attn_bias=None,rope=None):
        b,n,d3=qkv.shape; d=d3//3
        q,k,v=qkv.reshape(b,n,3,self.num_heads,d//self.num_heads).unbind(2)
        q,k,v=(t.transpose(1,2) for t in (q,k,v))
        return F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(b,n,d)
    def forward(self,x,rope=None):
        return self.proj(self.compute_attention(self.qkv(x), rope=rope))
    def forward_list(self,xs,rope=None):
        return [self.forward(x, rope=rope) for x in xs]


class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.attn=Attention(); self.norm=nn.LayerNorm(16)
    def forward(self,x,rope=None):
        return x+self.attn.forward_list([self.norm(x)], rope=rope)[0]


class TinyViT(nn.Module):
    patch_size = 16
    n_storage_tokens = 4

    def __init__(self):
        super().__init__(); self.patch_embed=nn.Conv2d(3,16,16,16)
        self.prefix=nn.Parameter(torch.randn(1,5,16)); self.blocks=nn.ModuleList([Block(),Block()])
        self.norm=nn.LayerNorm(16)
        self.rope_embed = nn.Module()
        self.rope_embed.register_buffer("periods", torch.ones(1))

    def prepare_tokens_with_masks(self, im):
        patches = self.patch_embed(im)
        x = patches.flatten(2).transpose(1, 2)
        return torch.cat([self.prefix.expand(len(x), -1, -1), x], 1), patches.shape[-2:]

    def forward_features(self,im):
        x, _ = self.prepare_tokens_with_masks(im)
        for b in self.blocks: x=b(x)
        return {'x_norm_patchtokens':self.norm(x[:,5:])}


def test_causal_and_parameter_preservation():
    torch.manual_seed(1)
    teacher=TinyViT().eval(); student=deepcopy(teacher)
    before={k:v.clone() for k,v in student.state_dict().items()}
    enable_causal_attention(student)
    assert before.keys()==student.state_dict().keys()
    for k,v in student.state_dict().items(): torch.testing.assert_close(v,before[k])
    x=torch.randn(2,3,32,48)
    result=causal_check(PatchEncoder(student),x)
    assert result['future_max_abs_delta']>0
    changed=x.clone(); changed[:,:,16:,:]+=3
    assert not torch.allclose(PatchEncoder(teacher)(x)[:,:3],PatchEncoder(teacher)(changed)[:,:3])
    assert student.blocks[0].attn.compute_attention.__self__ is student.blocks[0].attn


def test_loss_shift_and_gradient():
    y=torch.randn(2,5,8,requires_grad=True)
    h=torch.cat([y.detach()[:,1:],torch.zeros(2,1,8)],1).requires_grad_(True)
    loss=next_loss(h,y); torch.testing.assert_close(loss,torch.tensor(-1.))
    loss.backward(); assert y.grad is None and h.grad is not None
    assert torch.count_nonzero(h.grad[:,-1])==0


def test_schedule_and_ap():
    assert lr_at(0,10,2,1.,.1)==.5
    assert lr_at(1,10,2,1.,.1)==1.
    assert abs(lr_at(9,10,2,1.,.1)-.1)<1e-8
    assert mean_ap(torch.tensor([[3.],[2.],[1.]]),torch.tensor([[1.],[1.],[0.]]))==1.
    assert mean_ap(torch.zeros(4,1),torch.tensor([[1.],[0.],[1.],[0.]]))==.5


def test_stacked_features_exclude_crop_boundaries():
    images = torch.arange(1, 17, dtype=torch.float32).reshape(4, 1, 2, 2)
    features = student_features(
        lambda stacked: stacked.flatten(2).transpose(1, 2), images, 2
    )
    torch.testing.assert_close(features, images.flatten(2).transpose(1, 2))
    h = features.expand(-1, -1, 2).clone().requires_grad_()
    y = torch.zeros_like(h)
    y[..., 0] = 1
    next_loss(h, y).backward()
    assert torch.count_nonzero(h.grad[:, :-1])
    assert torch.count_nonzero(h.grad[:, -1]) == 0


@pytest.mark.parametrize("reference_hw,crops", [(None, 1), ((2, 3), 1), ((2, 3), 2), ((2, 3), 8)])
def test_training_and_resume(tmp_path,monkeypatch,reference_hw,crops):
    import csd.train as tr
    torch.set_num_threads(1)
    def pair(*args):
        t=TinyViT().eval().requires_grad_(False)
        s=enable_causal_attention(deepcopy(t).requires_grad_(True))
        return PatchEncoder(t),PatchEncoder(s)
    monkeypatch.setattr(tr,'make_pair',pair)
    for split,n in [('train2017',4*crops+1),('val2017',crops+1)]:
        folder=tmp_path/split; folder.mkdir()
        for i in range(n):
            Image.new('RGB',(40,40),(i*20 % 256,100,100)).save(folder/f'{i}.jpg')
    out=tmp_path/'out'
    args=['--coco',str(tmp_path),'--repo','unused','--weights','unused','--output',str(out),'--size','32','--epochs','1','--batch-size','2','--workers','0','--accum','3','--device','cpu','--warmup','0','--no-augment']
    if reference_hw is not None:
        args += ['--reference-hw', *map(str, reference_hw)]
    if crops > 1:
        teacher, initial = pair()
        init_path = tmp_path / 'init.pt'
        torch.save({'student': initial.state_dict(), 'step': 123}, init_path)
        args += ['--images-per-sequence', str(crops)]
        train_main(args + ['--init-from', str(init_path)])
    else:
        train_main(args)
    ck=torch.load(out/'last.pt',weights_only=True)
    assert ck['epoch']==1 and ck['step']==1 and (out/'best.pt').exists()
    train_main(args+['--resume',str(out/'last.pt')])
    baseline, final = map(json.loads, (out/'metrics.jsonl').read_text().splitlines())
    assert ('single_next_cos' in baseline) == ('single_next_cos' in final) == (crops > 1)
    monkeypatch.setattr("csd.model.load_dinov3", lambda *args: TinyViT())
    model = make_student("unused", "unused", "unused", out / "best.pt")
    assert model.reference_hw == reference_hw
    assert model(torch.randn(1, 3, 32, 48)).shape == (1, 6, 16)
