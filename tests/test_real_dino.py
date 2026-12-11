"""Optional real-checkpoint test: DINO_REPO and DINO_WEIGHTS must be supplied."""
import os
import pytest
import torch
from csd.model import make_pair, causal_check, next_loss


@pytest.mark.skipif(not (os.environ.get('DINO_REPO') and os.environ.get('DINO_WEIGHTS')),reason='requires official external checkpoint and checkout')
def test_official_model():
    teacher,student=make_pair(os.environ['DINO_REPO'],os.environ['DINO_WEIGHTS'],os.environ.get('DINO_ARCH','dinov3_vits16'))
    x=torch.randn(1,3,64,64)
    assert causal_check(student,x,atol=2e-4,rtol=2e-4)['future_max_abs_delta']>0
    with torch.no_grad(): y=teacher(x)
    h=student(x); assert h.shape==y.shape
    loss=next_loss(h,y); loss.backward()
    assert all(p.grad is None for p in teacher.parameters())
    assert any(p.grad is not None for p in student.parameters())

    student.eval()
    student.reference_hw = (4, 4)
    with torch.no_grad():
        first = student(x)
        taller = student(torch.cat((x, torch.randn_like(x)), dim=-2))
    assert taller.shape[1] == 2 * first.shape[1]
    torch.testing.assert_close(first, taller[:, :first.shape[1]], atol=2e-4, rtol=2e-4)
