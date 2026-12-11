"""Single-device or torchrun training with epoch-boundary resumability."""
import argparse
from contextlib import nullcontext
from itertools import chain
import json
import math
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torch.nn import functional as F
from .model import make_pair, next_loss, causal_check
from .data import CocoImages
from .utils import setup, seed_all, atomic_save, unwrap


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--coco', required=True)
    p.add_argument('--repo', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--arch', default='dinov3_vits16', choices=['dinov3_vits16','dinov3_vits16plus','dinov3_vitb16','dinov3_vitl16'])
    p.add_argument('--output', default='runs/csd')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=32, help='sequences per device')
    p.add_argument('--images-per-sequence', type=int, default=1,
                   help='COCO crops stacked vertically in each student sequence')
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--size', type=int, default=224)
    p.add_argument('--reference-hw', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'),
                   help='Enable fixed-reference student RoPE using this grid in patches')
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--min-lr', type=float, default=1e-6)
    p.add_argument('--weight-decay', type=float, default=.05)
    p.add_argument('--warmup', type=int, default=500, help='optimizer update groups')
    p.add_argument('--clip', type=float, default=1.)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    p.add_argument('--amp', choices=['auto','bf16','fp16','off'], default='auto')
    checkpoint = p.add_mutually_exclusive_group()
    checkpoint.add_argument('--resume', help='path to last.pt')
    checkpoint.add_argument('--init-from', help='initialize student weights and start a new run')
    p.add_argument('--train-limit', type=int, default=0)
    p.add_argument('--val-limit', type=int, default=0)
    p.add_argument('--log-every', type=int, default=50)
    p.add_argument('--no-augment', action='store_true')
    return p


def amp_settings(device, option):
    if option == 'auto':
        option = ('bf16' if torch.cuda.is_bf16_supported() else 'fp16') if device.type == 'cuda' else 'off'
    if option == 'fp16' and device.type != 'cuda':
        raise ValueError('fp16 requires CUDA; use off or bf16')
    if option == 'bf16' and device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise ValueError('CUDA device does not support bf16')
    dtype = torch.bfloat16 if option == 'bf16' else torch.float16
    return option, lambda: torch.autocast(device_type=device.type, dtype=dtype, enabled=option!='off')


def loader(dataset, a, device, sampler=None, train=False, seed=0, *, images_per_sequence=1):
    return DataLoader(dataset, batch_size=a.batch_size * images_per_sequence, shuffle=train and sampler is None,
                      sampler=sampler, num_workers=a.workers, pin_memory=device.type=='cuda',
                      drop_last=train, generator=torch.Generator().manual_seed(seed))


def student_features(student, images, images_per_sequence):
    """Return one feature sequence per crop, preserving context in the student forward."""
    if images_per_sequence == 1:
        return student(images)
    count, channels, height, width = images.shape
    stacked = (images.reshape(-1, images_per_sequence, channels, height, width)
               .transpose(1, 2).reshape(-1, channels, images_per_sequence * height, width))
    features = student(stacked)
    # Splitting by crop before shifting excludes the artificial boundary targets.
    return features.reshape(count, -1, features.shape[-1])


def lr_at(step, total, warmup, high, low):
    warmup = min(warmup, max(total-1, 0))
    if step < warmup:
        return high * (step+1)/warmup
    progress = min(1., (step-warmup)/max(1, total-warmup-1))
    return low + (high-low)*.5*(1+math.cos(math.pi*progress))


def reduce_stats(values, device):
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(t)
    return t.tolist()


@torch.no_grad()
def validate(teacher, student, data, device, autocast, images_per_sequence=1):
    teacher.eval(); student.eval()
    sums = torch.zeros(4, dtype=torch.float64, device=device)
    for images in data:
        images = images.to(device, non_blocking=True)
        with autocast():
            y = teacher(images)
            h = student_features(student, images, images_per_sequence)
        y, h = y.float(), h.float()
        shifted = F.cosine_similarity(h[:, :-1], y[:, 1:], dim=-1)
        same = F.cosine_similarity(h[:, :-1], y[:, :-1], dim=-1)
        # Noncausal oracle-context neighbor diagnostic, NOT a causal baseline.
        neighbor = F.cosine_similarity(y[:, :-1], y[:, 1:], dim=-1)
        sums += torch.stack([shifted.sum(), same.sum(), neighbor.sum(), shifted.new_tensor(shifted.numel())]).double()
    if dist.is_initialized():
        dist.all_reduce(sums)
    v = sums.tolist()
    if not v[3]:
        raise ValueError('Empty validation dataset')
    return dict(next_cos=v[0]/v[3], same_cos=v[1]/v[3], teacher_neighbor_cos=v[2]/v[3])


def validate_lengths(teacher, student, long_loader, single_loader, device, autocast,
                     images_per_sequence):
    metrics = validate(teacher, student, long_loader, device, autocast, images_per_sequence)
    if single_loader is not None:
        single = validate(teacher, student, single_loader, device, autocast)
        metrics.update({f'single_{name}': value for name, value in single.items()})
    return metrics


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.reference_hw is not None and min(a.reference_hw) <= 0:
        p.error('--reference-hw dimensions must be positive')
    if a.images_per_sequence < 1:
        p.error('--images-per-sequence must be positive')
    if a.images_per_sequence > 1 and a.reference_hw is None:
        p.error('--images-per-sequence greater than one requires --reference-hw')
    if a.size < 32 or a.size % 16 or min(a.epochs,a.batch_size,a.accum,a.log_every) < 1 or a.workers < 0 or min(a.train_limit,a.val_limit,a.warmup)<0 or not 0 <= a.min_lr <= a.lr or a.lr <= 0 or a.clip < 0 or a.weight_decay < 0:
        raise ValueError('Invalid hyperparameters; size must be a multiple of 16 and >=32')
    device, rank, world = setup(a.device)
    try:
        run(a, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(a, device, rank, world):
    seed_all(a.seed)
    if device.type == 'cuda':
        torch.set_float32_matmul_precision('high')
    amp, autocast = amp_settings(device, a.amp)
    out = Path(a.output)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        if not a.resume and (out/'last.pt').exists():
            raise FileExistsError(f'{out}/last.pt exists: use --resume or another output')
    train = CocoImages(a.coco, 'train2017', a.size, not a.no_augment, a.train_limit)
    val = CocoImages(a.coco, 'val2017', a.size, False, a.val_limit)
    train_sampler = DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=a.seed, drop_last=True) if world>1 else None
    crops = a.images_per_sequence
    val_sequences = len(val) // crops
    if val_sequences == 0:
        raise ValueError('Validation needs at least one complete sequence; increase val-limit')
    if world > 1 or crops > 1:
        # Keep complete sequences together and evaluate each sequence once across ranks.
        indices = list(chain.from_iterable(range(i * crops, (i + 1) * crops)
                                           for i in range(rank, val_sequences, world)))
        val = Subset(val, indices)
    vloader = loader(val, a, device, images_per_sequence=crops)
    single_vloader = loader(val, a, device) if crops > 1 else None
    n_batches = len(loader(train, a, device, train_sampler, True, images_per_sequence=crops))
    if n_batches == 0:
        raise ValueError('No full training batch; reduce batch size or increase train-limit')
    updates = math.ceil(n_batches/a.accum)
    teacher, student = make_pair(a.repo, a.weights, a.arch)
    if a.reference_hw is not None:
        student.reference_hw = tuple(a.reference_hw)
    if a.init_from:
        weights = torch.load(a.init_from, map_location='cpu', weights_only=True)
        student.load_state_dict(weights['student'] if 'student' in weights else weights)
        del weights
    teacher.to(device); student.to(device)
    # Validate the patched path before spending training compute. Use FP32.
    if rank == 0:
        sample = torch.randn(1,3,a.size,a.size,device=device)
        print('causal check:', causal_check(student, sample, atol=2e-4, rtol=2e-4), flush=True)
    if world>1:
        student = DDP(student, device_ids=[device.index] if device.type=='cuda' else None,
                      find_unused_parameters=True, broadcast_buffers=False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler('cuda', enabled=amp=='fp16')
    config = vars(a).copy() | {'world_size':world, 'resolved_amp':amp, 'updates_per_epoch':updates}
    start, step, best = 0, 0, -float('inf')
    if a.resume:
        state = torch.load(a.resume, map_location='cpu', weights_only=True)
        # Fixed horizon and batch layout are needed for schedule/sampler continuity.
        keys = ['arch','size','epochs','batch_size','accum','seed','lr','min_lr','weight_decay','warmup','clip','train_limit','val_limit','no_augment','world_size','resolved_amp','updates_per_epoch']
        changed = [k for k in keys if config[k]!=state['config'][k]]
        if config['reference_hw'] != state['config'].get('reference_hw'):
            changed.append('reference_hw')
        if crops != state['config'].get('images_per_sequence', 1):
            changed.append('images_per_sequence')
        if changed:
            raise ValueError(f'Resume configuration mismatch: {changed}')
        unwrap(student).load_state_dict(state['student'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        start, step, best = state['epoch'], state['step'], state['best']
    if rank == 0:
        (out/'config.json').write_text(json.dumps(config, indent=2))
        print(f'{len(train)} train images | {world} device(s) | {amp} | {updates} updates/epoch', flush=True)
    if start == 0:
        baseline = validate_lengths(teacher, unwrap(student), vloader, single_vloader,
                                    device, autocast, crops)
        if rank==0:
            label = 'initialized student baseline' if a.init_from else 'untrained causal baseline'
            print(f'{label}:', baseline, flush=True)
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps({'epoch':0, **baseline})+'\n')
    for epoch in range(start, a.epochs):
        t0 = time.time()
        seed_all(a.seed + 100003*epoch + rank)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        data = loader(train, a, device, train_sampler, True, a.seed+100003*epoch+rank,
                      images_per_sequence=crops)
        student.train(); teacher.eval()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros((),device=device)
        for i, images in enumerate(data):
            images = images.to(device, non_blocking=True)
            group_start = (i//a.accum)*a.accum
            group_size = min(a.accum, n_batches-group_start)
            boundary = (i+1)%a.accum==0 or i+1==n_batches
            sync = student.no_sync() if world>1 and not boundary else nullcontext()
            with sync:
                with torch.no_grad(), autocast():
                    y = teacher(images)
                with autocast():
                    h = student_features(student, images, crops)
                loss = next_loss(h, y)
                scaler.scale(loss/group_size).backward()
            running += loss.detach()
            if boundary:
                lr = lr_at(step, updates*a.epochs, a.warmup, a.lr, a.min_lr)
                for g in optimizer.param_groups:
                    g['lr'] = lr
                scaler.unscale_(optimizer)
                if a.clip:
                    torch.nn.utils.clip_grad_norm_(student.parameters(), a.clip)
                scaler.step(optimizer); scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if rank == 0 and step%a.log_every==0:
                    print(f'epoch={epoch+1} step={step} next_cos={-loss.item():.4f} lr={lr:.3g}', flush=True)
        loss_sum, count = reduce_stats([running.item(), n_batches], device)
        metrics = validate_lengths(teacher, unwrap(student), vloader, single_vloader,
                                   device, autocast, crops)
        score = metrics['next_cos']
        improved = score > best
        best = max(best, score)
        if rank == 0:
            record = {'epoch':epoch+1,'step':step,'train_next_cos':-loss_sum/count, **metrics,'seconds':round(time.time()-t0,1)}
            print(json.dumps(record), flush=True)
            state = dict(student=unwrap(student).state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epoch=epoch+1, step=step, best=best, config=config)
            atomic_save(state, out/'last.pt')
            if improved:
                atomic_save({'student':state['student'],'config':config,'epoch':epoch+1,'next_cos':score},out/'best.pt')
            with (out/'metrics.jsonl').open('a') as f:
                f.write(json.dumps(record)+'\n')
        if world>1:
            dist.barrier()

if __name__ == '__main__':
    main()
