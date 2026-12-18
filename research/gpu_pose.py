"""Data-free E12 camera stress test. Batched differentiable landmark fitting."""
import argparse
import csv
import itertools
import json
import platform
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
import torch

from .bench_geometry import case
from .register import B, KEEP, pose


def rotations(a):
    x,y,z = a.unbind(-1)
    cx,cy,cz = x.cos(),y.cos(),z.cos()
    sx,sy,sz = x.sin(),y.sin(),z.sin()
    return torch.stack([cy*cz, sx*sy*cz-cx*sz, cx*sy*cz+sx*sz,
                        cy*sz, sx*sy*sz+cx*cz, cx*sy*sz-sx*cz,
                        -sy, sx*cy, cx*cy],dim=-1).reshape(*x.shape,3,3)


def solve(device, quick):
    keys = list(itertools.product(range(3),[0,1],[0,1],[-10,0,10]))
    if quick:
        keys = keys[:3]
    starts,steps = (2,30) if quick else (10,600)
    inputs = []
    for seed,mismatch,noise,yaw in keys:
        ctrl,tpl,eps = case(seed)
        camera = Rotation.from_euler('y',yaw,degrees=True).as_matrix()
        center,rot,_ = pose(ctrl,tpl)
        actual = tpl * ([1.1,.9,1] if mismatch else [1,1,1])
        world = center[:,None]+actual@rot.as_matrix().transpose(0,2,1)
        projection = (world@camera.T)[...,:2]
        measured = projection[KEEP]+noise*.0025*eps[KEEP]
        init = np.zeros((starts,9,6))
        init[:,:,1] = np.linspace(1,0,9)
        init[1:,:,2:5] = np.random.default_rng(seed+42).normal(size=(starts-1,9,3))*[.012,.09,.16]
        inputs.append((camera,tpl,measured,init,projection,center,rot.as_matrix(),B@ctrl))

    def tensor(x):
        return torch.as_tensor(np.asarray(x),dtype=torch.float32,device=device)

    camera,tpl,obs,init,truth,xyz,ref,params = [tensor(x)[:,None] for x in zip(*inputs)]
    controls = init[:,0].clone().requires_grad_()
    basis = tensor(B)
    visible = torch.as_tensor(KEEP,device=device)
    scale = tensor([.04,.025,.02,.16,.3,.35])
    prior = tensor([.04,.25,.4])
    optimizer = torch.optim.Adam([controls],lr=.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps)

    def forward():
        v = basis@controls
        rot = rotations(v[...,3:])
        pts = v[...,None,:3]+tpl@rot.transpose(-1,-2)
        uv = (pts@camera[:,:,None].transpose(-1,-2))[...,:2]
        residual = (uv[:,:,visible]-obs)/.004
        loss = (torch.sqrt(1+residual.square())-1).sum((-1,-2,-3))
        loss = loss + .5*(controls.diff(n=2,dim=2)/scale).square().sum((-1,-2))
        loss = loss + .5*(controls[...,2:5]/prior).square().sum((-1,-2))
        loss = loss + .5*(controls[:,:,-1,2:5]/.005).square().sum(-1)
        return loss,v,rot,uv

    for _ in range(steps):
        optimizer.zero_grad()
        forward()[0].sum().backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        loss,v,rot,uv = forward()
        def angle(r):
            return ((r.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1,1).acos()
        gap = v[...,:3].diff(dim=2).norm(dim=-1)
        bend = angle(rot[:,:,1:]@rot[:,:,:-1].transpose(-1,-2))
        valid = (gap.min(-1).values>.025)&(gap.max(-1).values<.11)&(bend.max(-1).values<.6)
        if not loss.isfinite().all():
            raise ValueError('Non-finite fitting cost')
        # Select by visible landmarks and prior only. Evaluate truth afterwards.
        rank = loss.masked_fill(~valid,float('inf')).argmin(1)
        rank = torch.where(valid.any(1),rank,loss.argmin(1))
        metrics = dict(held_pct=(uv-truth)[:,:,~visible].norm(dim=-1).mean((-1,-2))*100,
                       center_mm=(v[...,:3]-xyz).norm(dim=-1).mean(-1)*400,
                       rotation_deg=angle(rot@ref.transpose(-1,-2)).rad2deg().mean(-1),
                       axial_deg=(v[...,4]-params[...,4]).abs().rad2deg().mean(-1))
        for i,(seed,mismatch,noise,yaw) in enumerate(keys):
            yield dict(seed=seed,mismatch=mismatch,noise_mm=noise,yaw_deg=yaw,starts=starts,
                       steps=steps,failed_starts=int((~valid[i]).sum()),failed=int(not valid[i].any()),
                       **{k:float(m[i,rank[i]]) for k,m in metrics.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--quick',action='store_true')
    args = parser.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Check the PyTorch wheel or specify --device cpu.')
    torch.set_num_threads(1)
    result = list(solve(args.device,args.quick))
    out = Path('output/v2')/('gpu_pose_quick' if args.quick else 'gpu_pose')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer = csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        dirty = bool(subprocess.check_output(['git','status','--porcelain','--',
                                              'research','synthgait/curves.py'],text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = 'unknown', None
    info = dict(device=args.device,torch=torch.__version__,rows=len(result),
                gpu=torch.cuda.get_device_name() if args.device=='cuda' else None,
                python=platform.python_version(),os=platform.system(),cuda=torch.version.cuda,
                numpy=np.__version__,scipy=scipy.__version__,commit=commit,dirty=dirty,
                failed=sum(r['failed'] for r in result))
    (out/'environment.json').write_text(json.dumps(info,indent=2))
    print(out,info)
