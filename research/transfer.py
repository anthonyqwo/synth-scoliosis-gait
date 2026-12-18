"""E11 transfer of fitted rigid poses to an SMPL-X rest mesh."""
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from synthgait.body import load_smplx, TORSO_JOINTS, NECK, PELVIS
from synthgait.geometry import read_walk, silhouettes
from .register import OUT


def transfer(body,betas,params,rotation_gain=1.):
    # Map inferior to superior along arc length, retaining the body's own
    # sagittal profile. Only the change relative to the straight template
    # is transferred. Endpoint offsets and rotations blend to zero.
    p=params[::-1]
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1))]
    arc/=arc[-1]
    displacement=p[:,:3]-((1-arc[:,None])*p[0,:3]+arc[:,None]*p[-1,:3])
    rotations=Slerp(arc,Rotation.from_euler('xyz',rotation_gain*p[:,3:]))
    rest=body.shaped(betas)
    j=body.joints(rest)
    length=j[NECK,1]-j[PELVIS,1]
    spine=j[[0,3,6,9,12]]
    def move(points):
        t=np.clip((points[:,1]-j[0,1])/length,0,1)
        center=np.stack([np.interp(points[:,1],spine[:,1],v) for v in spine.T],axis=1)
        shift=length*np.stack([np.interp(t,arc,x) for x in displacement.T],axis=1)
        fade=np.clip(np.minimum(t,1-t)/.09,0,1)
        fade=fade**2*(3-2*fade)
        return (rotations(t).apply(points-center)+center-points+shift)*fade[:,None]
    dj=np.zeros_like(j)
    dj[TORSO_JOINTS]=move(j[TORSO_JOINTS])
    for side in (0,1):
        ids=[13+side,16+side,18+side,20+side,*range(25+15*side,40+15*side)]
        dj[ids]=move(j[[16+side]])[0]
    limb=dj.copy()
    limb[TORSO_JOINTS]=0
    dv=body.part_weight(TORSO_JOINTS)[:,None]*move(rest)+body.weights@limb
    return rest+dv,j+dj


def normals(v,f):
    a,b,c=v[f].transpose(1,0,2)
    return np.cross(b-a,c-a)


def main():
    body=load_smplx(Path('data/smplx/SMPLX_NEUTRAL.npz'))
    fit=np.load(OUT/'full_landmarks.npz')
    rng=np.random.default_rng(42)
    betas=rng.normal(0,.8,body.num_betas).clip(-2,2)
    original=body.shaped(betas)
    joints=body.joints(original)
    clip=sorted(Path('data/amass').rglob('*.npz'))[0]
    motion,trans,start=read_walk(clip,45,rng)
    opts=dict(views=[0,180],distance=3.)
    before=silhouettes(body.pose(original,joints,motion,trans,chunk=8),body.faces,**opts)
    ref=normals(original,body.faces)
    quality=[]
    for i,params in enumerate(fit['pose_parameters']):
        if fit['invalid'][i]:
            continue
        attempts=[]
        for gain in (1.,.75,.5,.25):
            v,j=transfer(body,betas,params,gain)
            dots=(ref*normals(v,body.faces)).sum(1)
            attempts.append(int((dots<0).sum()))
            if not attempts[-1]:
                break
        quality.append(dict(index=i,reversed_faces=attempts[-1],reversed_attempts=attempts,
                            rotation_gain=gain,shoulder_mm=1000*abs(j[16,1]-j[17,1]),
                            max_shift_mm=1000*np.linalg.norm(v-original,axis=1).max()))
    good=[r for r in quality if not r['reversed_faces']]
    result=dict(seed=42,clip=str(clip),start=start,betas=betas.tolist(),camera=opts,
                clean=len(good),checked=len(quality),quality=quality)
    (OUT/'transfer.json').write_text(json.dumps(result,indent=2))
    if not good:
        raise ValueError('Every candidate has reversed faces')
    rows=[]
    for row in sorted(good,key=lambda r:r['max_shift_mm'])[::-1][:3]:
        i=row['index']
        v,j=transfer(body,betas,fit['pose_parameters'][i],row['rotation_gain'])
        after=silhouettes(body.pose(v,j,motion,trans,chunk=8),body.faces,**opts)
        row.update(mae=np.abs(after.astype(float)-before).mean(),
                   jitter=np.abs(np.diff(after.astype(float),axis=0)[np.arange(89)!=44]).mean())
        for seq in (before,after,cv2.absdiff(before,after)):
            rows.append(np.hstack(seq[::10]))
        np.savez_compressed(OUT/f'pair_{i}.npz',before=before,after=after)
    cv2.imwrite(str(OUT/'transfer.png'),np.vstack(rows))
    (OUT/'transfer.json').write_text(json.dumps(result,indent=2))
    print(len(good),len(quality))


if __name__=='__main__':
    main()
