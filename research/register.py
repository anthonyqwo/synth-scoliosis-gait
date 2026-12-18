"""E11 landmark-only pilot. Orthographic geometric projections, no CT density."""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from synthgait.curves import load_aasce, parse_annotation, cobb_from_corners

OUT=Path('output/v2/E11')
ROOT=Path('data/aasce')
KEEP=np.ones(17,bool)
KEEP[[3,7,11,14]]=False
T=np.arange(17)
B=CubicSpline(np.linspace(0,16,9),np.eye(9))(T)


def normalize(corners):
    # Both endpoints are visible. Never read hidden levels for the camera.
    ends=corners[[0,-1]].mean(axis=1)
    length=np.linalg.norm(ends[0]-ends[1])
    up=(ends[0]-ends[1])/length
    basis=np.array([[-up[1],up[0]],[up[0],up[1]]])
    return (corners-ends[1])@basis/length


def rectangle(data):
    w=np.linalg.norm(data[:,:,[1,2]]-data[:,:,[0,3]],axis=-1).mean(-1)
    h=np.linalg.norm(data[:,:,[0,1]]-data[:,:,[3,2]],axis=-1).mean(-1)
    dims=np.stack([np.median(w,0),np.median(h,0),np.zeros(17)],axis=1)
    return dims[:,None,:]*np.array([[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]])/2


def pose(ctrl,template,camera=None):
    values=B@ctrl
    xyz=values[:,:3]
    rot=Rotation.from_euler('xyz',values[:,3:])
    cloud=xyz[:,None,:]+np.einsum('nij,nkj->nki',rot.as_matrix(),template)
    if camera is not None:
        cloud=cloud@camera.T
    return xyz,rot,cloud[:,:,:2]


def fit(obs,template,seed,three=False,keep=KEEP,camera=None,smooth_weight=1.,constrain=False):
    # Enforce zero influence of held-out levels even during initialization.
    seen=obs[keep]
    centers=seen.mean(1)
    c=np.linalg.lstsq(B[keep],centers,rcond=None)[0]
    delta=-np.gradient(B@c,axis=0)
    tangent=np.arctan2(-delta[:,0],delta[:,1])
    ctrl=np.zeros((9,6))
    ctrl[:,:2]=c
    ctrl[:,5]=np.linalg.lstsq(B,tangent,rcond=None)[0]
    baseline=pose(ctrl,template,camera=camera)[2]
    side=seen[:,[1,2]].mean(1)-seen[:,[0,3]].mean(1)
    tilt=np.arctan2(side[:,1],side[:,0])
    ctrl[:,5]=np.linalg.lstsq(B[keep],tilt,rcond=None)[0]
    rng=np.random.default_rng(seed)
    runs=[]
    for j in range(10 if three else 1):
        start=ctrl.copy()
        if j:
            start[:,2:5]=rng.normal(size=(9,3))*[.012,.09,.16]
        cols=[0,1,2,3,4,5] if three else [0,1,5]
        def decode(x):
            v=np.zeros_like(ctrl)
            v[:,cols]=x.reshape(9,-1)
            return v
        def fun(x):
            v=decode(x)
            xyz,rot,pr=pose(v,template,camera=camera)
            tilt_err=(B[keep]@v[:,5]-tilt)/.12
            residual = np.r_[((pr[keep]-seen)/.004).ravel(),tilt_err,
                         (smooth_weight*np.diff(v,n=2,axis=0)/[.04,.025,.02,.16,.3,.35]).ravel(),
                         (v[:,2:5]/[.04,.25,.4]).ravel(),v[-1,2:5]/.005,
                         (np.linalg.norm(np.diff(xyz,axis=0),axis=1)-1/16)/.018]
            if constrain:
                gaps = np.linalg.norm(np.diff(xyz,axis=0),axis=1)
                turns = (rot[1:]*rot[:-1].inv()).magnitude()
                residual = np.r_[residual, np.maximum(.03-gaps,0)/.001,
                                 np.maximum(gaps-.105,0)/.001, np.maximum(turns-.55,0)/.01]
            return residual
        result=least_squares(fun,start[:,cols].ravel(),loss='soft_l1',
                             max_nfev=180 if constrain else 70,ftol=1e-6)
        v=decode(result.x)
        xyz,rot,pr=pose(v,template,camera=camera)
        gap=np.linalg.norm(np.diff(xyz,axis=0),axis=1)
        angles=(rot[1:]*rot[:-1].inv()).magnitude()
        valid=bool(result.success and gap.min()>.025 and gap.max()<.11 and angles.max()<.6)
        runs.append((not valid,result.cost,v,pr))
    runs.sort(key=lambda x:x[:2])
    return baseline,runs


def err(pred,truth,mask):
    return float(np.linalg.norm(pred[mask]-truth[mask],axis=-1).mean()*100)


def simulation(template):
    # Known synthetic geometry, arbitrary 400 mm reference length.
    truth=np.zeros((9,6))
    t=np.linspace(0,1,9)
    truth[:,0]=.045*np.sin(2*np.pi*t)
    truth[:,1]=1-t
    truth[:,2]=.025*np.sin(np.pi*t)
    truth[:,3]=.08*np.sin(2*np.pi*t)
    truth[:,4]=.26*np.sin(2*np.pi*t)
    truth[:,5]=.21*np.cos(2*np.pi*t)
    centers,rot,target=pose(truth,template)
    _,runs=fit(target,template,42,True)
    rows=[]
    for invalid,cost,ctrl,pr in runs:
        xyz,r,_=pose(ctrl,template)
        rows.append(dict(invalid=invalid,cost=cost,held_pct=err(pr,target,~KEEP),
                    center_mm=float(np.linalg.norm(xyz-centers,axis=1).mean()*400),
                    rotation_deg=float(np.degrees((r*rot.inv()).magnitude()).mean()),
                    axial_deg=float(np.abs(np.degrees(B@(ctrl[:,4]-truth[:,4]))).mean()),
                    axial_profile=np.degrees(B@ctrl[:,4]).tolist()))
    np.savez(OUT/'simulation.npz',template=template,truth=truth,controls=np.stack([r[2] for r in runs]),
             projection=target,keep=KEEP)
    return rows


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    usable={c.name:c for c in load_aasce(ROOT)}
    def group(tag):
        return {p.stem:normalize(parse_annotation(p)) for p in sorted((ROOT/tag).rglob('*.xml')) if p.stem in usable}
    train=group('annotations_train')
    test=group('annotations_test')
    assert not train.keys() & test.keys()
    template=rectangle(np.stack(list(train.values())))
    results=[]
    full=[]
    for name,gt in test.items():
        base,runs=fit(gt,template,42)
        invalid,cost,v,p=runs[0]
        # These separate all-landmark parameters are for subsequent transfer.
        # They never enter the held-out error calculation.
        _,all_runs=fit(gt,template,42,keep=np.ones(17,bool))
        full.append(all_runs[0])
        results.append(dict(name=name,center_pct=err(base,gt,~KEEP),corner_pct=err(p,gt,~KEEP),
                            invalid=invalid,fit_pct=err(p,gt,KEEP),source_cobb=usable[name].source_cobb,
                            proxy_cobb=usable[name].cobb(),projected_cobb=cobb_from_corners(p*[1,-1])))
    np.savez_compressed(OUT/'full_landmarks.npz',ids=list(test),template=template,
              invalid=[r[0] for r in full],controls=[r[2] for r in full],
              pose_parameters=[B@r[2] for r in full],projected=[r[3] for r in full])
    good=[r for r in results if not r['invalid']]
    if not good:
        raise ValueError('No valid landmark fits')
    sim=simulation(template)
    summary=dict(template_n=len(train),test_n=len(test),failed=len(test)-len(good),
                 held_levels=(T[~KEEP]+1).tolist(),
                 center_pct=np.mean([r['center_pct'] for r in good]),
                 corner_pct=np.mean([r['corner_pct'] for r in good]),
                 simulation_failures=sum(r['invalid'] for r in sim))
    print(summary,sim[0])
    (OUT/'results.json').write_text(json.dumps(dict(summary=summary,results=results,simulation=sim),indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(10,7))
    for a,row in zip(ax,[good[0],good[len(good)//2],good[-1]]):
        gt=test[row['name']]
        base,runs=fit(gt,template,42)
        for x,y,col,title in [(gt[KEEP],'.','gray','Visible'),(gt[~KEEP],'o','tomato','Held out'),
                              (runs[0][3][~KEEP],'+','blue','Corner fit'),(base[~KEEP],'x','green','Center fit')]:
            a.scatter(*x.reshape(-1,2).T,s=18,c=col,marker=y,label=title)
        a.set_aspect('equal')
        a.set_title(f"Held error {row['corner_pct']:.2f}%")
    ax[2].legend(loc='upper left',bbox_to_anchor=(1,1))
    fig.tight_layout()
    fig.savefig(OUT/'held.png',dpi=130)
    plt.close(fig)


if __name__=='__main__':
    main()
