"""Fit full AASCE landmarks for synthesis only. Never used as holdout scores."""
import json
from pathlib import Path

import numpy as np

from .register import B, ROOT, fit, normalize, rectangle, parse_annotation
from .source import train

OUT = Path('output/v2/E12')


def rescue(data):
    """Preserve the original ten failed starts and record every retry."""
    for attempt,weight in enumerate((2.,4.,8.,4.),1):
        _, runs = fit(data['gt'],data['template'],42,three=True,
                      keep=np.ones(17,bool),smooth_weight=weight,constrain=attempt==4)
        invalid, cost, controls, projected = runs[0]
        if not invalid:
            return dict(params=B@controls, template=data['template'],weight=weight,
                        retry_failed=sum(r[0] for r in runs),
                        retry_starts=10*attempt,constrained=attempt==4,
                        reprojection_pct=100*np.linalg.norm(projected-data['gt'],axis=-1).mean())
    return None


def main():
    root, paths = train()
    curves = sorted({json.loads((root.parent / (i+'.json')).read_text())['curve']
                     for i in paths if i.startswith('S_')})
    files = {p.stem:p for tag in ('annotations_train','annotations_test')
             for p in sorted((ROOT/tag).rglob('*.xml'))}
    from synthgait.curves import load_aasce
    usable = {c.name for c in load_aasce(ROOT)}
    template = rectangle(np.stack([normalize(parse_annotation(files[k])) for k in sorted(usable)
                                   if 'annotations_train' in files[k].parts]))
    folder = OUT / 'fits'
    folder.mkdir(exist_ok=True, parents=True)
    for i, name in enumerate(curves):
        dest = folder / f'{i:04d}.npz'
        gt = normalize(parse_annotation(files[name]))
        if dest.exists():
            with np.load(dest) as saved:
                assert str(saved['name']) == name
                np.testing.assert_array_equal(saved['gt'], gt)
                np.testing.assert_array_equal(saved['template'], template)
            continue
        _, runs = fit(gt, template, 42, three=True, keep=np.ones(17,bool))
        invalid, cost, controls, projected = runs[0]
        tmp = dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, name=name, gt=gt, template=template, invalid=invalid,
                            params=B@controls, cost=cost, failed=sum(r[0] for r in runs),
                            reprojection_pct=100*np.linalg.norm(projected-gt,axis=-1).mean(),
                            axial_sd_deg=np.std([np.degrees(B@r[2][:,4]) for r in runs],axis=0))
        tmp.replace(dest)
        if i%10 == 0:
            print(i+1, len(curves), flush=True)
    print('Complete',len(curves))


if __name__ == '__main__':
    main()
