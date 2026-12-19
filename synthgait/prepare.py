"""Prepare a portable OpenGait dataset with an unchanged real test split."""
import csv
import copy
import hashlib
import json
import pickle
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from tqdm import tqdm

from .body import ARM_JOINTS, load_smplx
from .curves import SpineCurve, CLASS_COBB_RANGE, load_aasce, sine_curve
from .geometry import deform, read_walk, silhouettes
from .metrics import CLASSES

BASE = Path('configs/sconet/e1_real_118.yaml')
OUT = Path('output/prepared')
MODEL = Path('data/smplx/SMPLX_NEUTRAL.npz')


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def real_data(cfg):
    root = Path(cfg['dataset_root'])
    if not root.exists():
        root = root.with_name(root.name + '-v2')
    if not root.is_dir():
        raise FileNotFoundError("Extract Scoliosis1K-sil-pkl or Scoliosis1K-sil-pkl-v2 under data/")
    split = json.loads(Path(cfg['dataset_partition']).read_text())
    ids = split['TRAIN_SET'] + split['TEST_SET']
    if len(set(ids)) != len(ids):
        raise ValueError("Overlapping or repeated split IDs")
    labels = {}
    for sid in ids:
        paths = list((root / sid).glob('*/*/*.pkl'))
        if len(paths) != 1 or paths[0].parent.parent.name not in CLASSES:
            raise ValueError(f"Expected one labeled silhouette PKL for {sid} in {root}")
        labels[sid] = paths[0].parent.parent.name
    sample = next((root / ids[0]).glob('*/*/*.pkl'))
    with sample.open('rb') as f:
        seq = np.asarray(pickle.load(f))
    if seq.ndim != 3 or len(seq) == 0 or seq.max() <= 1 or seq.shape[1:] not in ((64,64),(64,44)):
        raise ValueError(f"Check real silhouette format, expected [T,H,W] 0..255: {sample} {seq.shape}")
    for key in ('TRAIN_SET', 'TEST_SET'):
        counts = Counter(labels[sid] for sid in split[key])
        if set(counts) != set(CLASSES):
            raise ValueError(f"Missing class in {key}")
        print(key, counts)
    return root, split, labels, seq.shape[1:]


def inputs(plan):
    clips = sorted(Path('data/amass').rglob('*.npz'))
    if not clips or not MODEL.is_file():
        raise FileNotFoundError(f"Need {MODEL} and preselected walking NPZs under data/amass/")
    body = load_smplx(MODEL)
    curves = load_aasce(Path('data/aasce'))
    n = plan['frames_per_view']
    if n < 2 or n * len(plan['views']) < 30:
        raise ValueError("Use at least 30 total frames")
    rng = np.random.default_rng(plan['seed'])
    for clip in clips:
        read_walk(clip, n, rng)
    print(f"{len(curves)} curves, {len(clips)} motion files, {len(body.faces)} triangles")
    return body, curves, clips


def generate(body, curves, clips, plan, spec, label, index, shape, attempt=0):
    rng = np.random.default_rng([plan['seed'], CLASSES.index(label), index])
    order = np.random.default_rng(plan['seed']).permutation(len(curves))
    source = curves[order[(3*index + CLASSES.index(label) + attempt) % len(order)]]
    kind = rng.choice(['C', 'S'])
    curve = sine_curve(kind) if spec.get('sine') else source
    mirror = bool(rng.integers(2)) and spec.get('mirror', True)
    if mirror:
        curve = curve.mirrored()
    lo, hi = CLASS_COBB_RANGE[label]
    if label == 'positive':
        lo = spec.get('positive_min', lo)
    angle = rng.uniform(lo + 0.1, hi - 0.1)
    if attempt:
        angle = (lo + hi) / 2
        if spec.get('sine') and attempt % 2:
            curve = sine_curve('C')
    curve = curve.scaled_to_cobb(angle)
    betas = rng.normal(0, 0.8, body.num_betas).clip(-2, 2)
    clip = clips[rng.integers(len(clips))]
    poses, trans, start = read_walk(clip, plan['frames_per_view'], rng)
    v, j = deform(body, betas, curve, spec.get('twist', False))
    rest = body.shaped(betas)
    joints = body.joints(rest)
    length = joints[12, 1] - joints[0, 1]
    t = (rest[:, 1] - joints[0, 1]) / length
    w = body.part_weight([0, 3, 6, 9])
    mask = (w > 0.85) & (t >= 0) & (t <= 1)
    # Recover lateral shifts at known rest heights from torso mesh vertices.
    # For the twist ablation, subtract rotation to isolate coronal translation.
    displacement = (v[:, 0] - rest[:, 0])
    if spec.get('twist'):
        displacement = deform(body, betas, curve)[0][:, 0] - rest[:, 0]
    displacement -= body.weights[:, ARM_JOINTS] @ (j[ARM_JOINTS, 0] - joints[ARM_JOINTS, 0])
    order = np.argsort(t[mask])
    heights = t[mask][order]
    shifts = (displacement[mask] / w[mask] / length)[order]
    mesh = SpineCurve('mesh', np.interp(curve.t, np.r_[0, heights, 1], np.r_[0, shifts, 0]))
    mesh_angle = mesh.cobb()
    if not np.isfinite(mesh_angle) or not lo <= mesh_angle <= hi:
        if attempt < 8:
            return generate(body, curves, clips, plan, spec, label, index, shape, attempt+1)
        raise ValueError(f'Out-of-range mesh angle {mesh_angle:.2f}, target {angle:.2f}, {curve.name}')
    waist = (t > 0.28) & (t < 0.38) & (w > 0.85)
    if not waist.any():
        raise ValueError("Insufficient waist vertices")
    waist_offset = (v[waist, 0].max() + v[waist, 0].min())/2 - j[0, 0]
    vertices = body.pose(v, j, poses, trans, chunk=8)
    distance = rng.uniform(1.4, 4.2)
    views = [0] if spec.get('front') else plan['views']
    seq = silhouettes(vertices, body.faces, shape, views, distance)
    kernel = np.ones((3, 3), np.uint8)
    for frame in seq:
        if spec.get('noise', True):
            edge = cv2.morphologyEx(frame, cv2.MORPH_GRADIENT, kernel)
            frame[(edge > 0) & (rng.random(shape) < 0.035)] ^= 255
        # Soften the mask after edge jitter, matching the grayscale boundary
        # and foreground area observed on the real training split.
        soft = cv2.GaussianBlur(frame.astype(np.float32), (7, 7), 0.75)
        frame[:] = np.clip((soft - 105) * 5 + 127, 0, 255).astype(np.uint8)
    if not seq.any(axis=(1, 2)).all():
        raise ValueError(f"Empty silhouette for {clip}")
    meta = dict(label=label, curve=curve.name, mirror=mirror, target=angle,
                mesh_angle=mesh_angle, shoulder_mm=1000*abs(j[16,1]-j[17,1]),
                waist_offset_mm=1000*waist_offset, distance=distance, clip=str(clip), start=start, betas=betas.tolist())
    return seq, meta


def validation_split(train, labels, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    path = Path('data/subjects.csv')
    if not path.exists():
        raise FileNotFoundError("VAL requires data/subjects.csv (id,subject) for group separation")
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    subjects = {r['id']: r['subject'].strip() for r in rows}
    if len(subjects) != len(rows) or not all(subjects.get(i) for i in train):
        raise ValueError("Need one unambiguous subject for each training sequence")
    y = [labels[i] for i in train]
    groups = [subjects[i] for i in train]
    folds = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    for a, b in folds.split(train, y, groups):
        if all(len({y[i] for i in idx}) == 3 for idx in (a, b)):
            return [train[i] for i in a], [train[i] for i in b]
    raise ValueError("Cannot form grouped validation split with all classes")


def targets(counts, spec):
    negative = counts['negative']
    minority = round(negative / spec.get('ratio', 2))
    return dict(negative=negative + round(negative * spec.get('negative_extra', 0)),
                neutral=minority, positive=minority)


def cache_dir(plan, clips, curves, shape):
    h = hashlib.sha256(json.dumps([plan['seed'], plan['frames_per_view'], plan['views'],
                                  shape, CLASS_COBB_RANGE]).encode())
    for p in [MODEL, *clips, *sorted(Path('synthgait').glob('*.py'))]:
        h.update(p.as_posix().encode())
        with p.open('rb') as f:
            for block in iter(lambda: f.read(1048576), b''):
                h.update(block)
    for curve in curves:
        h.update(curve.name.encode() + curve.d.tobytes())
    return OUT / h.hexdigest()[:12]


def add_synthetic(cache, resources, plan, spec, counts, shape, root, train):
    variant = {k: spec[k] for k in ('front','sine','noise','twist','positive_min','mirror') if k in spec}
    prefix = hashlib.sha256(json.dumps(variant, sort_keys=True).encode()).hexdigest()[:8]
    views = [0] if spec.get('front') else plan['views']
    view = '_'.join(f'{a:03d}' for a in views)
    ids = []
    examples = []
    for label, total in targets(counts, spec).items():
        count = total if spec['mode'] == 'synthetic' else total - counts[label]
        if count < 0:
            raise ValueError(f'Target too small for {label}')
        for index in tqdm(range(count), desc=f"{spec['name']} {label}", disable=count == 0):
            sid = f'S_{prefix}_{label}_{index:05d}'
            path = cache / 'sil' / sid / label / view / f'{view}.pkl'
            manifest = cache / f'{sid}.json'
            if not path.exists() or not manifest.exists():
                seq, meta = generate(*resources, plan, spec, label, index, shape)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache / f'{sid}.tmp'
                tmp.write_bytes(pickle.dumps(seq, protocol=4))
                tmp.replace(path)
                dump(manifest, meta)
            if index == 0:
                real = next((root / i / label for i in train if (root / i / label).exists()))
                for sample in (next(real.glob('*/*.pkl')), path):
                    with sample.open('rb') as f:
                        arr = np.asarray(pickle.load(f))
                    examples.append(np.hstack(arr[np.linspace(0, len(arr)-1, 6, dtype=int)]))
            ids.append(sid)
    if examples:
        cv2.imwrite(str(OUT / (spec['name'] + '.png')), np.vstack(examples).astype('uint8'))
    return ids


def prepare(plan, keys, check_only=False):
    base = yaml.safe_load(BASE.read_text(encoding='utf-8'))
    resources = None
    cache = None
    copied = set()
    for key in keys:
        cfg = copy.deepcopy(base)
        spec = plan['experiments'][key]
        mode = spec['mode']
        data = cfg['data_cfg']
        data['dataset_partition'] = data['dataset_partition'].replace('_118.', '_' + str(spec.get('split','118')) + '.')
        root, split, labels, shape = real_data(data)
        train, test = split['TRAIN_SET'], split['TEST_SET']
        if spec.get('validation'):
            train, test = validation_split(train, labels, plan['seed'])
        counts = Counter(labels[i] for i in train)
        chosen = list(train)
        dataset = root
        if mode in ('mix', 'synthetic'):
            if resources is None:
                resources = inputs(plan)
            if check_only:
                continue
            if cache is None:
                cache = cache_dir(plan, resources[2], resources[1], shape)
            dataset = cache / 'sil'
            for sid in set(train + test) - copied:
                src = next((root / sid).glob('*/*/*.pkl'))
                dest = dataset / src.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dest)
                copied.add(sid)
            chosen = [] if mode == 'synthetic' else chosen
            chosen += add_synthetic(cache, resources, plan, spec, counts, shape, root, train)
        elif mode == 'repeat':
            cfg['trainer_cfg']['sampler'].update(type='RepeatSampler', targets=targets(counts, spec))
        elif mode == 'weighted':
            cfg['loss_cfg'][1].update(type='WeightedCE', weights=[len(train)/(3*counts[c]) for c in CLASSES])
        elif mode != 'real':
            raise ValueError(mode)
        if check_only:
            continue
        if spec.get('bam'):
            cfg['model_cfg']['model'] = 'ScoNetBAM'
        if spec.get('feature_mix'):
            if mode != 'repeat':
                raise ValueError('feature_mix needs the class-balanced repeat sampler')
            cfg['model_cfg'].update(model='ScoNetMix', feature_mix=spec['feature_mix'])
        if 'synthetic_ids' in spec:
            cfg['trainer_cfg']['sampler'].update(type='SourceBalancedSampler',
                targets=targets(counts, {'ratio':spec['ratio']}), synthetic_ids=spec['synthetic_ids'])
        if len(chosen) != len(set(chosen)) or set(chosen).intersection(test):
            raise ValueError("Duplicate IDs or test leakage")
        OUT.mkdir(parents=True, exist_ok=True)
        partition = OUT / f'{key}.json'
        dump(partition, dict(TRAIN_SET=chosen, TEST_SET=test))
        data.update(dataset_root=dataset.as_posix(), dataset_partition=partition.as_posix(), num_workers=0)
        if plan.get('cache'):
            data['cache'] = True
        if plan.get('batch'):
            cfg['trainer_cfg']['sampler']['batch_size'] = plan['batch']
        for section in ('trainer_cfg', 'evaluator_cfg'):
            cfg[section]['save_name'] = spec['name']
        cfg['trainer_cfg']['save_iter'] = 2000
        (OUT / f'{key}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        print(key, len(chosen), 'unique train sequences,', len(test), 'evaluation')

def preview(plan):
    base = yaml.safe_load(BASE.read_text(encoding='utf-8'))
    root, split, labels, shape = real_data(base['data_cfg'])
    resources = inputs(plan)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, stats = [], []
    for label in CLASSES:
        sid = next(i for i in split['TRAIN_SET'] if labels[i] == label)
        with next((root / sid).glob('*/*/*.pkl')).open('rb') as f:
            real = np.asarray(pickle.load(f))
        seq, meta = generate(*resources, plan, plan['experiments']['E4'], label, 0, shape)
        stats.append(meta)
        for arr in (real, seq):
            rows.append(np.hstack(arr[np.linspace(0,len(arr)-1,8,dtype=int)]))
    cv2.imwrite(str(OUT / 'preview.png'), np.vstack(rows).astype(np.uint8))
    dump(OUT / 'preview.json', stats)
    print(OUT / 'preview.png')
