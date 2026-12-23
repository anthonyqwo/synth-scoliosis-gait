"""EVAL-04. Silhouette controls on the internal DEV split, never the official test set.

    python -m research.dev_sil

Derives DEV_E2 and DEV_HYB02 from the official E2 and HYB02 configs. Only the
split, the iteration schedule and the class targets change, using the values of
DEV_P1 and DEV_P4. Synthetic clips must come from train_inner negatives.
"""
import json
from copy import deepcopy
from pathlib import Path

import yaml

PREPARED = Path('output/prepared')
HYB02_DIR = Path('output/v2/HYB02')
OFFICIAL = Path('third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json')
PAIRS = {'DEV_E2': ('E2', 'DEV_P1', 'DEV_E2_repeat'), 'DEV_HYB02': ('HYB02', 'DEV_P4', 'DEV_HYB02_biomech')}


def derive(base, dev, save_name):
    cfg = deepcopy(base)
    cfg['data_cfg']['dataset_partition'] = dev['data_cfg']['dataset_partition']
    cfg['scheduler_cfg'] = deepcopy(dev['scheduler_cfg'])
    sampler, reference = cfg['trainer_cfg']['sampler'], dev['trainer_cfg']['sampler']
    if {k: v for k, v in sampler.items() if k != 'targets'} != {k: v for k, v in reference.items() if k != 'targets'}:
        raise ValueError('Silhouette and pose samplers differ beyond the class targets')
    sampler['targets'] = dict(reference['targets'])
    cfg['trainer_cfg'].update(total_iter=dev['trainer_cfg']['total_iter'], save_name=save_name)
    cfg['evaluator_cfg'].update(restore_hint=dev['trainer_cfg']['total_iter'], save_name=save_name)
    return cfg


def check(split, official, source):
    """Return the synthetic count after checking split and source isolation."""
    train, val = set(split['TRAIN_SET']), set(split['TEST_SET'])
    if train & val or (train | val) & set(official['TEST_SET']):
        raise ValueError('DEV split overlaps itself or the official test set')
    synthetic = [i for i in train if i.startswith('S_')]
    if (train | val) - set(synthetic) != set(official['TRAIN_SET']) or any(i.startswith('S_') for i in val):
        raise ValueError('DEV split must hold every official training sequence once')
    if any(source(i) not in train for i in synthetic):
        raise ValueError('A synthetic clip comes from outside train_inner')
    return len(synthetic)


def main():
    read = lambda key: yaml.safe_load((PREPARED/f'{key}.yaml').read_text(encoding='utf-8'))
    official = json.loads(OFFICIAL.read_text())
    source = lambda i: json.loads((HYB02_DIR/f'{i}.json').read_text(encoding='utf-8'))['source_negative']
    for key, (base, dev, name) in PAIRS.items():
        cfg = derive(read(base), read(dev), name)
        split = json.loads(Path(cfg['data_cfg']['dataset_partition']).read_text())
        count = check(split, official, source)
        root = Path(cfg['data_cfg']['dataset_root'])
        missing = sum(not (root/i).is_dir() for i in split['TRAIN_SET'] + split['TEST_SET'])
        if missing:
            raise FileNotFoundError(f'{key}: {missing} sequences missing under {root}')
        (PREPARED/f'{key}.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        print(key, 'train', len(split['TRAIN_SET']), 'synthetic', count, 'validation', len(split['TEST_SET']))


if __name__ == '__main__':
    main()
