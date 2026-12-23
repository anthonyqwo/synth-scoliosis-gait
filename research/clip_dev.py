"""EVAL-01. CPU check of test-time frame pooling on the internal DEV split only.

    python -m research.clip_dev run DEV_P0 DEV_P1 --shard 0 7
    python -m research.clip_dev report DEV_P0 DEV_P1

``run`` needs the prepared DEV data and weights under output/. ``report`` joins
the shards and writes anonymous confusion matrices only.
"""
import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

OUT = Path('output/v2/clip_dev')
CLASSES = ['negative', 'neutral', 'positive']
POOLS = ('all', '120', '60', '30', 'clip30')


def weights(key):
    path, = [p for p in Path('output/Scoliosis1K/DRF').glob(f'{key}_*seed0/checkpoints/*-12000.pt')
             if 'smoke' not in str(p)]
    return path


def run(keys, shard, shards, threads):
    import torch
    import yaml
    sys.path.insert(0, 'third_party/OpenGait/opengait')
    from modeling.backbones.resnet import ResNet9
    from synthgait.clips import clip_index
    from synthgait.drf import DRF
    torch.set_num_threads(threads)
    ids = json.loads(Path('output/prepared/dev_118_split.json').read_text())['TEST_SET'][shard::shards]
    for key in keys:
        cfg = yaml.safe_load(Path(f'output/prepared/{key}.yaml').read_text())
        root = Path(cfg['data_cfg']['dataset_root'])
        model = DRF.__new__(DRF)
        torch.nn.Module.__init__(model)
        model.get_backbone = lambda c: ResNet9(**{k: v for k, v in c.items() if k != 'type'})
        model.build_network(cfg['model_cfg'])
        model.load_state_dict(torch.load(weights(key), map_location='cpu', weights_only=False)['model'])
        model.eval()
        rows = []
        with torch.inference_mode():
            for sid in ids:
                path, = (root/sid).glob('*/*/00_smap.pkl')
                maps = np.asarray(pickle.loads(path.read_bytes()))[..., 10:-10]
                pav = torch.tensor(pickle.loads((path.parent/'01_pav.pkl').read_bytes())[:1]).float()
                feat = torch.cat([model.Backbone(torch.tensor(maps[a:a+30]/255.).float().transpose(0, 1)[None])[0]
                                  for a in range(0, len(maps), 30)], 1)

                def logits(index):
                    x = model.FCs(model.HPP(feat[:, index].amax(1)[None]))
                    return model.BNNecks(model.PGA(x, pav)[0])[1].mean(-1)[0]

                n = len(maps)
                row = [CLASSES.index(path.parent.parent.name), int(logits(np.arange(n)).argmax())]
                row += [int(logits(((np.arange(t)+.5)*n/t).astype(int)).argmax()) for t in (120, 60, 30)]
                order, sizes, _ = clip_index([n], 30)
                clips = np.split(np.array(order), np.cumsum(sizes)[:-1])
                rows.append(row + [int(torch.stack([logits(c) for c in clips]).mean(0).argmax())])
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT/f'{key}_{shard}of{shards}.json').write_text(json.dumps(rows))


def matrix(truth, pred):
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (truth, pred), 1)
    return cm


def report(keys):
    table = []
    for key in keys:
        rows = np.array([r for p in OUT.glob(f'{key}_*of*.json') for r in json.loads(p.read_text())])
        saved = json.loads((weights(key).parents[1]/'eval_12000/metrics.json').read_text())
        if len(rows) != saved['n']:
            raise ValueError(f'{key}: {len(rows)} rows, expected {saved["n"]}')
        if matrix(rows[:, 0], rows[:, 1]).tolist() != saved['confusion_matrix']:
            raise ValueError(f'{key}: all-frame predictions differ from the saved evaluation')
        for name, pred in zip(POOLS, rows[:, 1:].T):
            cm = matrix(rows[:, 0], pred)
            hits = cm.diagonal()
            table.append(dict(model=key, pooling=name, n=len(rows), accuracy=hits.sum()/cm.sum(),
                              macro_f1=(2*hits/(cm.sum(0)+cm.sum(1))).mean(),
                              **{f'recall_{c}': v for c, v in zip(CLASSES, hits/cm.sum(1))},
                              confusion_matrix=json.dumps(cm.tolist())))
    with (OUT/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, table[0])
        writer.writeheader()
        writer.writerows({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()} for r in table)
    for r in table:
        print(r['model'], r['pooling'], f"{r['macro_f1']*100:.2f}", r['confusion_matrix'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=('run', 'report'))
    parser.add_argument('keys', nargs='+')
    parser.add_argument('--shard', nargs=2, type=int, default=(0, 1))
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    run(args.keys, *args.shard, args.threads) if args.step == 'run' else report(args.keys)
