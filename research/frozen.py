"""E16 secondary probe. E1 previously trained on real IDs in these folds."""
import argparse
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import sys
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .source import OUT, frames, samples, load, run

sys.path.insert(0,str(Path('third_party/OpenGait/opengait').resolve()))
from modeling.models.sconet import ScoNet


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cfg=yaml.safe_load(Path('output/prepared/E1.yaml').read_text())
    ck=Path('output/Scoliosis1K/ScoNet/E1_real_118_seed0/checkpoints/E1_real_118_seed0-20000.pt')
    model=ScoNet.__new__(ScoNet)
    torch.nn.Module.__init__(model)
    model.build_network(cfg['model_cfg'])
    model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True)['model'],strict=True)
    model.eval()
    cache={}
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods',nargs='+',choices=['E9','zero','warp','E12','hybrid'],default=['E9','zero','warp'])
    for method in parser.parse_args().methods:
        rows=samples(method)
        paths=[row[1] for row in rows]
        todo=[p for p in paths if p not in cache]
        for i in range(0,len(todo),3):
            batch=todo[i:i+3]
            x=torch.from_numpy(np.stack([frames(load(p)) for p in batch])).float()/255
            z=model.Backbone(x[:,None]).amax(dim=2)
            features=model.FCs(model.HPP(z)).mean(-1).numpy()
            cache.update(zip(batch,features))
            if i%150==0:
                print(method,i,len(todo),flush=True)
        np.save(OUT/f'{method}_sconet.npy',np.stack([cache[p] for p in paths]))
        (OUT/f'{method}_ids.json').write_text(json.dumps([row[0] for row in rows]))
        run(method,True)


if __name__=='__main__':
    main()
