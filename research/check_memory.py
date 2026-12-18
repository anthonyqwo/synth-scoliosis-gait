"""Check actual backbone outputs, gradients, BN buffers and optional CUDA peaks."""
import argparse
import sys
from pathlib import Path
import torch
import yaml
from synthgait.recompute import install

sys.path.insert(0,str(Path('third_party/OpenGait/opengait').resolve()))
from modeling.backbones.resnet import ResNet9


def check(device='cpu',full=False):
    cfg = yaml.safe_load(Path('configs/sconet/e1_real_118.yaml').read_text())['model_cfg']['backbone_cfg']
    cfg.pop('type')
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cudnn.deterministic = True
    x = torch.randn(960 if full else 6,1,64,44,device=device)

    class Recomputed(ResNet9):
        pass
    install(Recomputed)
    def step(cls):
        torch.manual_seed(42)
        if device=='cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = cls(**cfg).to(device).train()
        with torch.autocast(device_type=device,enabled=device=='cuda',dtype=torch.float16):
            out = model(x)
            loss = out.float().square().mean()
        loss.backward()
        peak = torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
        print(cls.__name__,float(loss.detach()),'peak MiB',peak,flush=True)
        result = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        result.update({'grad.'+k:v.grad.detach().cpu() for k,v in model.named_parameters() if v.grad is not None})
        result['loss'] = loss.detach().cpu()
        result['output'] = out.detach().cpu()
        return result
    plain,low = step(ResNet9),step(Recomputed)
    assert plain.keys()==low.keys()
    for key in plain:
        torch.testing.assert_close(plain[key],low[key],atol=0,rtol=0,msg=lambda m: key+' '+m)
    print(len(plain),'tensors matched')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--full',action='store_true')
    args=parser.parse_args()
    check(args.device,args.full)
