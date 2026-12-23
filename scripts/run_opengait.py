"""Single-GPU launcher for OpenGait (works on Windows).

OpenGait's ``opengait/main.py`` expects to be started through
``torch.distributed.launch`` with the NCCL backend, which Windows does not have.
This launcher keeps the submodule untouched and instead:

* runs from the project root, so ``output/`` and config paths live in this repo;
* uses single-rank operations on Windows and a one-process NCCL group elsewhere;
* lets you choose the random seed (upstream always uses seed = rank = 0) and
  appends ``_seed<N>`` to ``save_name`` so runs do not overwrite each other.

Usage (from anywhere):
    python scripts/run_opengait.py --cfgs configs/sconet/e1_real_118.yaml --phase train --seed 0
    python scripts/run_opengait.py --cfgs configs/sconet/e1_real_118.yaml --phase test --seed 0
Extra arguments (--iter, --log_to_file) are passed on to OpenGait.
"""
import argparse
import filecmp
import os
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENGAIT = ROOT / "third_party" / "OpenGait"


def resolve_config(cfg_path: Path, seed: int, init_weights=None) -> Path:
    """Write a copy of the config with the seed suffix applied to save_name."""
    import yaml

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in ("trainer_cfg", "evaluator_cfg"):
        if section in cfg and "save_name" in cfg[section]:
            cfg[section]["save_name"] = f"{cfg[section]['save_name']}_seed{seed}"
    if init_weights:
        if not Path(init_weights).is_file():
            raise FileNotFoundError(init_weights)
        cfg["trainer_cfg"].update(restore_hint=init_weights, optimizer_reset=True, scheduler_reset=True)
    out_dir = ROOT / "output" / "_resolved_cfgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg_path.stem}_seed{seed}.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return out


def setup_single_process_ddp():
    import torch
    import torch.distributed as dist

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29500")
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"
    os.environ.setdefault("USE_LIBUV", "0")  # Windows wheels ship without libuv

    if sys.platform != "win32":
        return

    def init_process_group(backend=None, *args, **kwargs):
        # Windows has no NCCL. This launcher never wraps the model in DDP.
        return None

    # gloo cannot all_gather / broadcast CUDA tensors; with one process both
    # operations are the identity, so short-circuit them.
    def all_gather(tensor_list, tensor, *args, **kwargs):
        tensor_list[0] = tensor

    def broadcast(tensor, src, *args, **kwargs):
        return None

    dist.init_process_group = init_process_group
    dist.get_world_size = lambda group=None: 1
    dist.get_rank = lambda group=None: 0
    dist.all_gather = all_gather
    dist.broadcast = broadcast


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfgs", required=True, help="config path, relative to the project root or absolute")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--features", action="store_true")
    parser.add_argument("--train-diagnostic", choices=["full", "sample30"],
                        help="Evaluate training IDs only, saving outside official results")
    parser.add_argument("--init-weights")
    parser.add_argument("--clip-frames", type=int, default=0,
                        help="Test only: average logits over clips of about N frames, saved as eval_<iter>_clip<N>")
    args, passthrough = parser.parse_known_args()

    cfg_path = Path(args.cfgs)
    if not cfg_path.is_absolute():
        cfg_path = (Path.cwd() / cfg_path) if (Path.cwd() / cfg_path).exists() else (ROOT / cfg_path)
    if not cfg_path.exists():
        sys.exit(f"Config not found: {args.cfgs}")
    if not (OPENGAIT / "opengait" / "main.py").exists():
        sys.exit("OpenGait submodule is missing. Run: git submodule update --init")

    os.chdir(ROOT)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    # OpenGait's config_loader reads ./configs/default.yaml relative to the cwd.
    upstream_default = OPENGAIT / "configs" / "default.yaml"
    local_default = ROOT / "configs" / "default.yaml"
    if not local_default.exists() or not filecmp.cmp(upstream_default, local_default, shallow=False):
        shutil.copyfile(upstream_default, local_default)

    resolved = resolve_config(cfg_path, args.seed, args.init_weights)
    import yaml
    cfg = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    data = cfg["data_cfg"]
    if args.train_diagnostic:
        import json
        if args.features or "--phase" not in passthrough or passthrough[passthrough.index("--phase")+1] != "test":
            parser.error("Training diagnostics require --phase test without --features")
        ids = json.loads(Path(data["dataset_partition"]).read_text())["TRAIN_SET"]
        split = resolved.with_suffix(".diagnostic.json")
        split.write_text(json.dumps(dict(TRAIN_SET=[], TEST_SET=ids)))
        data["dataset_partition"] = str(split)
        if args.train_diagnostic == "sample30":
            cfg["evaluator_cfg"]["sampler"].update(sample_type="fixed_unordered", frames_num_fixed=30)
        resolved = resolved.with_suffix(".diagnostic.yaml")
        resolved.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    if args.iter:
        passthrough.extend(["--iter", str(args.iter)])
    setup_single_process_ddp()

    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(OPENGAIT / "opengait"))
    import utils  # OpenGait's utils package
    import utils.common

    orig_init_seeds = utils.common.init_seeds

    def init_seeds(seed=0, cuda_deterministic=True):
        return orig_init_seeds(args.seed, cuda_deterministic)

    utils.common.init_seeds = init_seeds
    utils.init_seeds = init_seeds
    # A single process has no gradients or buffers to synchronize. In
    # particular, avoid CUDA collectives on Windows Gloo.
    utils.get_ddp_module = lambda module, *a, **kw: module
    utils.common.get_ddp_module = utils.get_ddp_module
    from synthgait.metrics import install_evaluator
    from synthgait.extensions import install
    install()
    if args.clip_frames:
        if args.features or args.train_diagnostic or "--phase" not in passthrough or passthrough[passthrough.index("--phase")+1] != "test":
            parser.error("--clip-frames requires --phase test without --features or --train-diagnostic")
        from modeling import models
        from synthgait.clips import install as average_clips
        average_clips(getattr(models, cfg["model_cfg"]["model"]), args.clip_frames)
    if os.environ.get('GAIT_RECOMPUTE') == '1' and 'train' in passthrough:
        if cfg['model_cfg']['backbone_cfg']['type'] != 'ResNet9':
            raise ValueError('GAIT_RECOMPUTE only supports ResNet9')
        from modeling.backbones.resnet import ResNet9
        from synthgait.recompute import install as enable_recompute
        enable_recompute(ResNet9)
        print('ResNet9 activation recomputation enabled',flush=True)
    ev = cfg["evaluator_cfg"]
    folder = ROOT / "output" / data["dataset_name"] / cfg["model_cfg"]["model"] / ev["save_name"]
    if args.features:
        from synthgait.metrics import install_features
        install_features(folder / "features")
    elif args.train_diagnostic:
        install_evaluator(folder / f"train_diagnostic_{args.train_diagnostic}_{args.iter or ev['restore_hint']:05d}")
    else:
        suffix = f"_clip{args.clip_frames}" if args.clip_frames else ""
        install_evaluator(folder / f"eval_{args.iter or ev['restore_hint']:05d}{suffix}")

    main_py = OPENGAIT / "opengait" / "main.py"
    sys.argv = [str(main_py), "--cfgs", str(resolved), *passthrough]
    import torch.distributed as dist
    try:
        runpy.run_path(str(main_py), run_name="__main__")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
