"""Single-GPU launcher for OpenGait (works on Windows).

OpenGait's ``opengait/main.py`` expects to be started through
``torch.distributed.launch`` with the NCCL backend, which Windows does not have.
This launcher keeps the submodule untouched and instead:

* runs from the project root, so ``output/`` and config paths live in this repo;
* starts a one-process "distributed" group (gloo on Windows, nccl elsewhere);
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


def resolve_config(cfg_path: Path, seed: int) -> Path:
    """Write a copy of the config with the seed suffix applied to save_name."""
    import yaml

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section in ("trainer_cfg", "evaluator_cfg"):
        if section in cfg and "save_name" in cfg[section]:
            cfg[section]["save_name"] = f"{cfg[section]['save_name']}_seed{seed}"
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

    orig_init = dist.init_process_group

    def init_process_group(backend=None, *args, **kwargs):
        return orig_init("gloo", *args, **kwargs)

    # gloo cannot all_gather / broadcast CUDA tensors; with one process both
    # operations are the identity, so short-circuit them.
    def all_gather(tensor_list, tensor, *args, **kwargs):
        tensor_list[0] = tensor

    def broadcast(tensor, src, *args, **kwargs):
        return None

    dist.init_process_group = init_process_group
    dist.all_gather = all_gather
    dist.broadcast = broadcast
    torch.distributed.init_process_group = init_process_group


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfgs", required=True, help="config path, relative to the project root or absolute")
    parser.add_argument("--seed", type=int, default=0)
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

    resolved = resolve_config(cfg_path, args.seed)
    setup_single_process_ddp()

    sys.path.insert(0, str(OPENGAIT / "opengait"))
    import utils  # OpenGait's utils package
    import utils.common

    orig_init_seeds = utils.common.init_seeds

    def init_seeds(seed=0, cuda_deterministic=True):
        return orig_init_seeds(args.seed, cuda_deterministic)

    utils.common.init_seeds = init_seeds
    utils.init_seeds = init_seeds

    main_py = OPENGAIT / "opengait" / "main.py"
    sys.argv = [str(main_py), "--cfgs", str(resolved), *passthrough]
    runpy.run_path(str(main_py), run_name="__main__")


if __name__ == "__main__":
    main()
