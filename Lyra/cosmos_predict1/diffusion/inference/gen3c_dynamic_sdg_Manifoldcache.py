"""
gen3c_dynamic_sdg.py with ManifoldCache. Takes the same arguments, plus the ManifoldCache ones below.

Usage:
  torchrun --nproc_per_node=1 cosmos_predict1/diffusion/inference/gen3c_dynamic_sdg_Manifoldcache.py \
      --checkpoint_dir checkpoints --vipe_path <clip.mp4> --foreground_masking --multi_trajectory \
      --shallow_stride 2 --deep_stride 3 --warmup tstar
  (add --no_cache for the uncached baseline)
"""

import argparse
import functools
import sys
import time

import torch

from cosmos_predict1.diffusion.inference import gen3c_dynamic_sdg as sdg
from cosmos_predict1.diffusion.inference.manifoldcache_gen3c import CachedGen3cPipeline
from cosmos_predict1.utils import log


def parse_arguments():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, usage=argparse.SUPPRESS)
    group = parser.add_argument_group("ManifoldCache")
    group.add_argument("--shallow_stride", type=int, default=2, help="Reuse interval of the first DiT block")
    group.add_argument("--deep_stride", type=int, default=3, help="Reuse interval of the last DiT block")
    group.add_argument(
        "--warmup",
        type=str.lower,
        default="tstar",
        choices=["tstar", "t*", "frac"],
        help="'tstar': no caching before T*, the first step with sigma <= sigma_data (default). "
        "'frac': no caching for the first --warmup_frac of steps.",
    )
    group.add_argument("--warmup_frac", type=float, default=0.10, help="Used with --warmup frac")
    group.add_argument("--cooldown_frac", type=float, default=0.0, help="Fraction of steps with no caching at the end")
    group.add_argument("--no_cache", action="store_true", help="Run the original pipeline without caching")
    cache_args, remaining = parser.parse_known_args()
    cache_args.warmup = "frac" if cache_args.warmup == "frac" else "tstar"
    if min(cache_args.shallow_stride, cache_args.deep_stride) < 1:
        parser.error("--shallow_stride and --deep_stride must be at least 1")

    if "-h" in remaining or "--help" in remaining:
        parser.print_help()
    sys.argv[1:] = remaining
    args = sdg.parse_arguments()
    if not any(a.split("=")[0] == "--video_save_folder" for a in remaining):
        warmup_tag = "tstar" if cache_args.warmup == "tstar" else f"frac{cache_args.warmup_frac:g}"
        tag = "baseline" if cache_args.no_cache else f"{warmup_tag}_{cache_args.shallow_stride}_{cache_args.deep_stride}"
        args.video_save_folder = f"outputs/exports_{tag}"
    return args, cache_args


if __name__ == "__main__":
    # gen3c_dynamic_sdg.py calls torch.enable_grad(False), which does not turn gradients off.
    # Do it here for both modes, so that --no_cache is a fair timing baseline.
    torch.set_grad_enabled(False)
    args, cache_args = parse_arguments()
    if not cache_args.no_cache:
        # demo() builds its pipeline from this name; everything else in the script is unchanged.
        sdg.Gen3cPipeline = functools.partial(
            CachedGen3cPipeline,
            shallow_stride=cache_args.shallow_stride,
            deep_stride=cache_args.deep_stride,
            warmup=cache_args.warmup,
            warmup_frac=cache_args.warmup_frac,
            cooldown_frac=cache_args.cooldown_frac,
        )

    # Same as the __main__ block of gen3c_dynamic_sdg.py
    if args.prompt is None:
        args.prompt = ""
    args.disable_guardrail = True
    args.disable_prompt_upsampler = True
    save_folder = args.video_save_folder  # demo_multi_trajectory changes it per trajectory
    start = time.time()
    if args.multi_trajectory:
        sdg.demo_multi_trajectory(args)
    else:
        sdg.demo(args)
    log.info(f"Saved to {save_folder}, total time: {time.time() - start:.1f}s")
