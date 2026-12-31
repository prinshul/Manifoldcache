"""
simple_video_sample_4d2.py with ManifoldCache. Takes the same arguments, plus the ManifoldCache ones below.

Usage:
  python scripts/sampling/simple_video_sample_4d2_Manifoldcache.py --input_path assets/sv4d_videos/camel.gif \
      --shallow_stride 2 --deep_stride 3 --warmup tstar
  (add --no_cache for the uncached baseline)
"""

import argparse
import sys
import time

import simple_video_sample_4d2 as base  # first: it puts the repository root on sys.path
from manifoldcache_sv4d import StrideCachedUNet
from scripts.demo.sv4d_helpers import init_sampling_no_st


def parse_arguments():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, usage=argparse.SUPPRESS)
    group = parser.add_argument_group("ManifoldCache")
    group.add_argument("--shallow_stride", type=int, default=2, help="Reuse interval of the shallowest UNet blocks")
    group.add_argument("--deep_stride", type=int, default=3, help="Reuse interval of the deepest UNet blocks")
    group.add_argument(
        "--warmup",
        type=str.lower,
        default="tstar",
        choices=["tstar", "t*", "frac"],
        help="'tstar': no caching before T*, the first step with sigma <= 1 (default). "
        "'frac': no caching for the first --warmup_frac of steps.",
    )
    group.add_argument("--warmup_frac", type=float, default=0.10, help="Used with --warmup frac")
    group.add_argument("--cooldown_frac", type=float, default=0.0, help="Fraction of steps with no caching at the end")
    group.add_argument("--no_cache", action="store_true", help="Run the original sampling without caching")
    args, remaining = parser.parse_known_args()
    args.warmup = "frac" if args.warmup == "frac" else "tstar"
    if min(args.shallow_stride, args.deep_stride) < 1:
        parser.error("--shallow_stride and --deep_stride must be at least 1")

    if "-h" in remaining or "--help" in remaining:
        parser.print_help()
    elif not any(a.split("=")[0] in ("--output_folder", "--output-folder", "-o") for a in remaining):
        warmup_tag = "tstar" if args.warmup == "tstar" else f"frac{args.warmup_frac:g}"
        tag = "baseline" if args.no_cache else f"{warmup_tag}_{args.shallow_stride}_{args.deep_stride}"
        remaining.append(f"--output_folder=outputs/exports_{tag}")
    return args, remaining


def enable_cache(args):
    """Cache the SV4D 2.0 UNet inside simple_video_sample_4d2.sample(), which is otherwise unchanged."""
    load_model, run_img2vid = base.load_model, base.run_img2vid

    def cached_load_model(*model_args, **kwargs):
        model, filter = load_model(*model_args, **kwargs)
        model.model.diffusion_model = StrideCachedUNet(
            model.model.diffusion_model,
            shallow_stride=args.shallow_stride,
            deep_stride=args.deep_stride,
            warmup=args.warmup,
            warmup_frac=args.warmup_frac,
            cooldown_frac=args.cooldown_frac,
        )
        return model, filter

    def cached_run_img2vid(version_dict, model, *sample_args, **kwargs):
        # One sampling run per window of frames. run_img2vid builds its sampler from the same options.
        sampler, _, _ = init_sampling_no_st(options={**version_dict["options"], "num_frames": version_dict["T"]})
        model.model.diffusion_model.start(sampler.discretization(sampler.num_steps, do_append_zero=False))
        return run_img2vid(version_dict, model, *sample_args, **kwargs)

    base.load_model = cached_load_model
    base.run_img2vid = cached_run_img2vid


if __name__ == "__main__":
    args, sys.argv[1:] = parse_arguments()
    if not args.no_cache:
        enable_cache(args)
    start_time = time.time()
    base.Fire(base.sample)
    print(f"Total time: {time.time() - start_time:.1f}s")
