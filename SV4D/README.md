# ManifoldCache on SV4D 2.0

Training-free, data-free feature caching for [SV4D 2.0](https://github.com/Stability-AI/generative-models) (Stable Video 4D 2.0: multi-view video generation from a single video).

This folder contains only the code needed for SV4D 2.0 inference, `scripts/sampling/simple_video_sample_4d2.py`. The other models and the training code are in the official repository.

## Setup

Follow the setup instructions in the official repository: **https://github.com/Stability-AI/generative-models#installation**

1. Install PyTorch and the requirements (`pip install -r requirements/pt2.txt`). Installing `sgm` and `sdata` is not needed here.
2. Download the checkpoint from [stabilityai/sv4d2.0](https://huggingface.co/stabilityai/sv4d2.0) (accept its license first) into `checkpoints/`:

```bash
huggingface-cli download stabilityai/sv4d2.0 sv4d2.safetensors --local-dir checkpoints
```

## Run

```bash
python scripts/sampling/simple_video_sample_4d2_Manifoldcache.py \
    --input_path assets/sv4d_videos/camel.gif \
    --shallow_stride <S_shallow> --deep_stride <S_deep> --warmup tstar
```

`<S_shallow>` and `<S_deep>` are how many denoising steps the shallowest and deepest UNet blocks reuse their cached output (defaults 2 and 3). All arguments of `simple_video_sample_4d2.py` still work, e.g. `--num_steps`, `--n_frames`, `--encoding_t` and `--decoding_t`. Videos are saved to `outputs/exports_<warmup>_<S_shallow>_<S_deep>/sv4d2/` (e.g. `outputs/exports_tstar_2_3/sv4d2/`); pass `--output_folder` to choose another folder, or `--no_cache` to run the uncached baseline (saved to `outputs/exports_baseline/sv4d2/`).

For the 8-view model, download `sv4d2_8views.safetensors` from the same page and add `--model_path checkpoints/sv4d2_8views.safetensors`.

**Warmup** is the first, noisiest part of sampling, where every block is recomputed and nothing is cached. By default (`--warmup tstar`) it ends automatically at T*, the first step where ᾱ ≥ ½ (signal outweighs noise). For the noise schedule of SV4D 2.0 this is σ ≤ 1, step 36 of the default 50; with `--warmup frac`, warmup is the first `--warmup_frac` of steps (default 0.10). **Cooldown** is the last `--cooldown_frac` of steps (default 0), which are also recomputed in full.

The schedule is planned before sampling, so blocks whose output would never be read are not evaluated, and only outputs that are reused later are stored. This does not change the samples. With the defaults, 14.7% of the UNet block evaluations are skipped.

## License

The code is released under the MIT License, see [LICENSE-CODE](LICENSE-CODE). The model weights have their own license, see their Hugging Face page.

## Acknowledgements

Built on the official Stability AI implementation. If you use this code, please also cite SV4D 2.0:

```bibtex
@article{yao2025sv4d2,
   title={{SV4D 2.0}: Enhancing Spatio-Temporal Consistency in Multi-View Video Diffusion for High-Quality 4D Generation},
   author={Yao, Chun-Han and Xie, Yiming and Voleti, Vikram and Jiang, Huaizu and Jampani, Varun},
   journal={arXiv preprint arXiv:2503.16396},
   year={2025}
}
```
