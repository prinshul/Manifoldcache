# ManifoldCache on Lyra

Training-free, data-free feature caching for [Lyra](https://github.com/nv-tlabs/lyra) (4D scene generation with the camera-controlled GEN3C video diffusion transformer).

This folder contains only the code needed for the dynamic multi-view generation step, `cosmos_predict1/diffusion/inference/gen3c_dynamic_sdg.py`. The 3DGS decoder and the training code are in the official repository.

## Setup

Follow the GEN3C part of the setup instructions in the official Lyra repository: **https://github.com/nv-tlabs/lyra/blob/main/Lyra-1/INSTALL.md**

1. Create the environment from `lyra.yaml`, then install `requirements_gen3c.txt`, `openexr==3.2.3`, Transformer Engine and Apex. The other Lyra requirements (`requirements_lyra.txt`, MoGe, Mamba) are not needed here.
2. Download the GEN3C, tokenizer and T5 checkpoints: `CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) python scripts/download_gen3c_checkpoints.py --checkpoint_dir checkpoints`
3. Download the demo videos with their ViPE depth and poses: `huggingface-cli download nvidia/Lyra-Testing-Example --repo-type dataset --local-dir assets/demo`

## Run

```bash
CUDA_HOME=$CONDA_PREFIX PYTHONPATH=$(pwd) torchrun --nproc_per_node=1 cosmos_predict1/diffusion/inference/gen3c_dynamic_sdg_Manifoldcache.py \
    --checkpoint_dir checkpoints \
    --vipe_path assets/demo/dynamic/diffusion_input/rgb/6a71ee0422ff4222884f1b2a3cba6820.mp4 \
    --num_gpus 1 \
    --foreground_masking \
    --multi_trajectory \
    --shallow_stride <S_shallow> --deep_stride <S_deep> --warmup tstar
```

`<S_shallow>` and `<S_deep>` are how many denoising steps the first and last transformer blocks reuse their cached output (defaults 2 and 3). The conditional and unconditional passes are cached separately. All arguments of `gen3c_dynamic_sdg.py` still work, including the `--offload_*` flags. Results are saved to `outputs/exports_<warmup>_<S_shallow>_<S_deep>/<trajectory>/` (e.g. `outputs/exports_tstar_2_3/0/`); pass `--video_save_folder` to choose another folder, or `--no_cache` to run the uncached baseline (saved to `outputs/exports_baseline/`).

**Warmup** is the first, noisiest part of sampling, where every block is recomputed and nothing is cached. By default (`--warmup tstar`) it ends automatically at T*, the first step where ᾱ ≥ ½ (signal outweighs noise). For GEN3C's EDM schedule this is σ ≤ σ_data, step 21 of the default 35; with `--warmup frac`, warmup is the first `--warmup_frac` of steps (default 0.10). **Cooldown** is the last `--cooldown_frac` of steps (default 0), which are also recomputed in full.

The schedule is planned before sampling, so blocks whose output would never be read are not evaluated, and only outputs that are reused later are stored. This does not change the samples. With the defaults, 28.6% of the block evaluations are skipped and the cache takes about 1.7 GiB at 704×1280×121.

## License

The Lyra code is released under the Apache 2.0 License, see [LICENSE](LICENSE) and [ATTRIBUTIONS.md](ATTRIBUTIONS.md). The model weights are released under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license).

## Acknowledgements

Built on the official Lyra implementation, which is based on [GEN3C](https://github.com/nv-tlabs/GEN3C) and [NVIDIA Cosmos](https://github.com/NVIDIA/Cosmos). If you use this code, please also cite Lyra:

```bibtex
@inproceedings{bahmani2026lyra,
   title={Lyra: Generative 3D Scene Reconstruction via Video Diffusion Model Self-Distillation},
   author={Bahmani, Sherwin and Shen, Tianchang and Ren, Jiawei and Huang, Jiahui and Jiang, Yifeng and
            Turki, Haithem and Tagliasacchi, Andrea and Lindell, David B. and Gojcic, Zan and Fidler, Sanja and
            Ling, Huan and Gao, Jun and Ren, Xuanchi},
   booktitle={International Conference on Learning Representations (ICLR)},
   year={2026}
}
```
