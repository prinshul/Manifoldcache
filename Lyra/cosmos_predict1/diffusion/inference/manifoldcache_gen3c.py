import functools
import math
from contextlib import contextmanager

import torch

from cosmos_predict1.diffusion.inference.gen3c_pipeline import Gen3cPipeline
from cosmos_predict1.diffusion.inference.inference_utils import load_model_by_config
from cosmos_predict1.diffusion.model.model_gen3c import DiffusionGen3CModel
from cosmos_predict1.utils import log


def compute_tstar_step(scheduler, num_steps):
    """First sampling step with alpha_bar >= 1/2.

    GEN3C uses EDM noise, x = x0 + sigma * eps with std(x0) = sigma_data, so
    alpha_bar = sigma_data^2 / (sigma_data^2 + sigma^2) and the condition is sigma <= sigma_data.
    """
    scheduler.set_timesteps(num_steps)
    safe = torch.nonzero(scheduler.sigmas[:num_steps] <= scheduler.config.sigma_data).flatten()
    return int(safe.min()) if safe.numel() > 0 else num_steps


class BlockStrideCache:
    """Depth-adaptive block caching for one sampling run.

    The schedule is known before sampling starts, so it is planned up front. In a plain DiT a reused block
    hides everything before it, so some recomputed outputs are never read. Those are not evaluated, and only
    outputs that a later step reuses are stored. The samples are the same as with the unplanned schedule.
    """

    PASSES = 2  # GEN3C calls the network twice per step: conditional, then unconditional

    def __init__(self, num_blocks, num_steps, start_step, shallow_stride=2, deep_stride=3, cooldown_frac=0.0):
        self.num_blocks = num_blocks
        self.num_steps = num_steps
        self.start_step = start_step
        self.shallow_stride = shallow_stride
        self.deep_stride = deep_stride
        self.cooldown_frac = cooldown_frac

        self.run, self.load, self.store = self._plan()  # sets of (step, block)
        self.outputs = {}  # (pass, block) -> cached block output
        self.calls = 0

    def get_stride(self, block, step):
        if step < self.start_step or step / self.num_steps > 1.0 - self.cooldown_frac:
            return 1
        depth = block / max(self.num_blocks - 1, 1)
        return max(1, int(self.shallow_stride + (self.deep_stride - self.shallow_stride) * depth))

    def _plan(self):
        # source[step][block]: the step whose output of `block` is used at `step`
        source, last = [], [None] * self.num_blocks
        for step in range(self.num_steps):
            for block in range(self.num_blocks):
                if last[block] is None or step - last[block] >= self.get_stride(block, step):
                    last[block] = step
            source.append(list(last))

        # Follow the inputs back from the last block of every step to find what is needed.
        run, load, store = set(), set(), set()
        for output_step in range(self.num_steps):
            step = output_step
            for block in reversed(range(self.num_blocks)):
                computed_at = source[step][block]
                if computed_at < step:
                    load.add((step, block))
                    store.add((computed_at, block))
                    step = computed_at
                if (step, block) in run:
                    break
                run.add((step, block))
        return run, load, store

    @contextmanager
    def attach(self, net):
        """Route the blocks of `net` through the cache for the duration of one sampling run."""
        blocks = list(net.blocks.values())
        self.outputs, self.calls = {}, 0
        hook = net.register_forward_pre_hook(self._start_call)
        for i, block in enumerate(blocks):
            block.forward = functools.partial(self._run_block, i, block.forward)
        try:
            yield self
            expected = self.PASSES * self.num_steps
            assert self.calls == expected, f"expected {expected} network calls, got {self.calls}"
        finally:
            hook.remove()
            for block in blocks:
                del block.forward  # back to the class method
            self.outputs = {}

    def _start_call(self, net, args):
        self.current_step, self.current_pass = divmod(self.calls, self.PASSES)
        self.calls += 1

    def _run_block(self, block, forward, x, *args, **kwargs):
        at, key = (self.current_step, block), (self.current_pass, block)
        if at in self.run:
            x = forward(x, *args, **kwargs)
            if at in self.store:
                self.outputs[key] = x
        elif at in self.load:
            x = self.outputs[key]
        return x  # otherwise a later block of this step is reused, so this value is never read

    def skip_rate(self):
        return 1.0 - len(self.run) / (self.num_steps * self.num_blocks)

    def describe(self):
        total = self.PASSES * self.num_steps * self.num_blocks
        return (
            f"{self.num_blocks} blocks, caching from step {self.start_step}/{self.num_steps}, "
            f"shallow_stride={self.shallow_stride}, deep_stride={self.deep_stride}, cooldown={self.cooldown_frac}: "
            f"{self.PASSES * len(self.run)}/{total} block evaluations ({100 * self.skip_rate():.1f}% skipped)"
        )


class CachedGen3CModel(DiffusionGen3CModel):
    def __init__(
        self, config, shallow_stride=2, deep_stride=3, warmup="tstar", warmup_frac=0.10, cooldown_frac=0.0
    ):
        super().__init__(config)
        self.shallow_stride = shallow_stride
        self.deep_stride = deep_stride
        self.warmup = warmup
        self.warmup_frac = warmup_frac
        self.cooldown_frac = cooldown_frac

    @torch.no_grad()
    def generate_samples_from_batch(self, data_batch, *args, num_steps=35, **kwargs):
        if self.warmup == "tstar":
            start_step = compute_tstar_step(self.scheduler, num_steps)
        else:
            start_step = math.ceil(self.warmup_frac * num_steps)

        # Attached per run, because --offload_diffusion_transformer rebuilds the network every time.
        cache = BlockStrideCache(
            len(self.net.blocks), num_steps, start_step, self.shallow_stride, self.deep_stride, self.cooldown_frac
        )
        log.info(f"[ManifoldCache] {cache.describe()}")
        with cache.attach(self.net):
            return super().generate_samples_from_batch(data_batch, *args, num_steps=num_steps, **kwargs)


class CachedGen3cPipeline(Gen3cPipeline):
    def __init__(
        self, *args, shallow_stride=2, deep_stride=3, warmup="tstar", warmup_frac=0.10, cooldown_frac=0.0, **kwargs
    ):
        self.cache_kwargs = dict(
            shallow_stride=shallow_stride,
            deep_stride=deep_stride,
            warmup=warmup,
            warmup_frac=warmup_frac,
            cooldown_frac=cooldown_frac,
        )
        super().__init__(*args, **kwargs)

    def _load_model(self):
        self.model = load_model_by_config(
            config_job_name=self.model_name,
            config_file="cosmos_predict1/diffusion/config/config.py",
            model_class=functools.partial(CachedGen3CModel, **self.cache_kwargs),
        )
