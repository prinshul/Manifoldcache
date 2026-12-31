import math

import torch
import torch.nn as nn

from sgm.modules.diffusionmodules.util import timestep_embedding


def compute_tstar_step(sigmas):
    """First sampling step with alpha_bar >= 1/2.

    SV4D 2.0 uses x = x0 + sigma * eps with unit-variance x0 (VScalingWithEDMcNoise), so
    alpha_bar = 1 / (1 + sigma^2) and the condition is sigma <= 1.
    """
    safe = torch.nonzero(sigmas <= 1.0).flatten()
    return int(safe.min()) if safe.numel() > 0 else len(sigmas)


class StrideCachedUNet(nn.Module):
    """SpatialUNetModelWithTime with depth-adaptive block caching. Call start() before every sampling run.

    The schedule is known before sampling starts, so it is planned up front. A reused block hides the blocks
    that feed only into it, so some recomputed outputs are never read. Those are not evaluated, and only
    outputs that a later step reuses are stored. The samples are the same as with the unplanned schedule.
    """

    def __init__(
        self, unet, shallow_stride=2, deep_stride=3, warmup="tstar", warmup_frac=0.10, cooldown_frac=0.0
    ):
        super().__init__()
        self.unet = unet
        self.shallow_stride = shallow_stride
        self.deep_stride = deep_stride
        self.warmup = warmup
        self.warmup_frac = warmup_frac
        self.cooldown_frac = cooldown_frac

        n_enc, n_dec = len(unet.input_blocks), len(unet.output_blocks)
        enc, dec = [f"enc_{i}" for i in range(n_enc)], [f"dec_{i}" for i in range(n_dec)]
        self.depth = {name: i / max(n_enc - 1, 1) for i, name in enumerate(enc)}
        self.depth["mid"] = 1.0
        self.depth.update({name: 1.0 - i / max(n_dec - 1, 1) for i, name in enumerate(dec)})

        # Blocks whose outputs each block reads: the previous block and, in the decoder, the skip connection
        order = enc + ["mid"] + dec
        self.inputs = {name: [order[i - 1]] if i > 0 else [] for i, name in enumerate(order)}
        for i, name in enumerate(dec):
            self.inputs[name].append(enc[n_enc - 1 - i])
        self.last_block = order[-1]

        self.outputs = {}  # block -> cached output
        self.step = None  # None outside a sampling run
        self.evaluated = 0
        self.total = 0

    def get_stride(self, block, step):
        if step < self.start_step or step / self.num_steps > 1.0 - self.cooldown_frac:
            return 1
        return max(1, int(self.shallow_stride + (self.deep_stride - self.shallow_stride) * self.depth[block]))

    def _plan(self):
        # source[step][block]: the step whose output of `block` is used at `step`
        source, last = [], {}
        for step in range(self.num_steps):
            for block in self.depth:
                if block not in last or step - last[block] >= self.get_stride(block, step):
                    last[block] = step
            source.append(dict(last))

        # Follow the inputs back from the last block of every step to find what is needed.
        run, load, store = set(), set(), set()  # sets of (step, block)
        todo = [(step, self.last_block) for step in range(self.num_steps)]
        while todo:
            step, block = todo.pop()
            computed_at = source[step][block]
            if computed_at < step:
                load.add((step, block))
                store.add((computed_at, block))
            if (computed_at, block) not in run:
                run.add((computed_at, block))
                todo += [(computed_at, name) for name in self.inputs[block]]
        return run, load, store

    def start(self, sigmas):
        """Begin a sampling run with noise levels `sigmas` (one per step, without the final zero)."""
        assert self.step is None, f"the previous run stopped at step {self.step} of {self.num_steps}"
        self.num_steps = len(sigmas)
        if self.warmup == "tstar":
            self.start_step = compute_tstar_step(sigmas)
        else:
            self.start_step = math.ceil(self.warmup_frac * self.num_steps)
        self.run, self.load, self.store = self._plan()
        self.step = 0
        if self.total == 0:
            print(f"[ManifoldCache] {self.describe()}")

    def _run_block(self, name, module, inputs, emb, **kwargs):
        at = (self.step, name)
        if at in self.run:
            h = module(torch.cat(inputs, dim=1) if len(inputs) > 1 else inputs[0], emb, name=name, **kwargs)
            if at in self.store:
                self.outputs[name] = h
            return h
        if at in self.load:
            return self.outputs[name]
        return None  # every block that reads this output is reused at this step

    def forward(self, x, timesteps, y=None, **kwargs):
        assert self.step is not None, "call start() before sampling"

        # Same as SpatialUNetModelWithTime.forward, with every block going through the cache
        unet = self.unet
        emb = unet.time_embed(timestep_embedding(timesteps, unet.model_channels, repeat_only=False))
        if unet.num_classes is not None:
            emb = emb + unet.label_emb(y)

        h, hs = x, []
        for i, module in enumerate(unet.input_blocks):
            h = self._run_block(f"enc_{i}", module, [h], emb, **kwargs)
            hs.append(h)
        h = self._run_block("mid", unet.middle_block, [h], emb, **kwargs)
        for i, module in enumerate(unet.output_blocks):
            h = self._run_block(f"dec_{i}", module, [h, hs.pop()], emb, **kwargs)

        self.step += 1
        if self.step == self.num_steps:  # free the cache before the VAE decodes
            self.evaluated += len(self.run)
            self.total += self.num_steps * len(self.depth)
            self.outputs, self.step = {}, None
        return unet.out(h.type(x.dtype))

    def describe(self):
        total = self.num_steps * len(self.depth)
        return (
            f"{len(self.depth)} blocks, caching from step {self.start_step}/{self.num_steps}, "
            f"shallow_stride={self.shallow_stride}, deep_stride={self.deep_stride}, cooldown={self.cooldown_frac}: "
            f"{len(self.run)}/{total} block evaluations per run ({100 * (1 - len(self.run) / total):.1f}% skipped)"
        )
