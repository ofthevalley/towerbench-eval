"""A clash-ai network (github.com/ethan-mcgee/clash-ai) on its own crforge observations.

Decoding is clash-ai's ``NetPolicy`` with its default settings (temperature 1, card temperature 1,
tile temperature 1, top-p 1): the type of action is sampled from the network's distribution under
the mask, then the tile for a play. This is how clash-ai's own scorecards play its checkpoints.
The only change is the random source: each seat of each game draws from its own generator, so a
game's draws do not depend on which other games share the batch.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

from . import Bot


def _sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _draw(probs: np.ndarray, u: np.ndarray) -> np.ndarray:
    """clash-ai's ``_sample`` with one uniform per row given."""
    cdf = np.cumsum(probs, axis=1)
    x = np.maximum(u[:, None], 1e-9) * cdf[:, -1:]
    return np.minimum((cdf < x).sum(1), probs.shape[1] - 1).astype(np.int64)


class ClashAINet(Bot):
    def __init__(self, checkpoint: str, device: str = "auto", sha256: str | None = None,
                 torch_threads: int = 1):
        import torch

        torch.set_num_threads(int(torch_threads))
        from clashai.model.policy import load_net

        self.checkpoint_sha256 = _sha256(checkpoint)
        if sha256 and sha256 != self.checkpoint_sha256:
            raise ValueError(f"checkpoint sha256 {self.checkpoint_sha256} != expected {sha256}")
        if device == "auto":
            # a worker can be told its device (a GPU in exclusive mode takes one process only)
            device = os.environ.get("TOWERBENCH_TORCH_DEVICE") or (
                "cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        self.net, ckpt = load_net(checkpoint, device)
        self.net.fp32_heads = True
        # bf16 autocast as clash-ai uses on GPUs that have it (compute capability 8.0+); fp32 otherwise
        self.bf16 = self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.step = ckpt.get("step")
        self.rngs: dict[tuple[int, int], np.random.Generator] = {}

    def bind(self, vector, registry=None):
        self.vector = vector
        s, spec = vector.schema, self.net.spec
        assert s.header_ints == spec.header_ints and s.entity_ints == spec.entity_ints
        assert s.actions == spec.actions and len(vector.vocabulary) == spec.vocab, \
            "the engine's layout or vocabulary differs from the model's"
        assert all(list(s.header[k]) == v for k, v in spec.header.items() if k != "reserved"), \
            "header fields moved"
        self.count = s.header["entity_count"][0]

    def begin(self, env, seat, game):
        self.rngs[(env, seat)] = game.rng

    def end(self, env, seat):
        self.rngs.pop((env, seat), None)

    def act(self, envs, seats):
        import torch

        from clashai.model.policy import tile_probs, type_probs

        v = self.vector
        obs = v.observations[envs, seats]
        masks = v.masks[envs, seats]
        rngs = [self.rngs[(e, s)] for e, s in zip(envs.tolist(), seats.tolist())]
        spec, net, dev = self.net.spec, self.net, self.device
        b = len(obs)
        hi, ei = spec.header_ints, spec.entity_ints
        with torch.no_grad():
            counts = np.minimum(obs[:, self.count], net.config.max_entities)
            width = max(1, int(counts.max()))
            ents = obs[:, hi:hi + width * ei].reshape(b, width, ei)
            valid = np.arange(width)[None, :] < counts[:, None]
            header = torch.from_numpy(np.ascontiguousarray(obs[:, :hi])).to(dev)
            mask = torch.from_numpy(np.asarray(masks, dtype=bool)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
                out = net(header, torch.from_numpy(np.ascontiguousarray(ents)).to(dev),
                          torch.from_numpy(valid).to(dev))
                probs = type_probs(out["type_logits"].float(), spec.type_mask(mask), 1.0, 1.0)
                u = np.array([r.random() for r in rngs])
                kind = _draw(probs.cpu().numpy(), u)
                tile = np.zeros(b, np.int64)
                play = np.flatnonzero((kind >= 1) & (kind <= spec.hand_slots))
                if len(play):
                    rows = torch.from_numpy(play).to(dev)
                    slot = torch.from_numpy(kind[play] - 1).to(dev)
                    tp = tile_probs(net.tile_logits(out, rows, slot).float(),
                                    spec.tile_mask(mask[rows], slot), 1.0, 1.0)
                    u2 = np.array([rngs[i].random() for i in play.tolist()])
                    tile[play] = _draw(tp.cpu().numpy(), u2)
        actions = spec.encode(torch.from_numpy(kind), torch.from_numpy(tile)).numpy()
        return actions.astype(np.int32)

    def describe(self):
        return {"kind": "clash-ai PolicyNet", "checkpoint_sha256": self.checkpoint_sha256,
                "step": self.step,
                "decoding": "clash-ai NetPolicy defaults: sample type then tile, temperature 1, "
                            "card temperature 1, tile temperature 1, top-p 1",
                "device_class": self.device.type, "bf16_autocast": self.bf16}


def make(**kwargs) -> ClashAINet:
    return ClashAINet(**kwargs)
