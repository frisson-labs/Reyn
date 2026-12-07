"""Parity and regression tests for zero-sync ring-buffer KV cache and codec paths."""

from __future__ import annotations

import copy
import sys
import unittest
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import torch

from reyn.codec import ControllerLabels, CustomV1Codec
from reyn.config import ModelConfig
from reyn.model import CausalTransformer, KVCache, MeleePolicy, TransformerBlock, _ring_valid_mask


def _reference_chronological_step(
    backbone: CausalTransformer,
    encoded_frame: torch.Tensor,
    cache: KVCache,
    reset_mask: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, KVCache]:
    """Reference implementation matching the original chronological ring copy."""
    batch = encoded_frame.shape[0]
    device = encoded_frame.device
    reset = (
        torch.zeros(batch, dtype=torch.bool, device=device)
        if reset_mask is None
        else reset_mask.to(device=device, dtype=torch.bool)
    )
    valid = (
        torch.ones(batch, dtype=torch.bool, device=device)
        if valid_mask is None
        else valid_mask.to(device=device, dtype=torch.bool)
    )
    cache.reset_slots(reset)
    positions = cache.next_position[:, None]
    projected = backbone.input_projection(encoded_frame).unsqueeze(1)
    values = [projected]
    for layer in cast(Sequence[TransformerBlock], backbone.layers):
        assert layer.attention_residual is not None and layer.ffn_residual is not None
        att_in = layer.attention_residual(values)
        normed = layer.attention_norm(att_in)
        attn = layer.attention
        q, k, v = attn._project(normed, positions)
        for b in range(batch):
            if bool(valid[b]):
                w = int(cache.write_position[b].item())
                cache.keys[attn.layer_index, b, w] = k[b, :, 0].detach().to(cache.keys.dtype)
                cache.values[attn.layer_index, b, w] = v[b, :, 0].detach().to(cache.values.dtype)
        lengths = torch.minimum(cache.valid_length + valid.long(), torch.full_like(cache.valid_length, cache.capacity))
        next_write = torch.where(valid, torch.remainder(cache.write_position + 1, cache.capacity), cache.write_position)
        ck = cache.keys.new_zeros((batch, cache.capacity, cache.keys.shape[3], cache.keys.shape[4]))
        cv = cache.values.new_zeros(ck.shape)
        kv = torch.zeros((batch, cache.capacity), dtype=torch.bool, device=device)
        for b in range(batch):
            length = int(lengths[b].item())
            if length == 0:
                continue
            start = (int(next_write[b].item()) - length) % cache.capacity
            idx = (torch.arange(length, device=device) + start) % cache.capacity
            ck[b, :length] = cache.keys[attn.layer_index, b, idx]
            cv[b, :length] = cache.values[attn.layer_index, b, idx]
            kv[b, :length] = True
        mask = kv[:, None, None, :] & valid[:, None, None, None]
        out = attn._sdpa(
            q,
            ck.permute(0, 2, 1, 3).to(q.dtype),
            cv.permute(0, 2, 1, 3).to(q.dtype),
            attention_mask=mask,
            is_causal=False,
        )
        out = torch.where(valid[:, None, None, None], out, 0.0)
        values.append(attn._apply_output_gate(out, normed))
        ffn_in = layer.ffn_residual(values)
        values.append(backbone._ffn_transform(layer, ffn_in))
    hidden = backbone.final_norm(backbone.output_residual(values)).squeeze(1)
    hidden = torch.where(valid.unsqueeze(-1), hidden, 0.0)
    cache.valid_length.copy_(
        torch.minimum(cache.valid_length + valid.long(), torch.full_like(cache.valid_length, cache.capacity))
    )
    cache.write_position.copy_(
        torch.where(valid, torch.remainder(cache.write_position + 1, cache.capacity), cache.write_position)
    )
    cache.next_position.add_(valid.long())
    return hidden, cache


def _small_config(context_length: int = 16) -> ModelConfig:
    return ModelConfig(
        encoder_hidden_size=16,
        item_mlp_layers=1,
        context_length=context_length,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        d_ff=128,
        controller_residual_size=32,
        component_depth=1,
    )


def _clone_cache(cache: KVCache) -> KVCache:
    return KVCache(
        keys=cache.keys.clone(),
        values=cache.values.clone(),
        valid_length=cache.valid_length.clone(),
        write_position=cache.write_position.clone(),
        next_position=cache.next_position.clone(),
    )


class TestRingKVCacheParity(unittest.TestCase):
    def test_ring_valid_mask_truth_table(self) -> None:
        capacity = 8
        lengths = torch.tensor([0, 1, 3, 5, 8], dtype=torch.long)
        next_write = torch.tensor([0, 1, 3, 2, 5], dtype=torch.long)
        mask = _ring_valid_mask(lengths, next_write, capacity)
        expected = torch.tensor(
            [
                [False, False, False, False, False, False, False, False],  # len=0
                [True, False, False, False, False, False, False, False],  # len=1, nw=1 -> [0]
                [True, True, True, False, False, False, False, False],  # len=3, nw=3 -> [0,1,2]
                [True, True, False, False, False, True, True, True],  # len=5, nw=2 -> [5,6,7,0,1]
                [True, True, True, True, True, True, True, True],  # len=8 (full)
            ],
            dtype=torch.bool,
        )
        self.assertTrue(torch.equal(mask, expected))

    def test_step_parity_past_wraparound_and_partial_resets(self) -> None:
        for batch_size in (1, 2, 4):
            with self.subTest(batch_size=batch_size):
                torch.manual_seed(0)
                cfg = _small_config(context_length=12)
                backbone = CausalTransformer(cfg, input_dim=32).eval()
                c_new = backbone.init_cache(batch_size)
                c_ref = _clone_cache(c_new)

                with torch.inference_mode():
                    for step_idx in range(30):
                        frame = torch.randn(batch_size, 32)
                        reset = None
                        if step_idx in (7, 15, 22):
                            reset = torch.zeros(batch_size, dtype=torch.bool)
                            reset[step_idx % batch_size] = True
                        h_new, _ = backbone.step(frame, c_new, reset)
                        h_ref, _ = _reference_chronological_step(backbone, frame, c_ref, reset)
                        self.assertTrue(torch.allclose(h_new, h_ref, atol=1e-5, rtol=1e-5))
                        self.assertTrue(torch.equal(c_new.valid_length, c_ref.valid_length))
                        self.assertTrue(torch.equal(c_new.write_position, c_ref.write_position))
                        self.assertTrue(torch.equal(c_new.next_position, c_ref.next_position))
                        self.assertTrue(torch.allclose(c_new.keys, c_ref.keys, atol=1e-6))
                        self.assertTrue(torch.allclose(c_new.values, c_ref.values, atol=1e-6))

    def test_direct_forward_cached_partial_valid_and_wrapped_partial_buffer(self) -> None:
        torch.manual_seed(7)
        cfg = _small_config(context_length=8)
        backbone = CausalTransformer(cfg, input_dim=32).eval()
        c_new = backbone.init_cache(3)
        c_new.keys.normal_()
        c_new.values.normal_()
        c_new.valid_length.copy_(torch.tensor([0, 4, 8]))
        c_new.write_position.copy_(torch.tensor([0, 2, 5]))
        c_new.next_position.copy_(torch.tensor([0, 20, 40]))
        c_ref = _clone_cache(c_new)

        valid = torch.tensor([False, True, True])
        frame = torch.randn(3, 32)
        with torch.inference_mode():
            h_new, _ = backbone._cached_frame(frame, c_new, None, valid)
            h_ref, _ = _reference_chronological_step(backbone, frame, c_ref, None, valid)
        self.assertTrue(torch.allclose(h_new, h_ref, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.equal(h_new[0], torch.zeros_like(h_new[0])))
        self.assertTrue(torch.equal(c_new.keys[:, 0], c_ref.keys[:, 0]))
        self.assertTrue(torch.equal(c_new.valid_length, c_ref.valid_length))
        self.assertTrue(torch.equal(c_new.write_position, c_ref.write_position))

    def test_validation_errors_preserved(self) -> None:
        cfg = _small_config(context_length=8)
        policy = MeleePolicy(cfg).eval()
        cache = policy.backbone.init_cache(2)
        frame = torch.zeros(2, policy.encoder.output_dim)

        bad_len = _clone_cache(cache)
        bad_len.valid_length[1] = 9
        with self.assertRaisesRegex(ValueError, "valid_length"):
            policy.backbone.step(frame, bad_len)

        bad_wp = _clone_cache(cache)
        bad_wp.write_position[0] = 8
        with self.assertRaisesRegex(ValueError, "write_position"):
            policy.backbone.step(frame, bad_wp)

        bad_np = _clone_cache(cache)
        bad_np.next_position[1] = -1
        with self.assertRaisesRegex(ValueError, "next_position"):
            policy.backbone.step(frame, bad_np)

        attn = cast(TransformerBlock, policy.backbone.layers[0]).attention
        orig_idx = attn.layer_index
        try:
            attn.layer_index = 99
            with self.assertRaisesRegex(IndexError, "cache layer index"):
                attn.forward_cached(
                    torch.zeros(2, 1, cfg.d_model),
                    torch.zeros(2, 1, dtype=torch.long),
                    cache,
                    torch.ones(2, dtype=torch.bool),
                )
        finally:
            attn.layer_index = orig_idx

    def test_codec_bijective_roundtrip_and_bounds(self) -> None:
        codec = CustomV1Codec()
        b_all = torch.arange(codec.vocabulary_sizes[0])
        s_all = torch.arange(codec.vocabulary_sizes[1])
        rt_b = codec.encode(codec.decode(ControllerLabels(b_all, torch.zeros_like(b_all))).as_packed_tensor())
        rt_s = codec.encode(codec.decode(ControllerLabels(torch.zeros_like(s_all), s_all)).as_packed_tensor())
        self.assertTrue(torch.equal(rt_b.buttons, b_all))
        self.assertTrue(torch.equal(rt_s.main_stick, s_all))

        with self.assertRaisesRegex(ValueError, "buttons labels"):
            codec.decode(ControllerLabels(torch.tensor([-1]), torch.tensor([0])))
        with self.assertRaisesRegex(ValueError, "main_stick labels"):
            codec.decode(ControllerLabels(torch.tensor([0]), torch.tensor([codec.vocabulary_sizes[1]])))

    def test_reyn_doubles_sibling_parity(self) -> None:
        pair_root = str(Path(__file__).resolve().parents[1] / "pair")
        if pair_root not in sys.path:
            sys.path.insert(0, pair_root)
        from reyn_doubles.config import ModelConfig as DoublesConfig  # type: ignore[import-not-found]
        from reyn_doubles.model import CausalTransformer as DoublesTransformer  # type: ignore[import-not-found]

        torch.manual_seed(11)
        cfg = DoublesConfig(
            encoder_hidden_size=16,
            item_mlp_layers=1,
            context_length=10,
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            d_ff=128,
            controller_residual_size=32,
            component_depth=1,
        )
        backbone = DoublesTransformer(cfg, input_dim=24).eval()
        c1 = backbone.init_cache(4)
        c2 = copy.deepcopy(c1)
        with torch.inference_mode():
            for t in range(25):
                x = torch.randn(4, 24)
                rst = torch.tensor([t == 12, False, t == 18, False]) if t in (12, 18) else None
                h1, _ = backbone.step(x, c1, rst)
                self.assertTrue(torch.isfinite(h1).all())
                if t == 12:
                    self.assertEqual(int(c1.valid_length[0].item()), 1)
                    self.assertEqual(int(c1.next_position[0].item()), 1)
            self.assertEqual(int(c1.valid_length[1].item()), 10)
            self.assertEqual(int(c1.write_position[1].item()), 25 % 10)
            self.assertEqual(int(c2.valid_length.sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
