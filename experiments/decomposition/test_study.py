"""Offline checks for accounting, masking, attribution and attention readouts."""
from importlib.util import find_spec
import unittest


@unittest.skipUnless(find_spec("numpy"), "NumPy required")
class DecompositionTests(unittest.TestCase):
    def test_align(self):
        import numpy as np
        from dapc.decomposition import align
        a = np.arange(16).reshape(2, 2, 4)
        maps = np.array([[0, 1, 2, 3], [2, 0, 3, 1]])
        np.testing.assert_array_equal(align(np.take_along_axis(a, maps[None], -1), maps), a)
        for bad in (maps[::-1], maps.astype(float), maps[:, :3], np.zeros_like(maps)):
            with self.assertRaises(ValueError):
                align(a, bad)

    def test_three_component_scores(self):
        import numpy as np
        from dapc.decomposition import decompose
        from .three import profiles, published_curve
        from .study import reference
        curve = published_curve()
        np.testing.assert_allclose(curve.mean(0), [22.2, 57.7, 20.1], atol=.005)
        x, neg = reference()
        grid = x[0].copy()
        old = decompose(grid)
        a, errors = profiles(grid, neg[0])
        self.assertLess(max(errors.values()), 1e-10)
        np.testing.assert_allclose(a["Q"], old["R"] + old["D"], atol=1e-12)
        np.testing.assert_allclose(a["I"] + a["S"], a["B"])
        np.testing.assert_allclose(a["Q"], a["A"] - (a["A"] + 3*a["F"])/4, atol=1e-12)
        np.testing.assert_array_equal(a["N"], a["A"] - a["L"])
        # Replacing all other orders can change I and S but not the original-order scores.
        grid[:, 1:] = 0
        alt, _ = profiles(grid, neg[0])
        self.assertFalse(np.array_equal(a["I"], alt["I"]))
        for key in ("N", "Q", "B"):
            np.testing.assert_array_equal(alt[key], a[key])

    def test_signed_scores(self):
        import numpy as np
        from dapc.decomposition import decompose, variance_shares
        from .study import analyze_block
        rng = np.random.default_rng(0)
        x = rng.random((4, 4, 1024)).astype("f")
        negative = rng.random(1024).astype("f")
        scores, gaps, err = analyze_block(x, negative)
        f = x[1:, 0].astype(float).mean(0)
        q = scores["R"] + scores["D"]
        np.testing.assert_allclose(sum(scores.values()), x[0, 0])
        np.testing.assert_allclose(q, .75*(x[0, 0]-f))
        np.testing.assert_allclose(4*q/3 + f-negative, x[0, 0].astype(float)-negative)
        self.assertAlmostEqual(gaps["gap_R"] + gaps["gap_D"], gaps["gap_Q"])
        self.assertLess(max(err), 1e-10)
        self.assertTrue((scores["D"] < 0).any())
        constant = np.ones((4, 4, 9))
        self.assertTrue(np.all(decompose(constant)["D"] == 0))
        with self.assertRaises(ValueError):
            variance_shares(constant)
        constant[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decompose(constant)

    def test_seven_terms_and_four_projections(self):
        import numpy as np
        from dapc.decomposition import variance_shares
        from .layers import moments, fractions
        rng = np.random.default_rng(24)
        maps = np.stack([np.roll(np.arange(19), j) for j in range(4)])
        x = rng.random((4, 4, 5, 19))
        stats = moments(x, maps)
        for l, shares in enumerate(fractions(stats)):
            r = variance_shares(np.delete(x[:, :, l], maps[:, 0], axis=-1))
            old = [r["t"], r["p"]+r["pt"], r["q"]+r["qt"]+r["qp"]+r["qpt"]]
            np.testing.assert_allclose([shares[0], shares[1], shares[2:].sum()], old)
            self.assertAlmostEqual(shares[2], r["q"]+r["qt"])
        x[..., maps[:, 0]] = 1000000
        np.testing.assert_array_equal(stats, moments(x, maps))
        with self.assertRaises(ValueError):
            fractions(np.zeros_like(stats))

    def test_layer_statistics(self):
        import numpy as np
        from .layers import archived_curve, layer_blocks
        from .comparison import read, summarize
        curve = archived_curve()
        np.testing.assert_allclose(curve.mean(0), [50.94379, 47.65598, 1.04142, .35881], atol=.00001)
        self.assertEqual(curve[:, 2:].sum(1).argmax(), 22)
        with read("paired") as z:
            grid = summarize(layer_blocks(), z["sids"], z["values"])["macro"]
            with self.assertRaises(ValueError):
                summarize(layer_blocks(), z["sids"][::-1], z["values"])
        np.testing.assert_allclose(grid[1, 1, 1], curve, atol=.00001)
        results = grid.mean(-2)[..., 2:].sum(-1).ravel()
        np.testing.assert_allclose(results, [12.85, 5.14, 6.46, 3.29, 27.16, 22.49, 2.58, 1.40], atol=.005)
        with read("prefix") as z:
            p = summarize(layer_blocks(), z["sids"], z["values"])["macro"]
            np.testing.assert_allclose(p[0], curve, atol=.0001)
            np.testing.assert_allclose(p.mean(1)[:, 2:].sum(-1), [1.4002, 22.7679, 17.1754], atol=.0001)
        with read("paper") as z:
            x = z["values"]
            self.assertEqual(x.shape, (300, 2, 28, 28, 4))
            np.testing.assert_allclose(x.sum(-1), 1, atol=1e-6)
            by_layer = 100*x[:, 0].mean((0, 2), dtype=np.float64)
            self.assertTrue((by_layer[:, 3] > by_layer[:, 2]).all())
            np.testing.assert_allclose(by_layer.mean(0), [23.24, 59.65, 3.26, 13.85], atol=.005)

    def test_profiles_and_masks(self):
        import numpy as np
        from .study import blocks, reference, analyze_block
        from .paper_inputs import encode
        pos, neg = reference()
        self.assertEqual(pos.shape, (len(blocks()), 4, 4, 1024))
        self.assertEqual(neg.shape, (261, 1024))
        self.assertLess(max(analyze_block(pos[5], neg[5])[-1]), 1e-10)

        def tok(text, **kwargs):
            return {"input_ids": [ord(c) for c in text],
                    "offset_mapping": [(j, j+1) for j in range(len(text))]}
        sources, maps = encode(tok, ["Hi", "abc"], [[0, 1], [1, 0]])
        self.assertEqual(maps, [[-1, 1, 2, 3, 4, 5], [4, 5, -1, -1, 1, 2]])
        self.assertEqual(sources[1][maps[1][4]], ord("b"))


@unittest.skipUnless(all(find_spec(lib) for lib in ("numpy", "torch", "transformers")),
                     "Install the compressor environment for native CPU checks")
class AttentionTests(unittest.TestCase):
    def test_native_attention(self):
        import numpy as np
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from .measure_layers import read_layers
        from .paper_score import read_last, split
        from .paired import shares
        from .layers import fractions, moments

        torch.manual_seed(122)
        rng = np.random.default_rng(122)
        cfg = Qwen2Config(vocab_size=70, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
        cfg._attn_implementation = "sdpa"
        model = Qwen2ForCausalLM(cfg).eval()
        eager = Qwen2Config(**cfg.to_dict())
        eager._attn_implementation = "eager"
        oracle = Qwen2ForCausalLM(eager).eval()
        oracle.load_state_dict(model.state_dict())
        ids = rng.integers(0, 69, 16)
        maps = np.stack([np.roll(np.arange(16), j) for j in range(4)])
        suffix = rng.integers(0, 69, (4, 6))
        counts = np.array([3, 6, 5, 2])
        prompts = [row[:n].tolist() for n, row in zip(counts, suffix)]
        a = read_layers(model, ids, maps, prompts, heads=True)
        trimmed = read_layers(model, ids, maps, prompts, exclude_prefix=1)
        lengths = np.array([16, 14, 15, 11])
        inv = maps.argsort(1)
        inv[(inv >= lengths[:, None]) | (inv == 0)] = -1
        b = read_last(model, ids[maps], lengths, suffix, counts, inv)
        with torch.inference_mode():
            for j, order in enumerate(maps):
                for k, n in enumerate(counts):
                    for length in {16, lengths[j]}:
                        seq = np.r_[ids[order][:length], suffix[k, :n]]
                        out = oracle(input_ids=torch.tensor(seq[None]), use_cache=False,
                                     output_attentions=True)
                        y = torch.stack([x[0, :, -n:, :length] for x in out.attentions])
                        if length == 16:
                            expected = torch.stack((y[:, :, -1], y.mean(2)))[..., order.argsort()]
                            torch.testing.assert_close(a[:, k, j], expected, rtol=1e-5, atol=1e-6)
                            tail = y[:, :, 1:].mean(2).sum(1)[:, order.argsort()]
                            np.testing.assert_allclose(trimmed[k, j, :, 1], tail.numpy(), atol=1e-6)
                        if length == lengths[j]:
                            expected = y[:, :, -1, inv[j]]
                            expected[..., inv[j] < 0] = 0
                            torch.testing.assert_close(b[k, j], expected, rtol=1e-5, atol=1e-6)
        keep = torch.as_tensor(np.setdiff1d(np.arange(len(ids)), maps[:, 0]))
        head = shares(a, keep).numpy()
        np.testing.assert_allclose(head[1, 1], fractions(moments(a[1].sum(3).numpy(), maps)), atol=1e-6)
        grouped = split(b, inv)
        self.assertEqual(grouped.shape, (2, 2, 4, 4))
        np.testing.assert_allclose(grouped.sum(-1), 1)
        from dapc.decomposition import variance_shares
        terms = variance_shares(b[:, :, 0, 0].numpy()[..., (inv >= 0).all(0)])
        self.assertAlmostEqual(grouped[1, 0, 0, 3], terms["qp"]+terms["qpt"])
