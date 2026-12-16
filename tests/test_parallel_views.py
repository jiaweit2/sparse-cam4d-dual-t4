import multiprocessing
import os
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from threading import current_thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from preprocess import parallel_views as views


class Config(dict):
    device = "cuda:0"
    vggt_model_path = "weights"


class ParallelViewsTest(unittest.TestCase):
    def setUp(self):
        self.files = {f"{t:04d}": [f"b_{t}.png", f"a_{t}.png"] for t in reversed(range(5))}
        self.jobs = views.view_jobs("root0000/time_0000", self.files, 2)
        self.projected = []
        self.synthesized = []
        self.owners = {}
        self.calibration = {"extrinsic": [1, 2, 3]}
        self.vggt = Mock()
        self.vggt.run_vggt.side_effect = self.project
        self.vc = Mock()
        self.vc.build_viewcrafter_model.return_value.opts = SimpleNamespace(seed=123)
        self.vc.run_viewcrafter.side_effect = self.synthesize
        self.torch = Mock()
        modules = patch.dict(sys.modules, {
            "torch": self.torch, "utils.vggt_utils": self.vggt, "utils.viewcrafter_utils": self.vc,
        })
        modules.start()
        self.addCleanup(modules.stop)
        release = patch.object(views, "_release_model")
        release.start()
        self.addCleanup(release.stop)

    def project(self, path, files, model, known_extri_intri, **kwargs):
        timestamp = path[-4:]
        self.assertEqual(files, self.files[timestamp])
        self.assertEqual(known_extri_intri, None if timestamp == "0000" else self.calibration)
        self.owners[path] = current_thread()
        self.projected.append(path)
        return None, self.calibration

    def synthesize(self, path, **kwargs):
        self.assertEqual(len(self.projected), len(self.jobs))
        self.assertIs(current_thread(), self.owners[path])
        self.synthesized.append(path)

    def test_logical_device_mapping(self):
        self.assertEqual(views.resolve_devices([1, 0], "3,7"), ["7", "3"])
        self.assertEqual(views.resolve_devices([0], None), ["0"])
        for ids in ([], [0, 0], [-1], [0, 1, 2], [2]):
            with self.assertRaises(ValueError):
                views.resolve_devices(ids, "0,1")
        with self.assertRaises(ValueError):
            views.view_jobs("time_0000", {"0000": ["a.png"]}, 2)
        with self.assertRaisesRegex(ValueError, "missing 0000"):
            views.view_jobs("time_0000", {"0001": ["a.png", "b.png"]}, 2)

    def test_spawn_masks_only_the_worker_device(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3"):
            with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=views._pin_worker, initargs=("7",)) as pool:
                self.assertEqual(pool.submit(os.getenv, "CUDA_VISIBLE_DEVICES").result(timeout=20), "7")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")

    def test_calibrate_once_then_complete_both_shards_before_diffusion(self):
        expected = [f"root0000/time_{i:04d}" for i in range(5)]
        with patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            views.generate_views(Config(), self.jobs, ["3", "7"])
        self.assertEqual(self.projected[0], expected[0])
        self.assertCountEqual(self.projected, expected)
        self.assertCountEqual(self.synthesized, expected)
        self.assertEqual([self.owners[path] is current_thread() for path in expected], [True, False, True, False, True])
        self.assertEqual(self.vggt.build_vggt_model.call_count, 2)
        self.assertEqual(self.vc.build_viewcrafter_model.call_count, 2)
        self.assertCountEqual([c.args[0] for c in self.torch.manual_seed.call_args_list], range(123, 128))

    def test_single_worker_does_not_skip_odd_timestamps(self):
        views.generate_views(Config(), self.jobs, [])
        self.assertEqual(self.synthesized, [job[1] for job in self.jobs])
        self.vggt.build_vggt_model.assert_called_once()
        self.torch.manual_seed.assert_not_called()

    def test_peer_failure_stops_next_stage(self):
        def fail_on_peer(path, *args, **kwargs):
            if path.endswith("0001"):
                raise RuntimeError("projection failed")
            return self.project(path, *args, **kwargs)

        self.vggt.run_vggt.side_effect = fail_on_peer
        with patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            with self.assertRaisesRegex(RuntimeError, "projection failed"):
                views.generate_views(Config(), self.jobs, ["0", "1"])
        self.vc.build_viewcrafter_model.assert_not_called()

    def test_diffusion_error_reaches_caller(self):
        def fail_on_peer(path, **kwargs):
            if path.endswith("0003"):
                raise RuntimeError("diffusion failed")

        self.vc.run_viewcrafter.side_effect = fail_on_peer
        with patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            with self.assertRaisesRegex(RuntimeError, "diffusion failed"):
                views.generate_views(Config(), self.jobs, ["0", "1"])


class ViewCrafterAttentionTest(unittest.TestCase):
    def test_sdpa_matches_spatial_self_and_image_conditioned_attention(self):
        import torch
        vc_path = Path(__file__).resolve().parents[1] / "preprocess/submodules/ViewCrafter"
        with patch.object(sys, "path", [str(vc_path), *sys.path]), \
                patch.dict(sys.modules, {"utils.diffusion_utils": Mock()}):
            from lvdm.modules.attention import BasicTransformerBlock, CrossAttention

            layer = CrossAttention(8, heads=2, dim_head=4, text_context_len=3,
                                   image_cross_attention=True, image_cross_attention_scale=0.7)
            layer.use_sdpa = True
            x = torch.randn(2, 7, 8)
            for context in (None, torch.randn(2, 5, 8)):
                expected = CrossAttention.forward(layer, x, context=context)
                actual = layer.efficient_forward(x, context=context)
                torch.testing.assert_close(actual, expected)

            with patch("lvdm.modules.attention.XFORMERS_IS_AVAILBLE", False):
                block = BasicTransformerBlock(8, 2, 4, checkpoint=False).eval()
            with torch.no_grad():
                x = torch.randn(5, 7, 8)
                for context in (None, torch.randn(5, 3, 8)):
                    block.batch_token_limit = None
                    expected = block(x, context)
                    block.batch_token_limit = 14
                    torch.testing.assert_close(block(x, context), expected)
