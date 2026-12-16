import multiprocessing
import os
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from threading import Event, current_thread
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
        self.torch.cuda.is_available.return_value = False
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
        self.assertEqual(self.vc.build_viewcrafter_model.call_args.kwargs["ddim_steps"], 50)

    def test_reconstruction_overlaps_only_after_zero_and_is_joined(self):
        started, later = Event(), Event()

        def reconstruct():
            self.assertIn(self.jobs[0][1], self.synthesized)
            started.set()
            self.assertTrue(later.wait(5))
            raise RuntimeError("COLMAP failed")

        def synthesize(path, **kwargs):
            if path.endswith("0002"):
                self.assertTrue(started.wait(5))
                later.set()
            self.synthesize(path, **kwargs)

        self.vc.run_viewcrafter.side_effect = synthesize
        with patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            with self.assertRaisesRegex(RuntimeError, "COLMAP failed"):
                views.generate_views(Config(ddim_steps=25), self.jobs, ["0", "1"], sfm=reconstruct)
        self.assertEqual([c.kwargs["ddim_steps"] for c in self.vc.build_viewcrafter_model.call_args_list], [25, 25])

    def test_geometry_barriers_and_complementary_camera_shards(self):
        from omegaconf import OmegaConf
        cams = ["cam01", "cam02", "cam04"]
        cfg = OmegaConf.create(dict(train_cams=cams, run_roma_pcd=True, run_video_depth=True,
                                    output_root="scene", device="cuda:0"))
        ready = []
        roma, depth = Mock(), Mock()

        def cameras(cfg, masks, videos, frames):
            ready.append((masks, videos))

        def shard(cfg, frames, timestamps, depth_root, seed):
            self.assertEqual(len(ready), 2)
            self.assertEqual(depth_root, "scene/depth")
            return list(timestamps)

        with patch.dict(sys.modules, {"utils.roma_pcd_utils": roma, "utils.depth_utils": depth}), \
                patch.object(views, "_camera_work", side_effect=cameras), \
                patch.object(views, "_roma_work", side_effect=shard), \
                patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            views.generate_geometry(cfg, 5, ["0", "1"])
        self.assertCountEqual(ready, [(cams[::2], cams[1::2]), (cams[1::2], cams[::2])])
        roma.write_cloud.assert_called_once_with("scene", [0, 2, 4, 1, 3], 5)
        depth.vis_depth.assert_called_once_with("scene/depth", cams)

    def test_camera_worker_failure_stops_geometry(self):
        from omegaconf import OmegaConf
        cfg = OmegaConf.create(dict(train_cams=["a", "b"], output_root="scene", run_video_depth=True))

        def fail(cfg, masks, videos, frames):
            if "a" in videos:
                raise RuntimeError("VDA failed")

        with patch.object(views, "_camera_work", side_effect=fail), patch.object(views, "_roma_work") as roma, \
                patch.object(views, "ProcessPoolExecutor", return_value=ThreadPoolExecutor(1)):
            with self.assertRaisesRegex(RuntimeError, "VDA failed"):
                views.generate_geometry(cfg, 5, ["0", "1"])
            roma.assert_not_called()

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
    def test_inference_workspace_uses_only_spare_memory(self):
        from preprocess.utils.workspace import available_workspace, attention_tokens, vae_frames, projection_batch
        with patch("torch.cuda.mem_get_info", return_value=(2 << 30, 16 << 30)), \
                patch("torch.cuda.memory_reserved", return_value=8 << 30), \
                patch("torch.cuda.memory_allocated", return_value=6 << 30):
            self.assertEqual(available_workspace("cuda:0"), 1 << 30)
        self.assertEqual(vae_frames(0, 25), 1)
        self.assertGreater(vae_frames(8 << 30, 25), 1)
        self.assertGreater(attention_tokens(8 << 30, 320), 65536)
        self.assertGreater(attention_tokens(8 << 30, 320), attention_tokens(8 << 30, 1280))
        self.assertGreater(projection_batch(8 << 30, 455000, 152000, 921600, 49), 4)
        self.assertEqual(projection_batch(0, 455000, 152000, 921600, 49), 1)

    def test_vae_batches_preserve_frame_order_and_posterior_rng(self):
        import torch
        vc_path = Path(__file__).resolve().parents[1] / "preprocess/submodules/ViewCrafter"
        modules = {"pytorch_lightning": SimpleNamespace(LightningModule=torch.nn.Module),
                   "pytorch_lightning.utilities": SimpleNamespace(rank_zero_only=lambda f: f),
                   "torchvision.utils": Mock(), "utils.diffusion_utils": Mock()}
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(vc_path), *sys.path]):
            from lvdm.models.ddpm3d import LatentDiffusion, DiagonalGaussianDistribution

        model = LatentDiffusion.__new__(LatentDiffusion)
        torch.nn.Module.__init__(model)
        model.encoder_type, model.perframe_ae, model.scale_factor = "2d", True, 0.18215
        model.first_stage_model = SimpleNamespace(
            encode=lambda x: DiagonalGaussianDistribution(torch.cat([x, torch.zeros_like(x)], dim=1)),
            decode=lambda z: z + 1,
        )
        video = torch.randn(1, 3, 25, 3, 3)

        def run(batch):
            model.vae_batch = batch
            torch.manual_seed(123)
            encoded = model.encode_first_stage(video)
            return encoded, model.decode_first_stage(encoded), torch.rand(3)

        torch.testing.assert_close(run(3), run(1), rtol=0, atol=0)

    def test_ddim_schedules_and_fixed_conditioning(self):
        import torch
        vc_path = Path(__file__).resolve().parents[1] / "preprocess/submodules/ViewCrafter"
        with patch.object(sys, "path", [str(vc_path), *sys.path]):
            from preprocess.submodules.ViewCrafter.utils.diffusion_utils import image_guided_synthesis
            from lvdm.models.samplers.ddim import DDIMSampler

        class Model:
            device = torch.device("cpu")
            num_timesteps = 1000
            betas = torch.linspace(0.0001, 0.01, 1000)
            alphas_cumprod = (1 - betas).cumprod(0)
            alphas_cumprod_prev = torch.cat((torch.ones(1), alphas_cumprod[:-1]))
            use_dynamic_rescale = True
            scale_arr = torch.linspace(1, 0.3, 1000)
            parameterization = "eps"
            uncond_type = "empty_seq"
            training = False
            model = SimpleNamespace(conditioning_key="hybrid")
            image_proj_model = staticmethod(lambda image: image)
            embedder = Mock(side_effect=lambda image: image.mean((2, 3)).unsqueeze(1))
            get_learned_conditioning = Mock(side_effect=lambda prompt: torch.full((1, 1, 3), float(bool(prompt[0]))))
            encode_first_stage = staticmethod(lambda x: x)
            decode_first_stage = staticmethod(lambda x: x)
            apply_model = Mock(side_effect=lambda x, t, c, **kwargs: c["c_concat"][0] * 0.01 +
                               c["c_crossattn"][0].mean() * 0.02)

        model = Model()
        for steps in (25, 50):
            sampler = DDIMSampler(model)
            sampler.make_schedule(steps, "uniform_trailing", 1.0, verbose=False)
            self.assertEqual(len(sampler.ddim_timesteps), steps)
            self.assertEqual(sampler.ddim_timesteps[-1], 999)

        @torch.no_grad()
        def generate(value, cache):
            torch.manual_seed(21)
            video = torch.full((1, 3, 25, 2, 2), value)
            return image_guided_synthesis(model, ["test"], video, video.shape, ddim_steps=25,
                                          unconditional_guidance_scale=7.5, text_input=True, fs=10,
                                          timestep_spacing="uniform_trailing", condition_index=[0],
                                          conditioning_cache=cache)

        cache = {}
        first = generate(0.2, cache)
        second = generate(0.9, cache)
        self.assertEqual(model.get_learned_conditioning.call_count, 2)
        self.assertEqual(model.embedder.call_count, 3)
        self.assertEqual(model.apply_model.call_count, 100)
        self.assertFalse(torch.equal(first, second))
        torch.testing.assert_close(second, generate(0.9, None), rtol=0, atol=0)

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
            with torch.no_grad():
                shared = torch.randn(1, 5, 8).expand(2, -1, -1)
                expected = CrossAttention.forward(layer, x, context=shared.contiguous())
                with patch.object(layer.to_k_ip, "forward", wraps=layer.to_k_ip.forward) as project:
                    torch.testing.assert_close(layer.efficient_forward(x, context=shared), expected)
                    self.assertEqual(len(project.call_args.args[0]), 1)
                temporal = CrossAttention(8, heads=2, dim_head=4, temporal_length=25)
                temporal.use_sdpa = True
                tracks = torch.randn(9, 25, 8)
                torch.testing.assert_close(temporal.efficient_forward(tracks), temporal(tracks))

            with patch("lvdm.modules.attention.XFORMERS_IS_AVAILBLE", False):
                block = BasicTransformerBlock(8, 2, 4, checkpoint=False).eval()
            with torch.no_grad():
                x = torch.randn(5, 7, 8)
                for context in (None, torch.randn(5, 3, 8)):
                    block.batch_token_limit = None
                    expected = block(x, context)
                    block.batch_token_limit = 14
                    torch.testing.assert_close(block(x, context), expected)
