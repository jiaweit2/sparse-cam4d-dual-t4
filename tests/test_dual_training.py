import sys
import unittest
from tempfile import TemporaryDirectory
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Barrier
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from utils.dual_training import (
    DualTraining, POINT_LEAVES, ViewResult, ViewStats, active_sh_rest, add_batch_stats, backward_loss,
    deform_in_chunks, deformation_chunk, device_headroom, native_sh_features, restore_training_state,
    TensorCache, training_state,
)


class Cameras:
    def __init__(self, device):
        self.cameras = {
            i: SimpleNamespace(q=torch.tensor([1.], device=device, requires_grad=True),
                               T=torch.tensor([0.5], device=device, requires_grad=True),
                               T_origin=torch.tensor([0.5], device=device))
            for i in range(2)
        }

    def get_camera(self, cid):
        return self.cameras[cid]


def scene(device):
    model = SimpleNamespace(active_sh_degree=1, active_sh_degree_t=0, gaussian_dim=4)
    for i, name in enumerate(POINT_LEAVES):
        setattr(model, name, nn.Parameter(torch.tensor([0.1 * (i + 1)], device=device)))
    model._distortion_list = nn.ModuleList([nn.Linear(1, 1, bias=False, device=device)])
    nn.init.constant_(model._distortion_list[0].weight, 0.25)
    cameras = Cameras(device)
    leaves = [getattr(model, name) for name in POINT_LEAVES] + list(model._distortion_list.parameters())
    leaves += [p for cam in cameras.cameras.values() for p in (cam.q, cam.T)]
    model.optimizer = torch.optim.Adam(leaves, lr=0.01, foreach=False)
    return model, cameras, torch.tensor([0.2], device=device), nn.Identity()


class DualTrainingTest(unittest.TestCase):
    def setUp(self):
        self.pool = ThreadPoolExecutor(1)
        self.addCleanup(self.pool.shutdown)

    def compare_steps(self, owner, peer):
        serial = scene(owner)
        parallel = scene(owner)
        dual = DualTraining(self.pool, *parallel, peer)
        self.assertIsNone(dual.peer.optimizer)
        self.assertIsNone(dual.peer.denom)
        for step, batch in enumerate(([1., 2., 3., 4., 5.], [3., 4.], [2., 1., 3.])):
            for model, cams, _, _ in (serial, parallel):
                model.active_sh_degree_t = step
                model._distortion_list.requires_grad_(step != 1)
                cams.get_camera(1).T.requires_grad_(step != 1)

            def view(i, sample, model, cameras, bg, perceptual):
                self.assertEqual(model.active_sh_degree_t, step)
                self.assertEqual(model._xyz.device, bg.device)
                cam = cameras.get_camera(i % 2)
                self.assertEqual(cam.T_origin.device, bg.device)
                x = sum(getattr(model, name) for name in POINT_LEAVES) + cam.q + cam.T + bg
                if i % 2:
                    x = model._distortion_list[0](x)
                loss = perceptual(x - sample).square().sum()
                if model is serial[0]:
                    (loss / len(batch)).backward()
                else:
                    backward_loss(model, loss, None, None, None, len(batch), False)
                return i

            for i, sample in enumerate(batch):
                view(i, sample, *serial)
            self.assertEqual(dual.backward(view, batch), list(range(len(batch))))
            expected, actual = serial[0].optimizer, parallel[0].optimizer
            params = list(zip(expected.param_groups[0]["params"], actual.param_groups[0]["params"]))
            for a, b in params:
                torch.testing.assert_close(a.grad, b.grad)
            for optimizer in (expected, actual):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for a, b in params:
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(expected.state[a], actual.state[b])
            self.assertEqual(actual.state[parallel[0]._xyz]["step"].item(), step + 1)

    def test_serial_gradients_and_adam_state(self):
        self.compare_steps(torch.device("cpu"), torch.device("cpu"))

    def test_memory_policy_owner_reserve_and_adaptive_checkpointing(self):
        with patch("torch.cuda.mem_get_info", return_value=(10 << 30, 16 << 30)), \
                patch("torch.cuda.memory_reserved", return_value=4 << 30), \
                patch("torch.cuda.memory_allocated", return_value=4 << 30):
            owner = device_headroom(torch.device("cuda:0"))
            peer = device_headroom(torch.device("cuda:1"))
        self.assertLess(owner, peer)
        self.assertEqual(deformation_chunk(300000, owner), 0)
        self.assertLess(deformation_chunk(700000, owner), deformation_chunk(700000, peer))
        self.assertGreater(deformation_chunk(4000000, 0), 0)

    def test_fixed_ssim_stats_preserve_loss_and_prediction_gradient(self):
        with patch.dict(sys.modules, {name: Mock() for name in
                                      ("torchmetrics", "torchmetrics.image", "lpips", "matplotlib", "matplotlib.pyplot")}):
            from utils.loss_utils import ssim
        target = torch.rand(3, 16, 16)
        pred = torch.rand_like(target, requires_grad=True)
        size = 2 * target.numel() * target.element_size()
        cache = TensorCache(size)
        for key in ("frame_a", "frame_a", "frame_b"):
            expected = ssim(pred, target)
            result = ssim(pred, target, target_cache=cache, target_key=key)
            torch.testing.assert_close(expected, result)
            torch.testing.assert_close(torch.autograd.grad(expected, pred), torch.autograd.grad(result, pred))
            self.assertEqual(cache.used, size)
            self.assertEqual(len(cache.entries), 1)
        cache.resize(0)
        self.assertEqual(cache.used, 0)
        self.assertFalse(cache.entries)

    def test_byte_loader_matches_opaque_and_transparent_targets(self):
        from PIL import Image
        with patch.dict(sys.modules, {"pointops2_cuda": ModuleType("pointops2_cuda")}):
            from utils.data_utils import SharedCameraDataset, CompactTrainingImages, training_targets
        with TemporaryDirectory() as folder:
            for channels in (3, 4):
                path = str(Path(folder) / "image.png")
                data = np.arange(16 * 16 * channels, dtype=np.uint8).reshape(16, 16, channels)
                Image.fromarray(data).save(path)
                cam = SimpleNamespace(image_path=path, resolution=(11, 9), image_width=11, image_height=9,
                                      meta_only=True, is_true_image=True)
                dataset = SharedCameraDataset([cam], False, None, None, cache_activate=False)
                loader = CompactTrainingImages(dataset)
                rgb, _, mask = dataset[0]
                packed, index, alpha = loader[0]
                self.assertIs(dataset.viewpoint_stack[index], cam)
                self.assertEqual(packed.dtype, torch.uint8 if channels == 3 else torch.float32)
                torch.testing.assert_close(training_targets(packed, alpha, "cpu"), (rgb, mask), rtol=0, atol=0)
                self.assertIs(loader[0][0], packed)

    def test_fixed_projection_preserves_live_camera_gradients(self):
        package = ModuleType("scene")
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "scene")]
        with patch.dict(sys.modules, {"scene": package, "kornia": Mock()}):
            from scene.differentiable_cameras import DifferentiableCamera
            from utils.graphics_utils import getWorld2View3, getProjectionMatrixCenterShift
        cam = DifferentiableCamera(0, np.eye(3), [1., 2., 3.], 1280, 720, 630, 350, 780, 790, "cpu")
        cam.requires_grad_(True)
        for _ in range(2):
            view = getWorld2View3(cam.R, cam.T, cam.trans, cam.scale).T
            proj = getProjectionMatrixCenterShift(cam.znear, cam.zfar, cam.cx, cam.cy, cam.fl_x, cam.fl_y,
                                                  cam.width, cam.height).T
            expected = view @ proj
            torch.testing.assert_close(cam.full_proj_transform, expected)
            torch.testing.assert_close(cam.camera_center, view.inverse()[3, :3])
            torch.testing.assert_close(torch.autograd.grad(cam.full_proj_transform.sum(), (cam.q, cam.T)),
                                       torch.autograd.grad(expected.sum(), (cam.q, cam.T)))
            with torch.no_grad():
                cam.T.add_(0.1)
                cam.q[1].add_(0.05)

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA GPUs")
    def test_cross_device_gradients_and_adam_state(self):
        self.compare_steps(torch.device("cuda:0"), torch.device("cuda:1"))

    @unittest.skipUnless(torch.cuda.device_count() >= 2, "requires two CUDA GPUs")
    def test_native_4d_rasterizer_matches_serial_views(self):
        from gaussian_renderer import differentiable_render_with_hexplane
        from scene.mix_gaussian_model import MixGaussianModel
        from scene.differentiable_cameras import DifferentiableCamera

        model = MixGaussianModel(1, gaussian_dim=4, rot_4d=True, time_duration=[0., 1.])
        model.active_sh_degree = 1
        model._xyz = nn.Parameter(torch.tensor([[-0.1, 0., 2.], [0.3, 0.1, 2.2]], device="cuda:0"))
        model._features_dc = nn.Parameter(model._xyz.new_full((2, 1, 3), 0.3))
        model._features_rest = nn.Parameter(model._xyz.new_full((2, 3, 3), 0.1))
        model._opacity = nn.Parameter(model._xyz.new_zeros(2, 1))
        model._scaling = nn.Parameter(model._xyz.new_full((2, 3), -2.))
        model._scaling_t = nn.Parameter(model._xyz.new_zeros(2, 1))
        model._t = nn.Parameter(model._xyz.new_full((2, 1), 0.5))
        model._rotation = nn.Parameter(model._xyz.new_tensor([[1., 0., 0., 0.]]).repeat(2, 1))
        model._rotation_r = nn.Parameter(model._rotation.detach().clone())
        cameras = Cameras("cuda:0")
        camera = DifferentiableCamera(0, torch.eye(3).numpy(), [0., 0., 0.], 32, 32, 16, 16, 24, 24, "cuda:0")
        camera.requires_grad_(True)
        cameras.cameras = {0: camera}
        pipe = SimpleNamespace(debug=False, env_map_res=0, convert_SHs_python=False, compute_cov3D_python=False)
        primary = (model, cameras, model._xyz.new_zeros(3), nn.Identity())
        batch = [0.3, 0.6]

        def view(i, timestamp, gaussians, poses, bg, _):
            sample = SimpleNamespace(image_height=32, image_width=32, timestamp=timestamp, is_true_image=True)
            package = differentiable_render_with_hexplane(sample, poses.get_camera(0), gaussians, pipe, bg,
                                                          apply_distortion=False)
            image = package["render"]
            rgb = image.square().mean()
            _, stats = backward_loss(gaussians, rgb, rgb, package["viewspace_points"], package["radii"], 2, True)
            return ViewResult(stats, (image.detach(),), package["visibility_filter"])

        serial = [view(i, t, *primary) for i, t in enumerate(batch)]
        leaves = [getattr(model, name) for name in POINT_LEAVES if name != "env_map"] + [camera.q, camera.T]
        expected = [p.grad for p in leaves]
        for p in leaves:
            p.grad = None
        parallel = DualTraining(self.pool, *primary, torch.device("cuda:1"), native_sh=True).backward(view, batch)
        for i, (ref, result) in enumerate(zip(serial, parallel)):
            self.assertEqual(result.metrics[0].device.index, i)
            self.assertTrue(result.visible.any())
            torch.testing.assert_close(ref, result, check_device=False, rtol=1e-4, atol=1e-6)
        self.assertGreater(model._features_rest.grad.abs().sum().item(), 0)
        torch.testing.assert_close(expected, [p.grad for p in leaves], rtol=1e-4, atol=1e-6)

    def test_concurrency_and_leaf_replacement(self):
        primary = scene("cpu")
        model = primary[0]
        dual = DualTraining(self.pool, *primary, torch.device("cpu"))
        barrier = Barrier(2, timeout=5)

        def view(i, sample, replica, *args):
            barrier.wait()
            (replica._xyz.sum() * sample + replica._opacity.sum()).backward()
            return replica._xyz.detach().clone(), replica._opacity.item()

        for size in (1, 1, 3, 2):
            old = model._xyz
            model._xyz = nn.Parameter(torch.arange(size, dtype=torch.float32) + old[0].item() + 1)
            model._opacity = nn.Parameter(model._opacity.detach() + 1)
            before = old.grad
            first, second = dual.backward(view, [1, 2])
            torch.testing.assert_close(first, second)
            torch.testing.assert_close(model._xyz.grad, torch.full_like(model._xyz, 3))
            self.assertIs(old.grad, before)

    def test_worker_error_prevents_update(self):
        primary = scene("cpu")
        dual = DualTraining(self.pool, *primary, torch.device("cpu"))

        def fail(i, sample, model, *args):
            model._xyz.sum().backward()
            if i == 1:
                raise RuntimeError("peer failed")

        with self.assertRaisesRegex(RuntimeError, "peer failed"):
            dual.backward(fail, [0, 1])
            primary[0].optimizer.step()
        self.assertFalse(primary[0].optimizer.state)
        torch.testing.assert_close(primary[0]._xyz.grad, torch.ones(1))

    def test_active_sh_transfer_keeps_full_owner_gradients(self):
        primary = scene("cpu")
        model = primary[0]
        model._features_dc = nn.Parameter(torch.randn(4, 1, 3))
        model._features_rest = nn.Parameter(torch.randn(4, 47, 3))
        dual = DualTraining(self.pool, *primary, torch.device("cpu"), native_sh=True)

        def view(i, weight, replica, *args):
            bands = native_sh_features(replica)
            visible = torch.arange(4) == i
            (bands[visible].sum() * weight).backward()
            return ViewResult(None, (bands.detach(),), visible)

        for degree, temporal, width in [(0, 0, 0), (1, 0, 3), (3, 1, 31), (3, 2, 47)]:
            model.active_sh_degree = degree
            model.active_sh_degree_t = temporal
            model._features_dc.grad = None
            model._features_rest.grad = None
            results = dual.backward(view, [2., 3., 0., 4.])
            first = results[0].metrics[0]
            torch.testing.assert_close(first, results[1].metrics[0])
            torch.testing.assert_close(first, torch.cat((model._features_dc, active_sh_rest(model)), 1))
            weights = torch.tensor([2., 3., 0., 4.])[:, None, None]
            torch.testing.assert_close(model._features_dc.grad, weights.expand(4, 1, 3))
            self.assertEqual(dual.peer._features_rest.shape[1], width)
            expected = torch.zeros_like(model._features_rest)
            expected[:, :width] = weights
            torch.testing.assert_close(model._features_rest.grad, expected)

    def test_packed_sh_reuses_storage_without_changing_adam_state(self):
        primary = scene("cpu")
        model = primary[0]
        leaves = [nn.Parameter(torch.randn(4, n, 3)) for n in (1, 3)]
        model._features_dc, model._features_rest = leaves
        reference = [nn.Parameter(p.detach().clone()) for p in leaves]
        optimizers = [torch.optim.Adam(params, foreach=False) for params in (leaves, reference)]
        dual = DualTraining(self.pool, *primary, torch.device("cpu"), native_sh=True)

        def view(i, weight, replica, *args):
            features = native_sh_features(replica)
            self.assertEqual(features.data_ptr(), replica._features_dc.data_ptr())
            (features.square().sum() * weight).backward()
            return ViewResult(None, None, torch.ones(len(features), dtype=torch.bool))

        for step in range(3):
            if step == 0:
                torch.cat(leaves, 1).square().sum().backward()
            else:
                dual.backward(view, [0.25, 0.75])
            torch.cat(reference, 1).square().sum().backward()
            for optimizer in optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            torch.testing.assert_close(leaves, reference)
            torch.testing.assert_close(optimizers[0].state_dict(), optimizers[1].state_dict())

    def test_restore_preserves_camera_leaves_and_environment_moments(self):
        model, cameras, _, _ = scene("cpu")
        env_optimizer = torch.optim.Adam([model.env_map])
        model.env_map.sum().backward()
        env_optimizer.step()
        camera = cameras.get_camera(1)
        q, translation = camera.q, camera.T
        buffer = BytesIO()
        torch.save(training_state(cameras, env_optimizer), buffer)
        buffer.seek(0)
        with torch.no_grad():
            q.zero_()
            translation.zero_()
        restored = torch.optim.Adam([model.env_map])
        state = torch.load(buffer, weights_only=True)
        restore_training_state(state, cameras, restored)
        self.assertIs(q, camera.q)
        self.assertIs(translation, camera.T)
        self.assertEqual(q.item(), 1.)
        self.assertEqual(translation.item(), 0.5)
        torch.testing.assert_close(restored.state_dict(), env_optimizer.state_dict())
        del cameras.cameras[1]
        with self.assertRaisesRegex(ValueError, "cameras differ"):
            restore_training_state(state, cameras, restored)

    def test_rgb_only_densification_but_full_objective_gradient(self):
        for real in (True, False):
            points = torch.ones(2, 3, requires_grad=True)
            model = SimpleNamespace(gaussian_dim=4, _t=torch.ones(2, 1, requires_grad=True))
            rgb = points[:, 0].sum() * 4 - model._t.sum() * 2
            total = rgb + points.sum() * 8 + model._t.sum() * 10
            _, stats = backward_loss(model, total, rgb if real else None, points, torch.ones(2), 4, True)
            torch.testing.assert_close(model._t.grad, torch.full((2, 1), 2.))
            torch.testing.assert_close(points.grad, torch.tensor([[3., 2., 2.], [3., 2., 2.]]))
            if real:
                torch.testing.assert_close(stats.point_grad, torch.ones(2))
                torch.testing.assert_close(stats.time_grad, torch.full((2,), -0.5))
            else:
                self.assertIsNone(stats)

    def test_real_view_densification(self):
        model = scene("cpu")[0]
        model.max_radii2D = torch.tensor([1., 3., 0.])
        model.add_densification_stats_grad = Mock()
        add_batch_stats(model, [], 4)
        model.add_densification_stats_grad.assert_not_called()
        add_batch_stats(model, [
            ViewStats(torch.tensor([3, 2, 0]), torch.tensor([1., 2., 0.]), torch.tensor([-1., 3., 0.])),
            ViewStats(torch.tensor([4, 0, 0]), torch.tensor([3., 0., 0.]), torch.tensor([2., 0., 0.])),
        ], 4)
        call = model.add_densification_stats_grad.call_args
        torch.testing.assert_close(model.max_radii2D, torch.tensor([4., 3., 0.]))
        torch.testing.assert_close(call.args[0], torch.tensor([[8.], [8.], [0.]]))
        torch.testing.assert_close(call.args[1], torch.tensor([True, True, False]))
        torch.testing.assert_close(call.args[2], torch.tensor([[2.], [12.], [0.]]))
        self.assertEqual(call.kwargs["denom"], 2)

    def test_hexplane_recomputation_and_4d_checkpoint_round_trip(self):
        from arguments import ModelHiddenParams, OptimizationParams
        # Bypass dataset imports and CUDA-only point initialization on a CPU host.
        package = ModuleType("scene")
        package.__path__ = [str(Path(__file__).resolve().parents[1] / "scene")]
        with patch.dict(sys.modules, {"scene": package, "simple_knn._C": SimpleNamespace(distCUDA2=None),
                                      "pointops2_cuda": ModuleType("pointops2_cuda")}):
            from scene.deformation import deform_network, poc_fre
            from scene.mix_gaussian_model import MixGaussianModel

        parser = ArgumentParser()
        hp, op = ModelHiddenParams(parser), OptimizationParams(parser)
        args = parser.parse_args([])
        hidden, opt = hp.extract(args), op.extract(args)
        hidden.kplanes_config = dict(grid_dimensions=2, input_coordinate_dim=5, output_coordinate_dim=4,
                                     resolution=[8, 8, 8, 4, 4])
        hidden.multires = [1, 2]
        hidden.apply_film_modulate = True
        with patch.object(nn.Module, "cuda", lambda module: module):
            for count in (114, 204):
                bounds = MixGaussianModel(3, distortion_args=hidden, frame_ratio=0.1, Ntime=count)
                bounds.setup_distortion_fields([0, count - 1], piece_length=50)
                for t in range(count):
                    active = [i for i, span in enumerate(bounds._distortion_meta)
                              if span["start"] <= t / count / 0.1 < span["end"]]
                    self.assertEqual(active, [t // 50])
        model = MixGaussianModel(3, gaussian_dim=4, rot_4d=True, sh_degree_t=2, distortion_args=hidden)
        model._distortion_meta = [dict(start=0., end=1.)]
        field = deform_network(hidden)
        model._distortion_list.append(field)
        field.deformation_net.grid.aabb.mul_(2.)
        model.spatial_lr_scale = np.float64(1.)
        model.env_map = None
        for name, shape in zip(POINT_LEAVES[:-1], [(3,), (1, 3), (47, 3), (1,), (3,), (4,), (1,), (1,), (4,)]):
            setattr(model, name, nn.Parameter(torch.rand(5, *shape)))
        model.max_radii2D = torch.arange(5).float()
        cameras = Cameras("cpu")
        model.training_setup(opt, cameras)
        model.update_learning_rate(17)
        model.set_distortion_trainable(True)
        model.denom.fill_(4)
        model.t_gradient_accum.fill_(3)

        inputs = (model._xyz, model._scaling, model._rotation, model._opacity, torch.rand(1, 2).expand(5, -1))
        # Original field evaluated FiLM per point and concatenated positional encodings.
        full = field.deformation_net(poc_fre(inputs[0], field.pos_poc),
                                     poc_fre(inputs[1], field.rotation_scaling_poc),
                                     poc_fre(inputs[2], field.rotation_scaling_poc),
                                     inputs[3], None, None, inputs[4].clone())
        field.deformation_net.grid.diagnostics = False
        torch.testing.assert_close(model.compute_regulation(0.1, 0.2, 0.3, diagnostics=False),
                                   model.compute_regulation(0.1, 0.2, 0.3))
        chunked = deform_in_chunks(field, *inputs, chunk_size=2)
        torch.testing.assert_close(full, chunked)
        torch.testing.assert_close(full, field(*inputs[:4], None, inputs[4]))

        def loss(outputs):
            return sum(x.square().sum() for x in outputs if x is not None)

        params = list(inputs[:4]) + [p for p in field.parameters() if p.requires_grad]
        torch.testing.assert_close(torch.autograd.grad(loss(full), params, allow_unused=True),
                                   torch.autograd.grad(loss(chunked), params, allow_unused=True))
        (loss(field(*inputs[:4], None, inputs[4])) + cameras.get_camera(0).q.sum()).backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        buffer = BytesIO()
        torch.save((model.capture(training_state(cameras, None)), 17), buffer)
        buffer.seek(0)
        saved, iteration = torch.load(buffer, weights_only=True)
        self.assertEqual(len(saved), 21)
        restored = MixGaussianModel(3, gaussian_dim=4, rot_4d=True, sh_degree_t=2, distortion_args=hidden)
        restored._distortion_list.append(deform_network(hidden))
        poses = Cameras("cpu")
        extra = restored.restore(saved, opt, poses, iteration=iteration)
        restore_training_state(extra, poses, None)
        restored.set_distortion_trainable(True)
        self.assertEqual(len(restored._distortion_list), 1)
        self.assertFalse(restored._distortion_list[0].deformation_net.grid.aabb.requires_grad)
        expected, actual = model.capture(), restored.capture()
        self.assertEqual(expected[11].pop("param_groups"), actual[11].pop("param_groups"))
        torch.testing.assert_close(expected, actual)
        torch.testing.assert_close(cameras.get_camera(0).q, poses.get_camera(0).q)
