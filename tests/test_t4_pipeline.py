import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from preprocess import parallel_views, utils
from preprocess.utils.depth_utils import project_sparse_depth, run_vda_inference
from preprocess.utils.sfm_utils import load_ply, read_points3d_text, store_ply_with_time
from scripts.dual_t4_profile import profiles


class PipelineTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_profiles_cover_every_timestamp_and_select_only_expected_views(self):
        with patch.dict(sys.modules, {"utils": utils}):
            from preprocess.utils import transforms_utils as transforms
        scene = ModuleType("scene")
        scene.__path__ = [str(Path(__file__).resolve().parents[1] / "scene")]
        with patch.dict(sys.modules, {"scene": scene, "scene.gaussian_model": Mock(),
                                      "pointops2_cuda": ModuleType("pointops2_cuda"), "imagesize": Mock()}):
            from scene import dataset_readers as reader
        camera = SimpleNamespace(width=1280, height=720, model="PINHOLE", params=[500, 500, 640, 360])
        # COLMAP database IDs need not follow the trajectory's frame numbering.
        images = {49 - i: SimpleNamespace(id=49 - i, name=f"frame_{i:05d}.png", camera_id=1,
                                         qvec=np.array([1, 0, 0, 0]), tvec=np.zeros(3)) for i in range(49)}
        with patch.object(transforms, "read_model", return_value=({1: camera}, images, None)):
            anchor = transforms.colmap2blender(self.root)
        for name, frames in (("pp02", 114), ("cookie03", 204)):
            prep, train = profiles(name, self.root, self.root, self.root / "model", 25)
            self.assertEqual(list(prep.train_cams), ["cam01", "cam02", "cam04"])
            self.assertEqual((prep.video_length, prep.ddim_steps, train.batch_size, train.OptimizationParams.iterations),
                             (25, 25, 2, 30000))
            self.assertEqual(train.ModelParams.Ntime, frames)
            self.assertEqual(train.ModelHiddenParams.kplanes_config.resolution[3], frames + 1)
            self.assertEqual(list(train.target_ts_train), [0, frames - 1])
            self.assertEqual(train.target_ts_train, train.target_ts_test)
            files = {cam: [f"{cam}_{t:04d}.png" for t in range(frames)] for cam in prep.train_cams}
            with patch("PIL.Image.open") as opened:
                opened.return_value.__enter__.return_value.size = (1280, 720)
                parallel_views.check_inputs(prep, files)
                with self.assertRaisesRegex(ValueError, "Expected"):
                    parallel_views.check_inputs(prep, {**files, "cam04": files["cam04"][:-1]})
            path = self.root / "transforms.json"
            transforms.extend_anchor_to_all_timestamps(anchor, path, files)
            with patch.object(reader.os.path, "exists", return_value=True), \
                    patch.object(reader.imagesize, "get", return_value=(1280, 720)):
                views = reader.readCamerasFromTransforms2(
                    self.root, path.name, False, dataloader=True, frame_ratio=train.ModelParams.frame_ratio,
                    camera_downsample=train.ModelParams.camera_downsample,
                )
            real = [v for v in views if v.is_true_image]
            pseudo = [v for v in views if not v.is_true_image]
            self.assertEqual(len(real), 3 * frames)
            self.assertEqual(len(pseudo), 22 * frames)
            self.assertEqual({v.image_name for v in real}, {f"images/{p}" for paths in files.values() for p in paths})
            self.assertEqual({Path(v.image_name).name for v in pseudo},
                             {f"frame_{i:05d}.png" for i in range(2, 48, 2) if i != 24})
            self.assertEqual({v.timestamp for v in views}, {t / frames / 0.1 for t in range(frames)})
            self.assertEqual({v.pseudo_timestamp for v in pseudo},
                             {i / 49 / 0.1 for i in range(2, 48, 2) if i != 24})

    def test_pose_alignment_preserves_scene_time_bounds_and_legacy_default(self):
        with patch.dict(sys.modules, {"pose_utils": ModuleType("pose_utils")}):
            from scripts.postprocess_pose_sfm2ours import update_sfm_transforms
        for frames in (114, 204, None):
            count = frames or 100
            poses = ([np.eye(3)], [np.zeros(3)], ["cam03"], "nvidia", frames)
            data = [{"file_path": f"images/cam03_{count - 1:04d}.png"}]
            aligned = update_sfm_transforms(data, *poses)
            self.assertEqual(aligned[0]["time"], (count - 1) / count)
            self.assertEqual(aligned[0]["file_path"], f"images/cam03_{count - 1:04d}.png")
            if frames:
                with self.assertRaisesRegex(ValueError, "outside"):
                    update_sfm_transforms([{"file_path": f"images/cam03_{count:04d}"}], *poses)

    def test_colmap_variable_tracks_and_static_ply(self):
        points = self.root / "points3D.txt"
        points.write_text("# POINT3D_ID X Y Z R G B ERROR TRACK\n"
                          "10 1 2 3 120 121 122 0.6 12 4 2 1\n20 4 5 6 1 2 3 0.8 4 7\n")
        xyz, rgb, errors = read_points3d_text(points)
        np.testing.assert_array_equal(errors, [[0.6], [0.8]])
        ply = self.root / "points3D.ply"
        store_ply_with_time(ply, xyz, rgb)
        points, colors, normals, times = load_ply(ply)
        np.testing.assert_array_equal(points, [[1, 2, 3], [4, 5, 6]])
        np.testing.assert_array_equal(colors, [[120, 121, 122], [1, 2, 3]])
        np.testing.assert_array_equal(normals, np.zeros_like(points))
        self.assertIsNone(times)

    def test_dense_match_is_shared_but_depth_samples_are_independent(self):
        with patch.dict(sys.modules, {"romatch": Mock()}):
            from preprocess.utils import roma_pcd_utils as roma
            model = Mock()
            model.parameters.side_effect = lambda: iter([torch.zeros(1)])
            model.get_output_resolution.return_value = (48, 48)
            model.match.return_value = (torch.rand(1), torch.rand(1))
            model.sample.side_effect = [(1, None), (2, None)]
            pts = torch.tensor([[22., 24.], [25., 24.], [28., 24.]])
            model.to_pixel_coordinates.side_effect = lambda n, *args: (pts, pts - torch.tensor([float(n), 0.]))
            cameras = []
            for index in (0, 1):
                name = f"{index}.png"
                Image.new("RGB", (48, 48)).save(self.root / name)
                pose = np.eye(4)
                pose[0, 3] = index
                cameras.append(dict(fx=10., fy=10., cx=24., cy=24., transform_matrix=pose,
                                    height=48, width=48, file_path=name))
            depths = []
            _, _, cloud, _ = roma.run_roma(self.root, cameras, model, depth_points=depths)
            model.match.assert_called_once()
            self.assertEqual(model.sample.call_count, 2)
            np.testing.assert_allclose(cloud[:, 2], 10, rtol=1e-5)
            np.testing.assert_allclose(depths[0][:, 2], 5, rtol=1e-5)
            refs, conf, _ = project_sparse_depth(cameras, [np.array([[0, 0, 5], [0, 0, 2], [0, 0, -1]])])
            self.assertEqual(refs[0, 24, 24], 2)
            self.assertEqual(conf[0].sum(), 1)

    def test_ordered_cloud_writes_each_time_once(self):
        with patch.dict(sys.modules, {"romatch": Mock()}):
            from preprocess.utils import roma_pcd_utils as roma
        results = [(i, np.full((1, 3), i), np.zeros((1, 3)), np.array([i / 4])) for i in [0, 2, 1, 3]]
        roma.write_cloud(self.root, results, 4)
        xyz, _, _, times = roma.load_ply(self.root / "vc_roma_sfm_300.ply")
        np.testing.assert_array_equal(xyz[:, 0], [0, 1, 2, 3])
        np.testing.assert_array_equal(times[:, 0], [0, 0.25, 0.5, 0.75])
        with self.assertRaises(ValueError):
            roma.write_cloud(self.root, results[:3] + [results[0]], 4)

    def test_incomplete_depth_outputs_do_not_mask_subprocess_errors(self):
        exr = self.root / "cam01_depths_exr"
        exr.mkdir()
        (exr / "frame_00000.exr").write_bytes(b"existing")
        with patch("subprocess.run", side_effect=[None, subprocess.CalledProcessError(1, "vda")]) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                run_vda_inference(self.root, self.root, ["cam01"], self.root, expected_frames=2)
            self.assertTrue(all(call.kwargs["check"] for call in run.call_args_list))
        with patch("subprocess.run") as run:
            run_vda_inference(self.root, self.root, ["cam01"], self.root, expected_frames=1)
            run.assert_not_called()

    def test_vda_worker_uses_submodule_namespace_and_selected_weights(self):
        submodule = self.root / "VideoDepthAnything"
        (submodule / "utils").mkdir(parents=True)
        (submodule / "utils/dc_utils.py").write_text("frame = 'frame_00000.exr'\n")
        (submodule / "run.py").write_text(
            "from utils.dc_utils import frame\n"
            "from pathlib import Path\n"
            "import sys\n"
            "output = Path(sys.argv[sys.argv.index('--output_dir') + 1]) / 'cam01_depths_exr'\n"
            "output.mkdir()\n"
            "(output / frame).write_bytes(Path('checkpoints/video_depth_anything_vitl.pth').read_bytes())\n"
        )
        weights = self.root / "selected.pth"
        weights.write_bytes(b"selected checkpoint")
        run = subprocess.run

        def without_ffmpeg(cmd, **kwargs):
            if cmd[0] != "ffmpeg":
                return run(cmd, **kwargs)

        with patch("subprocess.run", side_effect=without_ffmpeg), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            run_vda_inference(self.root, self.root, ["cam01"], self.root, vda_submodule=submodule,
                              checkpoint=weights, expected_frames=1)
        self.assertEqual((self.root / "cam01_depths_exr/frame_00000.exr").read_bytes(), weights.read_bytes())
