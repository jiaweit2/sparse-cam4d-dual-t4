from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import pp02_enhanced as pp02


class PP02Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.source = self.base / "source"
        self.work = self.base / "work"
        self.videos = self.base / "videos"
        self.videos.mkdir()
        for i in (4, 2, 5, 3):
            (self.videos / f"pp_02_back_to_mat_0{i}_camera.mp4").write_text(str(i))
        self.source.mkdir()
        pp02.git(self.source, "init", "--quiet")
        (self.source / "run.py").write_text("""
import json, os, pathlib, sys
names = ('SPARSECAM4D_GPU_PROFILE', 'SPARSECAM4D_CAMERA_PATH', 'SPARSECAM4D_VIRTUAL_SUPERVISION',
         'SPARSECAM4D_MODEL_DIR', 'CUDA_VISIBLE_DEVICES', 'TORCH_CUDA_ARCH_LIST', 'MPLBACKEND')
with (pathlib.Path(os.environ['TMPDIR']) / 'call.json').open('w') as f:
    json.dump([os.getcwd(), sys.argv[1:], [os.environ.get(k) for k in names]], f)
""")
        (self.source / "download_models.py").write_text("""
import os
from pathlib import Path
from types import SimpleNamespace
def required_assets(training_only, wan, lpips):
    for name, size, needed in [('wan', 35, wan and not training_only),
                               ('vggt', 5, not training_only), ('alexnet', 1, lpips)]:
        if needed:
            yield SimpleNamespace(path=Path(os.environ['SPARSECAM4D_MODEL_DIR']) / name, size=size)
""")
        pp02.git(self.source, "add", "run.py", "download_models.py")
        self.vggt = "6d361a374ea50b040e93fa68fca0ab2cbee0e7a8"
        pp02.git(self.source, "update-index", "--add", "--cacheinfo",
                 f"160000,{self.vggt},preprocess/submodules/VGGT")
        tree = pp02.git(self.source, "write-tree")
        (self.source / "4DGS").mkdir()
        (self.source / "4DGS/private.mp4").write_bytes(b"private")
        (self.source / "weights.pt").write_bytes(b"model")
        pp02.git(self.source, "add", "4DGS/private.mp4", "weights.pt")
        revision = pp02.git(self.source, "-c", "user.name=Test", "-c", "user.email=test@localhost",
                            "commit-tree", pp02.git(self.source, "write-tree"), "-m", "native fixture")
        pp02.git(self.source, "update-ref", "HEAD", revision)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(pp02, REVISION=revision, SOURCE_TREE=tree))
        stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="3,5", SPARSECAM4D_GPU_PROFILE="single",
                                      SPARSECAM4D_CAMERA_PATH="linear", SPARSECAM4D_VIRTUAL_SUPERVISION="real",
                                      SPARSECAM4D_MODEL_DIR=str(self.base / "custom-models")))
        self.disk = SimpleNamespace(free=200 * pp02.GB)
        stack.enter_context(patch.object(pp02.shutil, "disk_usage", return_value=self.disk))
        stack.enter_context(redirect_stdout(StringIO()))
        stack.enter_context(redirect_stderr(StringIO()))

    def launch(self, *args, source=None):
        pp02.main(["--source", str(source or self.source), "--work-dir", str(self.work),
                   str(self.videos), *args])
        return json.loads((self.work / "tmp/call.json").read_text())

    def test_export_runs_only_pinned_files_and_keeps_gitlink(self):
        (self.source / "run.py").write_text("raise RuntimeError('dirty checkout')")
        bundle = self.base / "source.bundle"
        pp02.main(["--source", str(self.source), "--export-source", str(bundle)])
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""):
            cwd, args, _ = self.launch("--check-input", "--frames", "12", source=bundle)
        self.assertEqual(args, [str(self.videos), "--check-input", "--frames", "12"])
        self.assertEqual(pp02.git(cwd, "rev-list", "--count", "HEAD"), "1")
        self.assertIn(self.vggt, pp02.git(cwd, "ls-tree", "HEAD", "preprocess/submodules/VGGT"))
        objects = pp02.git(cwd, "rev-list", "--objects", "--all")
        self.assertNotIn("private.mp4", objects)
        self.assertNotIn("weights.pt", objects)
        self.assertIn("dirty checkout", (self.source / "run.py").read_text())
        self.assertFalse((self.work / "results").exists())
        self.assertFalse((self.base / "custom-models").exists())
        (Path(cwd) / "run.py").write_text("pass")
        with self.assertRaisesRegex(SystemExit, "modified native"):
            self.launch("--check-input", source=bundle)

    def test_mismatched_revision_or_bundle_tree_stops_before_execution(self):
        with patch.object(pp02, "REVISION", "0" * 40), self.assertRaisesRegex(SystemExit, "legacy"):
            self.launch("--run")
        bundle = self.base / "wrong.bundle"
        ref = f"refs/heads/native-{pp02.REVISION}"
        pp02.git(self.source, "update-ref", ref, "HEAD")
        pp02.git(self.source, "bundle", "create", bundle, ref)
        with self.assertRaisesRegex(SystemExit, "code tree"):
            self.launch("--run", source=bundle)
        self.assertFalse((self.work / "tmp/call.json").exists())

    def test_smoke_is_fresh_native_enhanced_only(self):
        for extra in (["--frames", "17"], ["--resume"], ["--check-input"], ["--mode", "wan"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                self.launch("--smoke", *extra)
        inline = "module://matplotlib_inline.backend_inline"
        with patch.dict(os.environ, MPLBACKEND=inline):
            _, args, env = self.launch("--smoke")
            self.assertEqual(os.environ["MPLBACKEND"], inline)
        scene = self.work / "results/pp02-02-05-wan-enhanced-smoke"
        self.assertEqual(args, [str(self.videos), "--output", str(scene), "--smoke"])
        self.assertEqual(env, ["dual-t4", "arc150", "wan-enhanced", str(self.base / "custom-models"),
                               "3,5", "7.5", "Agg"])
        scene.mkdir()
        with self.assertRaisesRegex(SystemExit, "overwrite"):
            self.launch("--smoke")

    def test_modes_frame_limits_and_resume_never_reuse_another_output(self):
        for mode in pp02.MODES:
            _, args, env = self.launch("--run", "--mode", mode)
            views = [] if mode == "real" else ["--views-per-gap", "8"]
            scene = self.work / "results" / f"pp02-02-05-{mode}"
            self.assertEqual(args, [str(self.videos), "--output", str(scene), *views])
            self.assertEqual(env[:3], ["dual-t4", "arc150", mode])
        output = self.base / "separate"
        opts = ["--frames", "4", "--output-root", str(output)]
        with self.assertRaisesRegex(SystemExit, "No capture"):
            self.launch("--resume", *opts)
        scene = output / "pp02-02-05-wan-enhanced-4f"
        scene.mkdir(parents=True)
        capture = scene / "capture.json"
        capture.write_text("unchanged")
        with self.assertRaisesRegex(SystemExit, "overwrite"):
            self.launch("--run", *opts)
        _, args, _ = self.launch("--resume", *opts)
        self.assertEqual(args, [str(self.videos), "--output", str(scene), "--resume",
                                "--views-per-gap", "8", "--frames", "4"])
        self.assertEqual(capture.read_text(), "unchanged")

    def test_camera_ambiguity_missing_or_extra_inputs_and_aliases_are_rejected(self):
        for name in ("pp_02_back_to_mat_02_duplicate.mp4", "pp_02_back_to_mat_01_DJI.mp4", "extra.mov"):
            extra = self.videos / name
            extra.touch()
            with self.subTest(name=name), self.assertRaisesRegex(SystemExit, "exactly one"):
                self.launch("--check-input")
            extra.unlink()
        last = self.videos / "pp_02_back_to_mat_05_camera.mp4"
        last.unlink()
        with self.assertRaisesRegex(SystemExit, "exactly one"):
            self.launch("--check-input")
        last.symlink_to(self.videos / "pp_02_back_to_mat_04_camera.mp4")
        with self.assertRaisesRegex(SystemExit, "different recording"):
            self.launch("--check-input")
        self.assertFalse(self.work.exists())

    def test_shared_volume_budget_includes_caches_and_resumable_model_downloads(self):
        models = self.base / "custom-models"
        models.mkdir()
        (models / "wan.part").write_bytes(b"0" * 20)
        (models / "vggt").write_bytes(b"0" * 5)
        scene = self.work / "results/pp02-02-05-wan-enhanced"
        need = pp02.model_bytes(self.source, os.environ, "wan-enhanced", scene)
        self.assertEqual(need, 16)
        self.assertEqual(pp02.model_bytes(self.source, os.environ, "consensus", scene), 0)
        self.disk.free = 40 * pp02.GB + pp02.output_bytes(scene, "wan-enhanced", None, False) + need - 1
        with self.assertRaisesRegex(SystemExit, "Insufficient disk"):
            self.launch("--run")
        self.assertFalse((self.work / "tmp/call.json").exists())
        scene.mkdir()
        (scene / "prepared.sha256").touch()
        self.assertEqual(pp02.model_bytes(self.source, os.environ, "wan-enhanced", scene), 1)
        (models / "alexnet").write_bytes(b"incomplete")
        with self.assertRaisesRegex(ValueError, "Invalid model cache file"):
            pp02.model_bytes(self.source, os.environ, "wan-enhanced", scene)

    def test_unsafe_destinations_and_single_gpu_masks_are_rejected(self):
        for devices in ("0", "0, 0", "-1,1"):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=devices), self.assertRaisesRegex(SystemExit, "two different"):
                self.launch("--run")
        with self.assertRaisesRegex(SystemExit, "outside"):
            self.launch("--run", "--output-root", str(self.source / "results"))
        old = self.base / "prior"
        old.mkdir()
        (old / "capture.json").touch()
        with self.assertRaisesRegex(SystemExit, "existing capture"):
            self.launch("--run", "--output-root", str(old / "another"))
        self.assertFalse(self.work.exists())
