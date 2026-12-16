"""Measure the pinned VDA CLI inside its isolated, single-GPU process."""
import os
import runpy
import sys

from parallel_views import measure


if __name__ == "__main__":
    script, count = sys.argv[1:3]
    # VDA's utils/ is a namespace package. Leaving preprocess/utils/__init__.py
    # on the search path would shadow it even if VDA appears first.
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [os.path.dirname(script)] + [p for p in sys.path if os.path.abspath(p) != here]
    sys.argv = [script, *sys.argv[3:]]
    with measure("VideoDepthAnything", int(count), "frames"):
        runpy.run_path(script, run_name="__main__")
