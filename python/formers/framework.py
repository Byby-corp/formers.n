"""Locate the installed nimformers package (the framework formers.n builds on).

Model definitions and fixtures such as ``models/gpt2-125m/config.json`` ship
inside that package. Resolution order: ``$NIMFORMERS_DIR``, then
``nimble path nimformers``.
"""

import os
import subprocess
from pathlib import Path


def framework_root():
    """Directory of the installed nimformers Nimble package."""
    env = os.environ.get("NIMFORMERS_DIR")
    if env:
        return Path(env).resolve()
    try:
        out = subprocess.run(["nimble", "path", "nimformers"], capture_output=True,
                             text=True, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError):
        out = []
    # Nimble may print "Info:" lines before the path; the path is the last line.
    if not out or not os.path.isabs(out[-1].strip()):
        raise RuntimeError("nimformers is not installed: run `nimble install` in formers.n "
                           "or set NIMFORMERS_DIR")
    return Path(out[-1].strip()).resolve()
