"""Fetch pinned source paths into the running Space."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir
from time import sleep

from engine import AUTHOR_COMMIT, NIAGARA_COMMIT


def checkout(root, url, commit, pattern):
    root.mkdir(parents=True, exist_ok=True)

    def run(*args):
        subprocess.run(["git", "-C", str(root), *args], check=True)

    if not (root / ".git").exists():
        run("init", "--quiet")
        run("remote", "add", "origin", url)
        run("config", "remote.origin.promisor", "true")
        run("config", "remote.origin.partialclonefilter", "blob:none")
    if not (root / pattern).exists():
        run("sparse-checkout", "set", "--no-cone", f"/{pattern}")
        for attempt in range(3):
            try:
                run("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", commit)
            except subprocess.CalledProcessError:
                if attempt == 2:
                    raise
                sleep(2 ** attempt)
            else:
                break
        run("checkout", "--quiet", "--detach", commit)


if __name__ == "__main__":
    home = Path(os.environ.get("CASCADELAB_RUNTIME", str(Path(gettempdir()) / "cascadelab-runtime")))
    author, niagara = home / "author", home / "niagara"
    checkout(author, "https://github.com/mzelling/rational-llm-cascades.git", AUTHOR_COMMIT,
             "experiments/optimize_cascade.py")
    checkout(niagara, "https://github.com/mzelling/niagara.git", NIAGARA_COMMIT, "niagara/")
    os.environ.update(CASCADELAB_AUTHOR=str(author), CASCADELAB_NIAGARA=str(niagara))
    os.execv(sys.executable, [sys.executable, "-u", str(Path(__file__).with_name("app.py"))])
