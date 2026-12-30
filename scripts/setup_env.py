"""Set this repo up on a new machine, then prove that it works.

    python scripts/setup_env.py            # install, then check
    python scripts/setup_env.py --check    # only check an existing install

Works on Windows, Linux and macOS with Python 3.12, and uses only the standard
library. Everything it installs stays inside the repo (.tools/, .venv/ and
openfront/node_modules/). Running it again is safe: finished steps are skipped.

 1. Node, at the pinned version, unless a new enough Node 24 is on PATH.
 2. npm 12, which OpenFront's lockfile and .npmrc require.
 3. The openfront/ submodule at its pinned commit.
 4. OpenFront's locked dependencies, with package scripts disabled.
 5. .venv/ with PyTorch and numpy, for the learner.
 6. Check: type-check, environment tests, GPU, learner tests.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / ".tools"
NODE_DIR = TOOLS / "node"
NPM_CLI = TOOLS / "npm12" / "node_modules" / "npm" / "bin" / "npm-cli.js"
ENGINE = ROOT / "openfront"
VENV = ROOT / ".venv"
WINDOWS = os.name == "nt"
PY = VENV / ("Scripts/python.exe" if WINDOWS else "bin/python")

# The versions polytopia-zero uses. Blackwell GPUs need cu128 or newer.
TORCH, NUMPY = "torch==2.11.0", "numpy==2.4.*"
TORCH_INDEX = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cpu": "https://download.pytorch.org/whl/cpu",
    "pypi": None,       # for networks that can reach PyPI but not pytorch.org
}
GPU_PROBE = """
import sys, torch
print("torch", torch.__version__, "| gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    x = torch.ones(256, 256, device=f"cuda:{i}")
    assert float((x @ x).sum()) == 256 ** 3
    print(" ", torch.cuda.get_device_name(i), "computes")
sys.exit(1 if "--need-gpu" in sys.argv and not torch.cuda.is_available() else 0)
"""

NODE_VERSION = "24.24.0"
NODE_MIN = (24, 15)          # openfront/package.json: ">=24.15.0 <25"
NPM_VERSION = "12.1.0"
# From https://nodejs.org/dist/v24.24.0/SHASUMS256.txt. Pinned here so that a
# download is checked against this repo, not against the site it came from.
NODE_SHA256 = {
    "win-x64.zip": "97cde0e6f2bfc44422cdb37ea507ca06f257b8bd70852ee532d44684e46561fc",
    "linux-x64.tar.xz": "e18f625c59096773a08eabc889e41a9b44a265478ca3ad36441b66f8216dde17",
    "linux-arm64.tar.xz": "1d72b6c0f94bed300f455af7a57c373b1b899cf6768c51176b336a200db5de31",
    "darwin-arm64.tar.xz": "b44dda7ea8b483f634fc68905757ce3f75f20a52467d748a12dfc364eb605960",
}


def step(text: str) -> None:
    print(f"\n== {text}", flush=True)


def run(cmd: list, cwd: Path = ROOT, env: dict | None = None) -> None:
    code = subprocess.run([str(c) for c in cmd], cwd=cwd, env=env).returncode
    if code != 0:
        sys.exit(f"\nFAILED (exit {code}): {' '.join(str(c) for c in cmd)}")


def local_node() -> Path:
    # The Windows zip keeps node.exe at its root; the others use bin/.
    return NODE_DIR / "node.exe" if WINDOWS else NODE_DIR / "bin" / "node"


def node_ok(node: str | Path) -> bool:
    try:
        out = subprocess.run([str(node), "--version"], capture_output=True, text=True)
    except OSError:
        return False
    m = re.match(r"v(\d+)\.(\d+)", out.stdout)
    return bool(m) and int(m[1]) == NODE_MIN[0] and int(m[2]) >= NODE_MIN[1]


def find_node() -> Path | None:
    """The same choice af and af.cmd make: .tools first, then PATH."""
    if local_node().exists():
        return local_node() if node_ok(local_node()) else None
    on_path = shutil.which("node")
    return Path(on_path) if on_path and node_ok(on_path) else None


def install_node() -> Path:
    system = {"Windows": "win", "Linux": "linux", "Darwin": "darwin"}.get(platform.system())
    arch = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64",
            "aarch64": "arm64"}.get(platform.machine().lower())
    suffix = f"{system}-{arch}." + ("zip" if WINDOWS else "tar.xz")
    if suffix not in NODE_SHA256:
        sys.exit(f"No pinned Node for {platform.system()} {platform.machine()}. "
                 f"Install Node {NODE_MIN[0]}.{NODE_MIN[1]} or newer (below 25) and re-run.")
    if NODE_DIR.exists():
        sys.exit(f"{NODE_DIR} holds a Node this engine can't use. Remove it and re-run.")
    name = f"node-v{NODE_VERSION}-{suffix}"
    url = f"https://nodejs.org/dist/v{NODE_VERSION}/{name}"
    TOOLS.mkdir(exist_ok=True)
    # Unpack beside the target and rename, so an interrupted run leaves no
    # half-installed Node behind.
    with tempfile.TemporaryDirectory(dir=TOOLS) as tmp:
        archive = Path(tmp) / name
        print(f"downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(archive, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != NODE_SHA256[suffix]:
            sys.exit(f"{name} has the wrong SHA-256 ({digest}); not installing it.")
        out = Path(tmp) / "out"
        if WINDOWS:
            with zipfile.ZipFile(archive) as z:
                z.extractall(out)
        else:
            with tarfile.open(archive) as t:
                t.extractall(out)
        next(out.iterdir()).rename(NODE_DIR)
    return local_node()


def node_env(node: Path) -> dict:
    """npm starts child processes that look `node` up on PATH."""
    env = dict(os.environ)
    env["PATH"] = str(node.parent) + os.pathsep + env.get("PATH", "")
    return env


def has_nvidia() -> bool:
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    except OSError:
        return False


def install_python(torch_build: str) -> None:
    step("Python environment")
    if not PY.exists():
        if sys.version_info[:2] != (3, 12):
            sys.exit(f"This is Python {sys.version.split()[0]}; the learner uses 3.12. "
                     "Run this script with python3.12 (Linux) or py -3.12 (Windows).")
        run([sys.executable, "-m", "venv", VENV])
    if torch_build == "auto":
        torch_build = "cu128" if has_nvidia() else "cpu"
    index = TORCH_INDEX[torch_build]
    run([PY, "-m", "pip", "install", "-q", TORCH, *(["--index-url", index] if index else [])])
    run([PY, "-m", "pip", "install", "-q", NUMPY])
    print(f"using {PY} ({TORCH}, {torch_build})")


def install() -> Path:
    step("Node")
    node = find_node() or install_node()
    print(f"using {node}")

    step("npm")
    if not NPM_CLI.exists():
        bundled = node.parent / ("node_modules/npm/bin/npm-cli.js" if WINDOWS
                                 else "../lib/node_modules/npm/bin/npm-cli.js")
        npm = [node, bundled] if bundled.exists() else [shutil.which("npm") or "npm"]
        run([*npm, "install", "--prefix", TOOLS / "npm12", "--ignore-scripts",
             f"npm@{NPM_VERSION}"], env=node_env(node))
    print(f"using {NPM_CLI}")

    step("OpenFront engine (submodule)")
    # A submodule moved on purpose, or edited, is left alone.
    if not (ENGINE / "package.json").exists():
        run(["git", "submodule", "update", "--init", "--depth", "1", "openfront"])
    run(["git", "submodule", "status", "openfront"])

    step("OpenFront dependencies")
    # npm writes this file last, so it is absent after an interrupted install.
    lock, done = ENGINE / "package-lock.json", ENGINE / "node_modules" / ".package-lock.json"
    if done.exists() and done.stat().st_mtime >= lock.stat().st_mtime:
        print("already installed")
    else:
        run([node, NPM_CLI, "ci", "--ignore-scripts"], cwd=ENGINE, env=node_env(node))
    return node


def check() -> None:
    node = find_node()
    modules = ENGINE / "node_modules"
    if node is None or not modules.exists() or not PY.exists():
        sys.exit("Not installed yet. Run: python scripts/setup_env.py")
    step("Type-check")
    run([node, modules / "typescript" / "bin" / "tsc", "--noEmit", "-p", "tsconfig.json"],
        cwd=ROOT / "env")
    print("ok")
    step("Environment tests")
    run([node, modules / "tsx" / "dist" / "cli.mjs", "--tsconfig", ROOT / "env" / "tsconfig.json",
         "--test", *sorted((ROOT / "env" / "test").glob("*.test.ts"))])
    step("PyTorch")
    run([PY, "-c", GPU_PROBE, *(["--need-gpu"] if has_nvidia() else [])])
    step("Learner tests")
    run([PY, "-m", "unittest", "discover", "tests"])
    step("AlphaFront is ready on this machine.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="only check an existing install")
    ap.add_argument("--torch", default="auto", choices=("auto", *TORCH_INDEX),
                    help="torch build; auto picks cu128 when an NVIDIA GPU is present")
    args = ap.parse_args()
    if not args.check:
        install()
        install_python(args.torch)
    check()


if __name__ == "__main__":
    main()
