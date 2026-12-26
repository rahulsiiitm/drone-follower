"""Packs everything the Jetson needs into dist/drone-follower-jetson.tar.gz: the code as it is in this folder, committed
or not, and the trained model. No recordings, datasets or training runs. The file holds the model: keep it private.

    python -m tools.make_jetson_package [--weights runs/detect/drone_v2/weights/best.pt]
"""
import argparse
import hashlib
import io
import os
import subprocess
import tarfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "dist", "drone-follower-jetson.tar.gz")
WEIGHTS = os.path.join(ROOT, "runs", "detect", "drone_v2", "weights", "best.pt")
FOLDERS = ("app", "configs", "deploy", "docs", "sim", "tests", "tools", "web")
FILES = ("README.md", "pytest.ini", "requirements.txt", "requirements-jetson.txt", "requirements-train.txt", "setup.sh", "models/check.jpg")
NEEDED = ("app/main.py", "configs/jetson.yaml", "deploy/jetson_setup.sh", "models/check.jpg", "requirements-jetson.txt")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def contents():
    """Files that git knows or would add, so nothing it ignores."""
    names = [n for n in git("ls-files", "-co", "--exclude-standard", "-z").split("\0") if n]
    names = [n for n in names if (n.split("/")[0] in FOLDERS or n in FILES) and os.path.exists(os.path.join(ROOT, n))]
    names = [n for n in names if not n.startswith("docs/media/")]            # pictures of the README
    missing = [n for n in NEEDED if n not in names]
    if missing:
        raise SystemExit("not found: " + ", ".join(missing))
    return sorted(set(names))


def on_linux(data):
    """Windows line ends break shell scripts and the service file."""
    return data if b"\0" in data else data.replace(b"\r\n", b"\n")


def build(weights, out):
    with open(weights, "rb") as f:
        model = f.read()
    sha = hashlib.sha256(model).hexdigest()
    version = "packed %s\ncommit %s%s\nmodel %s\nmodel sha256 %s\n" % (
        time.strftime("%Y-%m-%d %H:%M"), git("rev-parse", "--short", "HEAD").strip(),
        " with uncommitted changes" if git("status", "--porcelain").strip() else "",
        weights.replace(os.sep, "/").removeprefix(ROOT.replace(os.sep, "/") + "/"), sha)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with tarfile.open(out, "w:gz") as tar:
        def add(name, data):
            info = tarfile.TarInfo("drone-follower/" + name)
            info.size, info.mtime, info.mode = len(data), int(time.time()), 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(info, io.BytesIO(data))
        for name in contents():
            with open(os.path.join(ROOT, name), "rb") as f:
                add(name, on_linux(f.read()))
        add("models/drone.pt", model)
        add("VERSION", version.encode())
    return version


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    print(build(os.path.abspath(a.weights), a.out), end="")
    print("%s, %.0f MB" % (a.out, os.path.getsize(a.out) / 1e6))


if __name__ == "__main__":
    main()
