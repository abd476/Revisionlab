"""One CPU run. Training inputs and fitted weights stay local."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version


def run():
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    for stage in ["fetch", "train", "controls", "context", "collect", "preference"]:
        subprocess.run([sys.executable, "-m", "src." + stage], check=True)
    summary = {
        "commit": os.getenv("GITHUB_SHA", "workspace"),
        "python": platform.python_version(),
        "versions": {name: version(name) for name in
                     ("numpy", "scikit-learn", "scipy", "pyarrow")},
        "hashes": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in map(Path, ["sources.json", "reviewed.json",
                                       "models/editor.json", "models/style.json", "models/context.json", "models/preference.json"])}
    }
    Path("reports/run.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
