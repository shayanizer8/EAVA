"""Check local dependencies and configuration without exposing secret values."""

import importlib
import os
import shutil
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
BASE_MODULES = ("pydantic", "dotenv", "pandas", "numpy")
ML_MODULES = ("torch", "torchaudio", "transformers", "faster_whisper", "librosa", "soundfile")
ML_HINT = "pip install -r requirements/ml.txt"
GPU_HINT = "GPU needed for Phase 6; use Colab, Kaggle or the cluster"


def report(status: str, message: str) -> None:
    """Print a single check result; callers must never pass secret values."""
    print(f"{status} {message}", flush=True)


def main() -> int:
    """Return a nonzero exit code when a required environment check fails."""
    failed = sys.version_info < (3, 11)
    report("FAIL" if failed else "PASS", "Python >= 3.11")
    modules: dict[str, ModuleType] = {}
    for name in (*BASE_MODULES, *ML_MODULES):
        try:
            modules[name] = importlib.import_module(name)
        except Exception:
            if name in BASE_MODULES:
                failed = True
                report("FAIL", f"{name} import; pip install -r requirements/base.txt")
            else:
                report("WARN", f"{name} import; {ML_HINT}")
        else:
            report("PASS", f"{name} import")

    torch = modules.get("torch")
    try:
        if torch is not None and torch.cuda.is_available():
            report("PASS", f"CUDA device: {torch.cuda.get_device_name(0)}")
        else:
            report("WARN", GPU_HINT)
    except Exception:
        report("WARN", GPU_HINT)

    ffmpeg_available = shutil.which("ffmpeg") is not None
    report(
        "PASS" if ffmpeg_available else "WARN",
        "ffmpeg on PATH" if ffmpeg_available else "ffmpeg not found on PATH",
    )

    env_path = ROOT / ".env"
    if env_path.is_file():
        dotenv = modules.get("dotenv")
        if dotenv is None:
            report("WARN", ".env could not be loaded; pip install -r requirements/base.txt")
        else:
            try:
                dotenv.load_dotenv(dotenv_path=env_path, verbose=False)
            except Exception:
                report("WARN", ".env could not be loaded")

    try:
        example_lines = (ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    except OSError:
        report("FAIL", ".env.example could not be read")
        return 1

    for line in example_lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name = line.split("=", 1)[0].strip()
        is_set = bool(os.environ.get(name, "").strip())
        report("PASS" if is_set else "WARN", f"{name}: {'SET' if is_set else 'MISSING'}")

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
