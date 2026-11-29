"""Deploy the GPU worker (services/gpu/server.py) on Modal.

One-time setup (from the repository root, with the trained runs in runs/):
    .venv\\Scripts\\pip install modal
    .venv\\Scripts\\modal setup
    .venv\\Scripts\\modal secret create eava-gpu EAVA_GPU_TOKEN=<a long random string>
    .venv\\Scripts\\modal deploy services/gpu/modal_app.py

Modal prints the worker URL. Put it and the same token in .env as EAVA_GPU_URL and
EAVA_GPU_TOKEN, and set pipeline.mode: remote in configs/app.yaml. The worker scales to zero
when idle (a cold start loads the models in about a minute); before a demo, open
<URL>/info once to wake it.
"""

import os

import modal
import yaml

# Ship the decision models named in configs/app.yaml.
_PIPELINE = yaml.safe_load(open("configs/app.yaml", encoding="utf-8"))["pipeline"]
EMOTION_RUN, BASELINE_RUN = _PIPELINE["emotion_run"], _PIPELINE["baseline_run"]

# GPU types in order of preference; Modal uses the first one with free capacity (an L4 alone
# can queue for minutes when Modal is busy). Override with EAVA_MODAL_GPU, e.g. "T4".
GPU = os.environ.get("EAVA_MODAL_GPU", "L4,A10G,T4").split(",")

image = (
    # CUDA 12 runtime with cuDNN 9: what faster-whisper (CTranslate2) needs on the GPU.
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")
    .apt_install("libsndfile1", "espeak-ng")
    .pip_install(
        "torch==2.14.1",
        "transformers==5.20.1",
        "peft==0.21.2",
        "faster-whisper==1.2.1",
        "librosa==0.11.0",
        "soundfile==0.14.0",
        "numpy==2.4.6",
        "pydantic==2.14.1",
        "pyyaml==6.0.3",
        "python-dotenv==1.2.4",
        "fastapi==0.118.0",
        "kokoro==0.9.4",
    )
    .env({"HF_HOME": "/cache/huggingface"})
    .add_local_python_source("research", "services", "shared")
    .add_local_file("configs/perception.yaml", "/root/configs/perception.yaml")
    .add_local_file("configs/app.yaml", "/root/configs/app.yaml")
    .add_local_dir(EMOTION_RUN, f"/root/{EMOTION_RUN}")
    .add_local_dir(BASELINE_RUN, f"/root/{BASELINE_RUN}")
)

app = modal.App("eava-gpu", image=image)
model_cache = modal.Volume.from_name("eava-model-cache", create_if_missing=True)


@app.cls(
    gpu=GPU,
    volumes={"/cache": model_cache},
    secrets=[modal.Secret.from_name("eava-gpu")],
    scaledown_window=600,  # stay warm for 10 minutes after the last request
    timeout=600,
)
@modal.concurrent(max_inputs=4)
class Worker:
    @modal.enter()
    def load(self) -> None:
        os.chdir("/root")
        from services.gpu.server import build  # noqa: PLC0415 - runs inside the container

        self.api = build()
        model_cache.commit()  # keep downloaded model weights for the next cold start

    @modal.asgi_app()
    def web(self):
        return self.api
