from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

VERSION_FILE = PROJECT_ROOT / "model_version.txt"

revision = (
    VERSION_FILE.read_text(encoding="utf-8").strip()
    if VERSION_FILE.exists()
    else "main"
)

print("Downloading VGGT-1B...")

model_path = snapshot_download(
    repo_id="facebook/VGGT-1B",
    revision=revision,
    allow_patterns=[
        "config.json",
        "model.safetensors"
    ],
    cache_dir=CHECKPOINT_DIR
)

model_path = Path(model_path)

for filename in ("config.json", "model.safetensors"):
    if not (model_path / filename).is_file():
        raise FileNotFoundError(filename)

VERSION_FILE.write_text(
    model_path.name + "\n",
    encoding="utf-8"
)

print("Model download completed.")
print("Model path:", model_path)
print("Model revision:", model_path.name)
