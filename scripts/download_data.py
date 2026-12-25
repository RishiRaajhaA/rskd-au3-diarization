"""Download only sdm/validation/0000.parquet and sdm/test/0000.parquet from diarizers-community/ami."""
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "diarizers-community/ami"
REVISION = "refs/convert/parquet"
FILES = [
    "sdm/validation/0000.parquet",
    "sdm/test/0000.parquet",
]

out_dir = Path(__file__).resolve().parent.parent / "data"
out_dir.mkdir(parents=True, exist_ok=True)

for rel_path in FILES:
    print(f"Downloading {rel_path} from {REPO_ID}@{REVISION} ...")
    local_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        filename=rel_path,
        local_dir=str(out_dir),
    )
    size_mb = Path(local_path).stat().st_size / (1024 * 1024)
    print(f"Saved: {local_path} ({size_mb:.1f} MB)")
