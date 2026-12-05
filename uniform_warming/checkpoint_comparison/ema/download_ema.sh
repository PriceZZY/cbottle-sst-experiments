#!/usr/bin/env bash
# Download the cBottle-3d EMA checkpoints from Hugging Face (nvidia/cbottle) into a fresh, empty directory on env-cess,
# pinned to the current commit of main, and verify each file against the LFS sha256 listed by the HF API.
# Run: ssh env-cess 'bash -s' < download_ema.sh   (detaches; progress in $D/download.log)
set -euo pipefail
E=$CBOTTLE_WORK/ema_20261028
D=$E/hf_download
test ! -e "$D"
mkdir -p "$D"
cd "$D"
nohup setsid bash -c '
set -euo pipefail
api=https://huggingface.co/api/models/nvidia/cbottle
curl -fsSL "$api" -o model_api.json
rev=$(python3 -I -c "import json;print(json.load(open(\"model_api.json\"))[\"sha\"])")
echo "revision $rev"
curl -fsSL "$api/tree/$rev/cBottle-3d-ema?expand=true" -o tree_ema.json
for f in cBottle-3d-ema/ema-checkpoint-000512000.checkpoint cBottle-3d-ema/ema-checkpoint-002048000.checkpoint cBottle-3d-ema/ema-checkpoint-009856000.checkpoint cBottle-3d-ema/README.md EMA_WEIGHTS.md README.md; do
  mkdir -p "$(dirname "$f")"
  curl -fsSL --retry 3 "https://huggingface.co/nvidia/cbottle/resolve/$rev/$f" -o "$f.part"
  mv "$f.part" "$f"
  echo "got $f $(stat -c %s "$f")"
done
python3 -I - <<"PY"
import json, hashlib
tree = json.load(open("tree_ema.json"))
lfs = {e["path"]: e["lfs"]["oid"] for e in tree if e.get("lfs")}
for p, oid in sorted(lfs.items()):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    print(p, h.hexdigest(), "LFS-MATCH" if h.hexdigest() == oid else "LFS-MISMATCH " + oid)
PY
echo DOWNLOAD_DONE
' > download.log 2>&1 < /dev/null &
echo "launched $!"
