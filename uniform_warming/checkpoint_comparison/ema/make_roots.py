"""Build the two EMA roots for run_pair.py (--model public --public-root ROOT):
  root_shipped/cBottle-3d/training-state-<step>.checkpoint -> symlink to the HF file, unchanged (calendar flag as shipped: False)
  root_legacy/cBottle-3d/training-state-<step>.checkpoint  -> copy of the HF zip, every member byte-identical except model.json,
                                                              where only calendar_include_legacy_bug is set to True
Prints sha256 of every file and of every zip member, and asserts the weight members are identical.
Usage: python -I make_roots.py E_DIR
"""
import hashlib, json, os, sys, zipfile
E = sys.argv[1]
src = os.path.join(E, "hf_download", "cBottle-3d-ema")
steps = ["000512000", "002048000", "009856000"]
def sha(b): return hashlib.sha256(b).hexdigest()
for root in ("root_shipped", "root_legacy"):
    os.makedirs(os.path.join(E, root, "cBottle-3d"), exist_ok=False)
for s in steps:
    f = os.path.join(src, f"ema-checkpoint-{s}.checkpoint")
    name = f"training-state-{s}.checkpoint"
    os.symlink(f, os.path.join(E, "root_shipped", "cBottle-3d", name))
    dst = os.path.join(E, "root_legacy", "cBottle-3d", name)
    with zipfile.ZipFile(f) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "model.json":
                m = json.loads(data)
                assert m["calendar_include_legacy_bug"] is False
                m["calendar_include_legacy_bug"] = True
                new = json.dumps(m).encode()
                diff = [k for k in set(m) | set(json.loads(data)) if m.get(k) != json.loads(data).get(k)]
                assert diff == ["calendar_include_legacy_bug"], diff
                data = new
            zout.writestr(info, data)
    with zipfile.ZipFile(f) as a, zipfile.ZipFile(dst) as b:
        ma = {i.filename: sha(a.read(i.filename)) for i in a.infolist()}
        mb = {i.filename: sha(b.read(i.filename)) for i in b.infolist()}
    assert set(ma) == set(mb)
    same = sorted(k for k in ma if ma[k] == mb[k]); changed = sorted(k for k in ma if ma[k] != mb[k])
    assert changed == ["model.json"], changed
    with open(f, "rb") as fh: hf = sha(fh.read())
    with open(dst, "rb") as fh: hl = sha(fh.read())
    print(s, "shipped", hf, "| legacy copy", hl, "| identical members", same, "| changed", changed)
