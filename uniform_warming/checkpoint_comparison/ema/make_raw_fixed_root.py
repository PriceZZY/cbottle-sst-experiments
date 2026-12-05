"""Reverse diagnostic root: copies of the raw public cBottle-3d checkpoints with only model.json's
calendar_include_legacy_bug set to False (every other zip member byte-identical, asserted).
Usage: python -I make_raw_fixed_root.py RAW_DIR OUT_ROOT
"""
import hashlib, json, os, sys, zipfile
raw, out = sys.argv[1], sys.argv[2]
os.makedirs(os.path.join(out, "cBottle-3d"), exist_ok=False)
def sha(b): return hashlib.sha256(b).hexdigest()
for s in ["000512000", "002048000", "009856000"]:
    f = os.path.join(raw, f"training-state-{s}.checkpoint")
    dst = os.path.join(out, "cBottle-3d", f"training-state-{s}.checkpoint")
    with zipfile.ZipFile(f) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "model.json":
                m0 = json.loads(data); m = dict(m0)
                assert m["calendar_include_legacy_bug"] is True
                m["calendar_include_legacy_bug"] = False
                assert [k for k in set(m) | set(m0) if m.get(k) != m0.get(k)] == ["calendar_include_legacy_bug"]
                data = json.dumps(m).encode()
            zout.writestr(info, data)
    with zipfile.ZipFile(f) as a, zipfile.ZipFile(dst) as b:
        ma = {i.filename: sha(a.read(i.filename)) for i in a.infolist()}
        mb = {i.filename: sha(b.read(i.filename)) for i in b.infolist()}
    assert set(ma) == set(mb) and sorted(k for k in ma if ma[k] != mb[k]) == ["model.json"]
    print(s, "members identical except model.json:", sorted(k for k in ma if ma[k] == mb[k]))
