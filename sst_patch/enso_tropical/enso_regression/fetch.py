import sys, os, hashlib, s3fs
fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": "https://s3.dkrz.cloud"})
out = sys.argv[1]
files = []
cb = "ai-mip/NVIDIA/CMIP6/AIMIP/NVIDIA/cBottle-1-3/aimip/r1i1p{p}f1/Amon/{v}/gn/v20260323/{v}_Amon_cBottle-1-3_aimip_r1i1p{p}f1_gn_197810-202412.nc"
for v in ("tas", "psl"):
    for p in range(1, 6):
        files.append(cb.format(p=p, v=v))
for v in ("tas", "psl", "ts"):
    files.append(f"ai-mip/ERA5/mon_1deg/native6_ERA5_an_v1_Amon_{v}_1978-2024.nc")
for f in files:
    dst = os.path.join(out, os.path.basename(f))
    size = fs.info(f)["size"]
    if not (os.path.exists(dst) and os.path.getsize(dst) == size):
        fs.get(f, dst + ".part")
        os.replace(dst + ".part", dst)
    h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    print(f"{h}  {os.path.basename(dst)}  size={size}  src=s3://{f}", flush=True)
print("FETCH_DONE", flush=True)
