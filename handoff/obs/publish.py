"""Publish a frozen unit under a NEW release prefix, or resume its immutable upload."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]


def rclone(*args):
    return subprocess.check_output(["rclone",*map(str,args)], text=True)


def inventory(path):
    return {r["Path"]:r["Size"] for r in json.loads(rclone("lsjson","-R","--files-only","--no-modtime",
                                                          "--no-mimetype",path))}


def publish(root, base):
    validate_target(root, base)
    # Standalone uploads have no in-process proof that the files were audited.
    subprocess.run([sys.executable,str(REPO/"pipeline.py"),"audit","--deep",str(root)],check=True)
    upload_verified(root, base)


def validate_target(root, base):
    if not base.startswith("obs:") or not base[4:].strip("/"):
        raise ValueError("expected obs:bucket/release")
    if root.parent.name != "standard_v3":
        raise ValueError("expected standard_v3/<unit>")


def upload_verified(root, base):
    """Called immediately after local build + readback, or a standalone deep audit."""
    validate_target(root, base)
    base = base.rstrip("/")
    unit = root.name
    # OBS advertises physical completeness. Training admission has its own DB stage.
    marker_dir = base+"/ready/standard_v3"
    data = base+"/standard_v3/"+unit
    rclone("mkdir",marker_dir)
    marker = marker_dir+"/"+unit+".json"
    files = inventory(root)
    manifest = dict(schema_version=1,release=base.rsplit("/",1)[-1]+"-standard_v3",lerobot=unit,
                    data_prefix="obs://"+data.split(":",1)[1]+"/",file_count=len(files),
                    total_bytes=sum(files.values()),files=files,
                    verification="exact relative paths and byte lengths against frozen local release")
    if unit+".json" in rclone("lsf",marker_dir,"--files-only").splitlines():
        old = json.loads(rclone("cat",marker))
        if old["files"] != files or old["data_prefix"] != manifest["data_prefix"] or inventory(data) != files:
            raise ValueError("existing advertised snapshot differs; use a new release prefix")
        return
    rclone("copy",root,data,"--immutable","--checksum")
    if inventory(data) != files:
        raise ValueError("remote paths/lengths differ")
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/(unit+".json")
        p.write_text(json.dumps(manifest,sort_keys=True)+"\n")
        rclone("copyto",p,marker,"--immutable")
    if json.loads(rclone("cat",marker)) != manifest:
        raise ValueError("marker readback failed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("unit",type=Path)
    cli.add_argument("base",help="for example obs:egodata/Pretrain/NewDataset")
    args = cli.parse_args()
    publish(args.unit, args.base)
