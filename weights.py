"""Load ImageNet-pretrained MobileNetV2, robust to blocked/flaky downloads.

Order: --weights path (or env MOBILENET_WEIGHTS) -> cached file -> download with a browser-like
User-Agent -> clear instructions for downloading it manually in a web browser.
"""
import os
import sys
import urllib.request
from pathlib import Path

import torch
import torchvision

URL = "https://download.pytorch.org/models/mobilenet_v2-b0353104.pth"
FILENAME = "mobilenet_v2-b0353104.pth"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"


def _download(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    req = urllib.request.Request(URL, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if part.stat().st_size < 5_000_000:                 # real file is ~14 MB
        part.unlink()
        raise IOError("downloaded file too small")
    part.replace(dest)


def load_mobilenet_v2(weights_path=None):
    """Returns torchvision MobileNetV2 with ImageNet weights (1000-class head still attached)."""
    path = weights_path or os.environ.get("MOBILENET_WEIGHTS")
    if not path:
        cache = Path(torch.hub.get_dir()) / "checkpoints" / FILENAME
        if cache.exists() and cache.stat().st_size < 5_000_000:
            cache.unlink()                               # leftover from a failed download
        if not cache.exists():
            print(f"Downloading MobileNetV2 weights to {cache} ...")
            try:
                _download(cache)
            except Exception as e:
                print(f"\nDownload failed: {e!r}\n\n"
                      "Download it manually: open this URL in your web browser\n"
                      f"    {URL}\n"
                      "then either save it as\n"
                      f"    {cache}\n"
                      "or save it anywhere and run the script with  --weights \"C:\\path\\to\\"
                      f"{FILENAME}\"\n(a VPN/proxy/firewall/antivirus is probably blocking Python.)")
                sys.exit(1)
        path = cache
    net = torchvision.models.mobilenet_v2(weights=None)
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net