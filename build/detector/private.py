"""Download the private test set and unpack it safely. Never submits."""
import re
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
k = re.search(r"^PULSE_API_KEY=(\S+)", (ROOT / ".env").read_text(), re.M).group(1)
out = ROOT / "build/data/private_test.zip"
req = urllib.request.Request("https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon/private-test", headers={"X-API-Key": k})
with urllib.request.urlopen(req, timeout=600) as r, open(out, "wb") as f:
    while b := r.read(1 << 20):
        f.write(b)
z = zipfile.ZipFile(out)
assert all(not n.startswith("/") and ".." not in n for n in z.namelist())
z.extractall(out.parent)
print(time.strftime("%T"), "private set unpacked", len(z.namelist()), "entries")
