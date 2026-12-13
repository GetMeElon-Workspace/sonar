"""Send predictions to the Simudyne leaderboard and print the reply. Never prints the key."""
import json
import re
import sys
import uuid
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
URL = "https://f-hackathon-api-f-hackathon.apps.pulse.gcp.simudyne.com/hackathon/"


def main():
    k = re.search(r"^PULSE_API_KEY=(\S+)", (ROOT / ".env").read_text(), re.M).group(1)
    if len(sys.argv) > 1:
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="predictions.parquet"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode() + Path(sys.argv[1]).read_bytes() + f"\r\n--{b}--\r\n".encode()
        req = urllib.request.Request(URL + "submissions", body, {"X-API-Key": k, "Content-Type": f"multipart/form-data; boundary={b}"})
    else:
        req = urllib.request.Request(URL + "leaderboard", headers={"X-API-Key": k})
    try:
        print(json.dumps(json.load(urllib.request.urlopen(req, timeout=300)))[:1500])
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read()[:400])


main()
