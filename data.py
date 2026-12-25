"""Download the UCI Appliances Energy Prediction dataset (id 374)."""
import io, sys, zipfile
from common import DATA_DIR, DEFAULT_DATA

URLS = [
    "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv",
]

def download(force=False):
    DATA_DIR.mkdir(exist_ok=True)
    if DEFAULT_DATA.exists() and not force:
        print(f"Dataset already present: {DEFAULT_DATA}")
        return DEFAULT_DATA
    import requests
    for url in URLS:
        try:
            print("Trying", url)
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            if url.endswith(".zip"):
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    name = next(n for n in z.namelist() if n.endswith("energydata_complete.csv"))
                    DEFAULT_DATA.write_bytes(z.read(name))
            else:
                DEFAULT_DATA.write_bytes(r.content)
            print("Saved to", DEFAULT_DATA)
            return DEFAULT_DATA
        except Exception as e:
            print("  failed:", e)
    sys.exit("Could not download automatically. Download 'energydata_complete.csv' from\n"
             "https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction\n"
             f"and place it at {DEFAULT_DATA}")

if __name__ == "__main__":
    download()
