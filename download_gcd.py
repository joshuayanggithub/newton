import requests
import os
from tqdm import tqdm

# Directory to save downloads
download_dir = "/scratch/joshuaya/GarmentCodeData"
os.makedirs(download_dir, exist_ok=True)

# List of direct file URLs
file_urls = [
    "https://libdrive.ethz.ch/s/jbGQZ4Ap5YekbAK/download?path=%2FGarmentCodeData%2Fgarments_5000_0",
]

for url in file_urls:
    filename = url.split("/")[-1].split("?")[0]
    filepath = os.path.join(download_dir, filename)

    r = requests.get(url, stream=True)
    total_size = int(r.headers.get('content-length', 0))
    chunk_size = 8192

    with open(filepath, "wb") as f, tqdm(
        total=total_size, unit='B', unit_scale=True, desc=filename
    ) as pbar:
        for chunk in r.iter_content(chunk_size=chunk_size):
            f.write(chunk)
            pbar.update(len(chunk))

    print(f"Downloaded {filename} to {download_dir}")
