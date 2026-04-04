# data/download_data.py
import os
import sys
import time
import urllib.request
import zipfile
import http.client
import socket

def download_with_retry(url, destination, max_retries=10):
    """Download with auto-retry on connection drops."""
    for attempt in range(max_retries):
        try:
            existing_size = os.path.getsize(destination) if os.path.exists(destination) else 0
            
            if existing_size > 0:
                print(f"\nResuming from {existing_size / (1024*1024):.0f} MB...")
                req = urllib.request.Request(url)
                req.add_header('Range', f'bytes={existing_size}-')
                response = urllib.request.urlopen(req, timeout=60)
                
                if response.status == 206:
                    total = existing_size + int(response.headers.get('Content-Length', 0))
                    mode = 'ab'
                else:
                    total = int(response.headers.get('Content-Length', 0))
                    existing_size = 0
                    mode = 'wb'
            else:
                response = urllib.request.urlopen(url, timeout=60)
                total = int(response.headers.get('Content-Length', 0))
                mode = 'wb'
            
            downloaded = existing_size
            block_size = 1024 * 256
            
            with open(destination, mode) as f:
                while True:
                    block = response.read(block_size)
                    if not block:
                        break
                    f.write(block)
                    downloaded += len(block)
                    if total > 0:
                        percent = int(downloaded * 100 / total)
                        mb = downloaded / (1024 * 1024)
                        total_mb = total / (1024 * 1024)
                        sys.stdout.write(f"\rDownloading... {percent}% ({mb:.0f}/{total_mb:.0f} MB)")
                        sys.stdout.flush()
            
            print(" Done!")
            return True
            
        except (ConnectionResetError, socket.timeout, http.client.IncompleteRead,
                urllib.error.URLError, OSError) as e:
            print(f"\nConnection dropped (attempt {attempt + 1}/{max_retries}): {e}")
            print(f"Waiting 5 seconds then retrying...")
            time.sleep(5)
    
    print("Max retries reached. Run the script again to continue.")
    return False

def main():
    os.makedirs("data/raw", exist_ok=True)

    train_url = "http://images.cocodataset.org/zips/train2017.zip"
    train_path = "data/raw/train2017.zip"

    if not os.path.exists("data/raw/train2017"):
        print("=" * 60)
        print("DOWNLOADING COCO 2017 TRAINING SET (~18GB)")
        print("Auto-retries on connection drops!")
        print("=" * 60)
        
        success = download_with_retry(train_url, train_path)
        if not success:
            print("Download incomplete. Run this script again to resume!")
            return
        
        print("Extracting images (takes a few minutes)...")
        with zipfile.ZipFile(train_path, 'r') as z:
            z.extractall("data/raw/")
        os.remove(train_path)
        print("Training images extracted!")
    else:
        print("Training images already downloaded!")

    if not os.path.exists("data/raw/val2017"):
        print("\nDownloading validation images (~1GB)...")
        download_with_retry("http://images.cocodataset.org/zips/val2017.zip", "data/raw/val2017.zip")
        with zipfile.ZipFile("data/raw/val2017.zip", 'r') as z:
            z.extractall("data/raw/")
        os.remove("data/raw/val2017.zip")
    else:
        print("Validation images already downloaded!")

    if not os.path.exists("data/raw/annotations"):
        print("\nDownloading annotations (~250MB)...")
        download_with_retry("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", "data/raw/annotations.zip")
        with zipfile.ZipFile("data/raw/annotations.zip", 'r') as z:
            z.extractall("data/raw/")
        os.remove("data/raw/annotations.zip")
    else:
        print("Annotations already downloaded!")

    train_count = len(os.listdir("data/raw/train2017")) if os.path.exists("data/raw/train2017") else 0
    val_count = len(os.listdir("data/raw/val2017")) if os.path.exists("data/raw/val2017") else 0
    print(f"\n{'=' * 60}")
    print(f"DATASET READY!")
    print(f"Training images:   {train_count:,} real-world photos")
    print(f"Validation images: {val_count:,} real-world photos")
    print(f"Total:             {train_count + val_count:,} images")
    print(f"{'=' * 60}")

if __name__ == "__main__":
    main()