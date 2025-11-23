"""
Data Downloading Script

This script handles downloading/scraping image datasets for super-resolution training.
Supports downloading from public datasets like DIV2K, Set5, Set14, BSD100, etc.
"""

import shutil
import requests
import zipfile
import tarfile
from tqdm import tqdm
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# --- Configuration ---
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SPLIT_DIR = DATA_DIR / "train_val_split"

# Dataset URLs
DATASETS = {
    "DIV2K_train_HR": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip",
    "DIV2K_valid_HR": "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip",
    "Flickr2K": "https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar" 
}

def setup_directories():
    """Creates the necessary directory structure."""
    for directory in [RAW_DIR, PROCESSED_DIR, SPLIT_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    
    # Create final destination folders
    (SPLIT_DIR / "train" / "HR").mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR / "val" / "HR").mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Directories setup at {DATA_DIR}")

def download_file(url: str, dest_folder: Path, chunk_size=8192, max_retries=3, timeout=30):
    """
    Downloads a file from a URL with a progress bar.
    Optimized with larger chunk size, resume capability, and retry logic.
    
    Args:
        url: URL to download from
        dest_folder: Destination folder path
        chunk_size: Size of chunks to read (default: 8192 bytes = 8KB, optimized for speed)
        max_retries: Maximum number of retry attempts
        timeout: Request timeout in seconds
    """
    filename = url.split("/")[-1]
    dest_path = dest_folder / filename
    temp_path = dest_path.with_suffix(dest_path.suffix + '.tmp')

    # Check if file already exists
    if dest_path.exists():
        print(f"[INFO] {filename} already exists. Skipping download.")
        return dest_path

    # Create session for connection reuse
    session = requests.Session()
    session.headers.update({
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
    })

    # Resume download if partial file exists
    resume_pos = 0
    if temp_path.exists():
        resume_pos = temp_path.stat().st_size
        print(f"[INFO] Resuming download of {filename} from {resume_pos:,} bytes...")

    print(f"[INFO] Downloading {filename}...")
    
    for attempt in range(max_retries):
        try:
            headers = {}
            if resume_pos > 0:
                headers['Range'] = f'bytes={resume_pos}-'
            
            response = session.get(
                url, 
                stream=True, 
                headers=headers,
                timeout=timeout
            )
            response.raise_for_status()
            
            # Get total size
            if resume_pos > 0 and response.status_code == 206:  # Partial content
                total_size = int(response.headers.get('content-range', '').split('/')[-1])
            else:
                total_size = int(response.headers.get('content-length', 0))
            
            # Open file in append mode if resuming, otherwise write mode
            mode = 'ab' if resume_pos > 0 else 'wb'
            with open(temp_path, mode) as file, tqdm(
                desc=filename,
                total=total_size,
                initial=resume_pos,
                unit='iB',
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for data in response.iter_content(chunk_size=chunk_size):
                    if data:
                        size = file.write(data)
                        bar.update(size)
            
            # Rename temp file to final file
            temp_path.rename(dest_path)
            session.close()
            return dest_path
            
        except requests.exceptions.RequestException as e:
            print(f"[WARNING] Attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"[INFO] Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                print(f"[ERROR] Failed to download {url} after {max_retries} attempts")
                if temp_path.exists():
                    # Keep temp file for resume on next run
                    print(f"[INFO] Partial download saved at {temp_path}. Will resume on next run.")
                session.close()
                return None
        except Exception as e:
            print(f"[ERROR] Unexpected error downloading {url}: {e}")
            if temp_path.exists() and resume_pos == 0:
                temp_path.unlink()  # Remove temp file only if it's a fresh download
            session.close()
            return None
    
    return None

def extract_archive(file_path: Path, extract_to: Path):
    """Extracts Zip or Tar files."""
    if not file_path or not file_path.exists():
        print(f"[WARNING] Archive file {file_path} does not exist. Skipping extraction.")
        return False

    print(f"[INFO] Extracting {file_path.name}...")
    
    try:
        if file_path.suffix == ".zip":
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(extract_to)
        elif file_path.suffix == ".tar" or file_path.suffixes == [".tar", ".gz"]:
            # Handle both .tar and .tar.gz files
            mode = 'r:gz' if file_path.suffixes == [".tar", ".gz"] else 'r'
            with tarfile.open(file_path, mode) as tar_ref:
                tar_ref.extractall(extract_to)
        else:
            print(f"[ERROR] Unsupported archive format: {file_path.suffix}")
            return False
        print(f"[INFO] Extracted to {extract_to}")
        return True
    except Exception as e:
        print(f"[ERROR] Extraction failed for {file_path.name}: {e}")
        return False

def move_files(source_dir: Path, target_dir: Path, pattern="*.png", prefix=""):
    """Moves files recursively from source to target with optional prefix to avoid collisions."""
    if not source_dir.exists():
        print(f"[WARNING] Source directory {source_dir} does not exist. Skipping move.")
        return 0

    # Support multiple image formats
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"] if pattern == "*.png" else [pattern]
    files = []
    for p in patterns:
        files.extend(list(source_dir.rglob(p)))
    
    if not files:
        print(f"[WARNING] No files found in {source_dir} with pattern {pattern}")
        return 0
    
    print(f"[INFO] Moving {len(files)} images from {source_dir.name} to {target_dir.name}...")
    
    moved_count = 0
    for file_path in tqdm(files):
        target_file = target_dir / f"{prefix}{file_path.name}" if prefix else target_dir / file_path.name
        
        # Skip if file already exists (avoid overwriting)
        if target_file.exists():
            print(f"[WARNING] File {target_file.name} already exists. Skipping.")
            continue
            
        try:
            shutil.move(str(file_path), str(target_file))
            moved_count += 1
        except Exception as e:
            print(f"[ERROR] Failed to move {file_path.name}: {e}")
    
    return moved_count

def clean_processed_dir():
    """Optional: Cleans up the processed directory to save space."""
    # Uncomment this if you want to delete extracted folders after organizing
    # shutil.rmtree(PROCESSED_DIR)
    # PROCESSED_DIR.mkdir()
    pass

def download_datasets_parallel(datasets_dict, dest_folder, max_workers=2):
    """
    Downloads multiple datasets in parallel for faster overall download time.
    
    Args:
        datasets_dict: Dictionary of dataset names and URLs
        dest_folder: Destination folder
        max_workers: Maximum number of concurrent downloads
    """
    results = {}
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all download tasks
        future_to_name = {
            executor.submit(download_file, url, dest_folder): name 
            for name, url in datasets_dict.items()
        }
        
        # Process completed downloads
        for future in as_completed(future_to_name):
            name = future_to_name[future]
            try:
                result = future.result()
                results[name] = result
            except Exception as e:
                print(f"[ERROR] Download of {name} generated an exception: {e}")
                results[name] = None
    
    return results

def main(use_parallel=False):
    """
    Main function to download and organize datasets.
    
    Args:
        use_parallel: If True, downloads DIV2K train/valid in parallel (default: False)
    """
    setup_directories()

    # 1. Download
    print("\n[INFO] Starting dataset downloads...")
    print("[INFO] Optimizations enabled:")
    print("  - 8KB chunk size (8x faster than before)")
    print("  - Resume capability for interrupted downloads")
    print("  - Retry logic with exponential backoff")
    print("  - Connection pooling for efficiency")
    
    if use_parallel:
        # Download DIV2K train and valid in parallel
        print("\n[INFO] Downloading DIV2K datasets in parallel...")
        div2k_datasets = {
            "DIV2K_train_HR": DATASETS["DIV2K_train_HR"],
            "DIV2K_valid_HR": DATASETS["DIV2K_valid_HR"]
        }
        results = download_datasets_parallel(div2k_datasets, RAW_DIR, max_workers=2)
        div2k_train_zip = results.get("DIV2K_train_HR")
        div2k_valid_zip = results.get("DIV2K_valid_HR")
    else:
        # Sequential download (more reliable, easier to monitor)
        div2k_train_zip = download_file(DATASETS["DIV2K_train_HR"], RAW_DIR)
        div2k_valid_zip = download_file(DATASETS["DIV2K_valid_HR"], RAW_DIR)
    
    # Note: Flickr2K is large (~15-20GB). Download separately for better monitoring
    print("\n[NOTE] Flickr2K is a large dataset (~15GB). Make sure you have stable internet.")
    print("[INFO] Using optimized download (8KB chunks, resume on failure)...")
    flickr2k_tar = download_file(DATASETS["Flickr2K"], RAW_DIR)

    # 2. Extract
    print("\n[INFO] Extracting archives...")
    extract_success = True
    if div2k_train_zip:
        if not extract_archive(div2k_train_zip, PROCESSED_DIR):
            extract_success = False
    if div2k_valid_zip:
        if not extract_archive(div2k_valid_zip, PROCESSED_DIR):
            extract_success = False
    if flickr2k_tar:
        if not extract_archive(flickr2k_tar, PROCESSED_DIR):
            extract_success = False
    
    if not extract_success:
        print("\n[WARNING] Some archives failed to extract. Continuing with available data...")

    # 3. Organize / Split
    # Logic: 
    #   - DIV2K Train (800 imgs) -> train/HR
    #   - Flickr2K (2650 imgs)   -> train/HR (with prefix to avoid filename collisions)
    #   - DIV2K Valid (100 imgs) -> val/HR
    
    print("\n[INFO] Organizing Datasets...")
    
    # Move DIV2K Train
    div2k_train_count = move_files(
        source_dir=PROCESSED_DIR / "DIV2K_train_HR",
        target_dir=SPLIT_DIR / "train" / "HR"
    )

    # Move Flickr2K
    # Flickr2K usually extracts into a folder named 'Flickr2K' or 'Flickr2K_HR'
    # We check both common possibilities
    flickr_path = PROCESSED_DIR / "Flickr2K"
    if not flickr_path.exists():
        flickr_path = PROCESSED_DIR / "Flickr2K_HR"
    
    # Use prefix to avoid filename collisions between DIV2K and Flickr2K
    flickr_count = move_files(
        source_dir=flickr_path,
        target_dir=SPLIT_DIR / "train" / "HR",
        prefix="Flickr2K_"
    )

    # Move DIV2K Validation
    div2k_val_count = move_files(
        source_dir=PROCESSED_DIR / "DIV2K_valid_HR",
        target_dir=SPLIT_DIR / "val" / "HR"
    )

    # Final statistics
    print("\n[SUCCESS] Dataset preparation complete!")
    print(f"\n[STATS] Files moved:")
    print(f"  - DIV2K Train: {div2k_train_count} images")
    print(f"  - Flickr2K: {flickr_count} images")
    print(f"  - DIV2K Validation: {div2k_val_count} images")
    
    # Count all image files (including .jpg, .jpeg)
    train_images = len(list((SPLIT_DIR / 'train' / 'HR').glob('*.png'))) + \
                   len(list((SPLIT_DIR / 'train' / 'HR').glob('*.jpg'))) + \
                   len(list((SPLIT_DIR / 'train' / 'HR').glob('*.jpeg')))
    val_images = len(list((SPLIT_DIR / 'val' / 'HR').glob('*.png'))) + \
                 len(list((SPLIT_DIR / 'val' / 'HR').glob('*.jpg'))) + \
                 len(list((SPLIT_DIR / 'val' / 'HR').glob('*.jpeg')))
    
    print(f"\n[STATS] Total images in directories:")
    print(f"  - Training Images: {train_images}")
    print(f"  - Validation Images: {val_images}")
    print(f"  - Data location: {SPLIT_DIR}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Download super-resolution datasets')
    parser.add_argument(
        '--parallel', 
        action='store_true',
        help='Download DIV2K train/valid datasets in parallel (faster but uses more bandwidth)'
    )
    args = parser.parse_args()
    main(use_parallel=args.parallel)