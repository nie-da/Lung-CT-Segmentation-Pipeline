import os
import glob
import json
import numpy as np
import pydicom as dcm
from pathlib import Path
from collections import defaultdict

# Import from your utils
from utils_dicom import *

# Get the directory where THIS script lives
SCRIPT_DIR = Path(__file__).resolve().parent
# Go up one level to the project root (since script is in 3D_Reconstruction/)
PROJECT_ROOT = SCRIPT_DIR.parent

def main():
    base_dir = PROJECT_ROOT / "dataset" / "rider_lung_ct"
    output_dir = PROJECT_ROOT / "processed_data"
    logs_dir = PROJECT_ROOT / "logs"
    
    print(f"Looking for data in: {base_dir}")
    print(f"Does it exist? {base_dir.exists()}")
    
    dataset_structure = load_files(str(base_dir))
    print(f"Found {len(dataset_structure)} patients/studies.")
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(logs_dir, exist_ok=True)

    gap_logs = []
    volumes = {}
    masks = {}

    for (patient, study), entry in dataset_structure.items():

        seg_dict = get_segMask(entry["seg"])
        if not seg_dict:
            print(f"⚠️ No SEG found for {patient} - {study}")
            continue
        
        for series_path in entry["ct"]:
            dcm_files = glob.glob(os.path.join(series_path, "*.dcm"))
            if not dcm_files: 
                continue
            series_map = defaultdict(list)
            for f in dcm_files:
                ds = dcm.dcmread(f)
                if not is_valid_ct(ds):
                    continue
                series_map[ds.SeriesInstanceUID].append(ds)
                
            for uid, slices in series_map.items():
                if not sort_slices(slices, series_path):
                    continue

                if not check_gaps(slices, patient, study, uid, gap_logs):
                    continue
                    
                vol_3d = np.stack([ds.pixel_array for ds in slices]).astype(np.float32)
                key = (patient, study, uid)
                
                volumes[key] = vol_3d

                mask_vol = assignMask(vol_3d, slices, seg_dict)

                if mask_vol is None:
                    print(f"⚠️ Warning: No mask found for {patient} - {uid}")
                else:
                    print(f"✅ Mask found! Shape: {mask_vol.shape}, Tumor pixels: {mask_vol.sum()}")
                    masks[key] = mask_vol

    save(volumes, masks, str(output_dir))
    
    with open(logs_dir / "gap_log.json", "w") as f:
        json.dump(gap_logs, f, indent=4)
        
    print(f"✅ Saved {len(gap_logs)} gap warnings to gap_log.json")

if __name__ == "__main__":
    main()