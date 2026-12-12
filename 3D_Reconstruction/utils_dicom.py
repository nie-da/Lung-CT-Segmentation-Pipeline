import os
import glob
import pydicom as dcm
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import json

def load_files(base_path):
    base_path=Path(base_path)
    dataset_structure = {}
    for folder_path in base_path.glob("*/*/*"):
        if not folder_path.is_dir():
            continue

        # relative_to strips the base, so you get clean 3-tuples regardless of separators
        rel_parts = folder_path.relative_to(base_path).parts
        patient, study, series_name = rel_parts   # e.g. ('RIDER-1129164940', '2006-09-05-04592', '1-99761')

        key = (patient, study)
        dataset_structure.setdefault(key, {"ct": [], "seg": []})

        if "Tumor Segmentation" in series_name:
            dataset_structure[key]["seg"].append(str(folder_path))
        else:
            dataset_structure[key]["ct"].append(str(folder_path))
    return dataset_structure

def is_valid_ct(ds, img_dim=[512, 512]):
    # 1. Check if it's a CT. If the tag is missing, getattr returns None, which != "CT"
    if getattr(ds, "Modality", None) != "CT":
        return False
    # 2. Check the dimensions
    if [ds.Rows, ds.Columns] != img_dim:
        return False
    return True

def sort_slices(slices, series_path=""):
    if all("ImagePositionPatient" in ds for ds in slices):
        slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))
        return True
    elif all("InstanceNumber" in ds for ds in slices): 
        slices.sort(key=lambda ds: int(ds.InstanceNumber))
        print("No Image positions!")
        return True
    else:
        print("WARNING: no reliable sort key in", series_path)
        return False

def check_gaps(slices, patient, study, uid, gap_logs):

    z_diff=np.diff(np.array([float(ds.ImagePositionPatient[2]) for ds in slices]))
    if len(z_diff) == 0:
        return False
    elif len(z_diff) == 1:
        median = z_diff[0]
    else:
        # Normal case (3+ slices)
        median = np.median(z_diff)
    
    if np.allclose(z_diff,median,atol=0.01):
        return True
    else:
        bad_indices = np.where(~np.isclose(z_diff, median, atol=0.01))[0]
        print(f"⚠️ Gap! Median: {median:.2f} | File:{patient,study,uid} | Bad slices: [{bad_indices}]")

        gap_logs.append({"patient": patient,
                        "study": study,
                        "series_uid": uid,
                        "median_spacing": float(median),
                        "anomalies": [{"from_slice": int(i), "to_slice": int(i+1), "gap_mm": float(z_diff[i])} for i in bad_indices]
                        })
        return True
    """
        if z_diff[bad_indices]< 2*median+0.01: -> what to do if padding possible so dont lose patient data

        else:
            print("Gap too big!")
            continue
    """

def rescale(slices, vol_3d, key): # apply only if needed
    ds0 = slices[0]
    slope = float(ds0.get("RescaleSlope", 1))
    intercept = float(ds0.get("RescaleIntercept", 0))

    vol_hu = vol_3d.astype(np.float32) * slope + intercept
    return vol_hu
            
    
def get_segMask(seg_folders):
    seg_dict = {}
    if not seg_folders:
        return seg_dict

    seg_files = glob.glob(os.path.join(seg_folders[0], "*.dcm"))
    if not seg_files:
        return seg_dict
        
    for f in seg_files:
        seg = dcm.dcmread(f)
        
        Type = seg.PixelRepresentation
        array = np.frombuffer(seg.PixelData, np.int8 if Type==1 else np.uint8)
        mask_3d = np.unpackbits(array).reshape(int(seg.NumberOfFrames), seg.Rows, seg.Columns)
        
        for i in range(int(seg.NumberOfFrames)):
            Z = float(seg.PerFrameFunctionalGroupsSequence[i].PlanePositionSequence[0].ImagePositionPatient[2])
            
            if Z in seg_dict:
                seg_dict[Z] = np.logical_or(seg_dict[Z], mask_3d[i]).astype(np.uint8)
            else:
                seg_dict[Z] = mask_3d[i]
                
    return seg_dict

def assignMask(vol_3d, slices, seg_dict):
    # 1. Create the empty volume
    mask_vol = np.zeros(vol_3d.shape, dtype=np.uint8)
    
    # 2. Map the slices
    for i, ds in enumerate(slices):
        z = float(ds.ImagePositionPatient[2])
        
        for seg_z, mask_2d in seg_dict.items():
            if abs(z - seg_z) < 0.1:
                mask_vol[i] = mask_2d
                break 
                
    # 3. Check the result ONCE, outside the loop
    if mask_vol.sum() == 0:
        return None # Signal that no mask was found
    else:
        return mask_vol

def save(volumes, masks, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    saved_count = 0

    for key, vol in volumes.items():
        patient, study, uid = key
        
        if key in masks:
            mask = masks[key]
            
            # Use the output_dir variable instead of hardcoding "processed_data"
            np.save(os.path.join(output_dir, f"{patient}_{study}_{uid}_vol.npy"), vol)
            np.save(os.path.join(output_dir, f"{patient}_{study}_{uid}_mask.npy"), mask)
            saved_count += 1

    print(f"✅ Saved {saved_count} paired volumes and masks to {output_dir}")

        