import glob
import os
import numpy as np
import torch
from torch.utils.data import Dataset

class Lung_Dataset(Dataset):
    def __init__(self,data_dir):
        self.data_dir=data_dir
        self.vol_files = glob.glob(os.path.join(data_dir, "*_vol.npy"))
        WL, WW = -600, 1500 # lung tissue
        self.min_hu = WL - WW / 2   
        self.max_hu = WL + WW / 2  

        self.pos_indices = []
        for vol_path in self.vol_files:
            mask_path = vol_path.replace("_vol.npy", "_mask.npy")
            mask = np.load(mask_path, mmap_mode='r')
            pos = np.where(mask.sum(axis=(1, 2)) > 0)[0]
            pos = pos[(pos > 0) & (pos < mask.shape[0] - 1)]
            self.pos_indices.append(pos)

    def __len__(self):
        return len(self.vol_files)

    def __getitem__(self, idx):
        vol_path=self.vol_files[idx]
        mask_path = vol_path.replace("_vol.npy", "_mask.npy")
        vol=np.load(vol_path,mmap_mode='r')
        mask=np.load(mask_path,mmap_mode='r')
    
        pos_idx = self.pos_indices[idx]
        if len(pos_idx) > 0 and np.random.rand() < 0.5:
            i = int(np.random.choice(pos_idx))
        else:
            i = np.random.randint(1, vol.shape[0] - 1)

        slices=np.stack([vol[i-1],vol[i],vol[i+1]],axis=0)
        clip_slices=np.clip(slices, self.min_hu, self.max_hu)
        normalize_slices = (clip_slices - self.min_hu) / (self.max_hu - self.min_hu)
        mask_slice=mask[i][None, ...].copy()

        image_tensor = torch.from_numpy(normalize_slices).float()
        mask_tensor = torch.from_numpy(mask_slice).float()

        return image_tensor,mask_tensor

