import torch, os
from torch.utils.data import random_split, Dataset, DataLoader
from PIL import Image
from torch import nn
from glob import glob


class CustomDataset(Dataset):
    def __init__(self, root, transformations=None, im_type=['.png', '.jpg']):
        self.transformations = transformations 
        self.im_paths = sorted(glob(f'{root}/*/*{[i for i in im_type]}'))
        self.cls_names, self.cls_counts, count = {}, {}, 0
        for idx, im in enumerate(self.im_paths):
            class_name = self.get_single_images(im)
            if class_name not in self.cls_names:
                self.cls_names[class_name] = count
                self.cls_counts[class_name]=1
                count+=1
            else:
                self.cls_counts[class_name]+=1

    def get_single_images(self, path):
        return os.path.dirname(path).split('-')[-1]

    def __len__(self): return len(self.im_paths)

    def __getitem__(self, idx):
        im_path=self.im_paths[idx]
        im = Image.open(im_path).convert('RGB')
        gt = self.cls_names[self.get_single_images(im_path)]
        if self.transformations is not None:
            im = self.transformations(im)
        return im, gt

def get_dls(root, transformations, bs=32, split=[0.8, 0.1, 0.1], ns=4):

    ds = CustomDataset(root, transformations)
    tr_len = int(len(ds)*split[0])
    valid_len = int(len(ds)*split[1])
    test_len = int(len(ds)-tr_len-valid_len)
    tr_ds, val_ds, test_ds = random_split(ds, [tr_len, valid_len, test_len])
    tr_dl = DataLoader(tr_ds, batch_size = bs, shuffle=True, num_workers=ns);
    val_dl =DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=ns);
    ts_dl = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=ns)

    return tr_dl, val_dl, ts_dl, ds.cls_names
    
    
        