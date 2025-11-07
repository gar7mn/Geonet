# from PIL import Image
# from io import BytesIO
# from torch.utils.data import Dataset
#
# import pandas as pd
# import torch
# class EuroSat(Dataset):
#     def __init__(self,parquet_path,transform=None):
#         super().__init__()
#         self.df = pd.read_parquet(parquet_path)
#         self.transform = transform
#     def __getitem__(self, index):
#         label =  self.df['label'][index]
#         img = self.df['image'][index]
#         image = Image.open(BytesIO(img['bytes']))
#         if self.transform:
#             image = self.transform(image)
#
#         label = torch.tensor(label, dtype=torch.long)
#         return image,label
#
#     def __len__(self):
#         return len(self.df)
import numpy as np
from datasets.arrow_dataset import Dataset
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
class EuroSat(Dataset):
    def __init__(self, dataset, transform=None):
        self.ds = dataset
        self.transform = transform or transforms.ToTensor()

    def __getitem__(self, index):
        sample = self.ds[index]
        label = torch.tensor(sample['label'], dtype=torch.long)

        # Fix image shape and convert to PIL
        image_data = np.array(sample['image'], dtype=np.uint8)
        image_data = np.squeeze(image_data)
        image = Image.fromarray(image_data)

        # Apply transform (must return a tensor)
        image = self.transform(image)

        return image, label

    def __len__(self):
        return len(self.ds)
