import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataset import random_split
from torchvision import datasets, transforms
import lightning as L



class CIFAR10DataModule(L.LightningDataModule):
    def __init__(self, data_dir = './cifar10', batch_size = 64):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size

        self.transform = transforms.Compose([
            transforms.Resize(224),  # AlexNet expects ~224x224
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

    def prepare_data(self):
        # download
        datasets.CIFAR10(self.data_dir, train=True, download=True)
        datasets.CIFAR10(self.data_dir, train=False, download=True)

    def setup(self, stage:str):
        if stage in (None, 'fit'):
            cifar_full = datasets.CIFAR10(self.data_dir, train=True, transform=self.transform)
            self.train, self.val = random_split(cifar_full, [45000,5000])

        if stage in (None, 'test'):
            self.test = datasets.CIFAR10(self.data_dir, train=False, transform=self.transform)

    def train_dataloader(self):
        return DataLoader(self.train, batch_size = self.batch_size, shuffle=True, num_workers=4)
    
    def val_dataloader(self):
        return DataLoader(self.val, batch_size = self.batch_size, shuffle=False, num_workers=4)

    def test_dataloader(self):
        return DataLoader(self.test, batch_size = self.batch_size, shuffle=False, num_workers=4)
    
    def predict_dataloader(self):
        return DataLoader(self.test, batch_size = self.batch_size, shuffle=False, num_workers=4)
