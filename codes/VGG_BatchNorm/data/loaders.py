"""
Data loaders
"""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.datasets as datasets


class PartialDataset(Dataset):
    def __init__(self, dataset, n_items=10):
        self.dataset = dataset
        self.n_items = n_items

    def __getitem__(self, index):
        return self.dataset.__getitem__(index)

    def __len__(self):
        return min(self.n_items, len(self.dataset))


def get_cifar_loader(root='datasets/cifar10', batch_size=128, train=True, shuffle=True, num_workers=4, n_items=-1, download=True, pin_memory=False):
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                     std=[0.5, 0.5, 0.5])

    data_transforms = transforms.Compose(
        [transforms.ToTensor(),
        normalize])

    dataset = datasets.CIFAR10(root=root, train=train, download=download, transform=data_transforms)
    if n_items > 0:
        dataset = PartialDataset(dataset, n_items)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin_memory)

    return loader

if __name__ == '__main__':
    import torch

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    train_loader = get_cifar_loader(pin_memory=device.type == 'cuda')
    test_loader = get_cifar_loader(train=False, shuffle=False, pin_memory=device.type == 'cuda')
    for X, y in train_loader:
        print(f'device={device}')
        if device.type == 'cuda':
            print(f'gpu={torch.cuda.get_device_name(device.index)}')
        print(f'train_size={len(train_loader.dataset)}')
        print(f'test_size={len(test_loader.dataset)}')
        print(f'batch_images_shape={tuple(X.shape)}')
        print(f'batch_labels_shape={tuple(y.shape)}')
        print(f'label_sample={y[:10].tolist()}')
        print(X[0])
        print(y[0])
        print(X[0].shape)
        img = np.transpose(X[0], [1,2,0])
        plt.imshow(img*0.5 + 0.5)
        plt.savefig('sample.png')
        print(X[0].max())
        print(X[0].min())
        break
