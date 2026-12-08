import random
import h5py
import numpy as np
import torch
import torch.utils.data as udata
import glob
import os

"""For all of them i deleted the lines to transpose rgb and hsi images, due to the preprocess in which paired .rgb and .tiff are already transposed to (B x H x W) and saved on .mat"""

class HyperDatasetValid(udata.Dataset):
    def __init__(self, mode='valid'):
        if mode != 'valid':
            raise Exception("Invalid mode!", mode)
        data_path = "/home/gotoxico/AWAN/DatasetCube_Electrolyzers_Split/val"
        # data_path = "/mnt/d/DatasetCube_Unlabeled_split/val"
        # data_path = './DatasetCube/val'
        # data_names = glob.glob(os.path.join(data_path, '*.mat'))
        data_names = glob.glob(os.path.join(data_path, '**', '*.mat'), recursive=True)

        self.keys = data_names
        self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        mat = h5py.File(self.keys[index], 'r')
        hyper = np.float32(np.array(mat['cube']))
        hyper = torch.Tensor(hyper)
        rgb = np.float32(np.array(mat['rgb']))
        rgb = torch.Tensor(rgb)
        mat.close()
        return rgb, hyper


class HyperDatasetTrain1(udata.Dataset):
    def __init__(self, mode='train'):
        if mode != 'train':
            raise Exception("Invalid mode!", mode)
        data_path = "/home/gotoxico/AWAN/DatasetCube_Electrolyzers_Train_4/Train1"
        # data_path = "/mnt/d/DatasetCube_Unlabeled_split_4/Train1"
        # data_path = './Dataset/Train1'
        # data_names = glob.glob(os.path.join(data_path, '*.mat'))
        data_names = glob.glob(os.path.join(data_path, '**', '*.mat'), recursive=True)

        self.keys = data_names
        random.shuffle(self.keys)
        # self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        mat = h5py.File(self.keys[index], 'r')
        hyper = np.float32(np.array(mat['cube']))
        hyper = torch.Tensor(hyper)
        rgb = np.float32(np.array(mat['rgb']))
        rgb = torch.Tensor(rgb)
        mat.close()
        return rgb, hyper


class HyperDatasetTrain2(udata.Dataset):
    def __init__(self, mode='train'):
        if mode != 'train':
            raise Exception("Invalid mode!", mode)
        data_path = "/home/gotoxico/AWAN/DatasetCube_Electrolyzers_Train_4/Train2"
        # data_path = "/mnt/d/DatasetCube_Unlabeled_split_4/Train2"
        # data_path = './Dataset/Train2'
        # data_names = glob.glob(os.path.join(data_path, '*.mat'))
        data_names = glob.glob(os.path.join(data_path, '**', '*.mat'), recursive=True)

        self.keys = data_names
        random.shuffle(self.keys)
        # self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        mat = h5py.File(self.keys[index], 'r')
        hyper = np.float32(np.array(mat['cube']))
        hyper = torch.Tensor(hyper)
        rgb = np.float32(np.array(mat['rgb']))
        rgb = torch.Tensor(rgb)
        mat.close()
        return rgb, hyper


class HyperDatasetTrain3(udata.Dataset):
    def __init__(self, mode='train'):
        if mode != 'train':
            raise Exception("Invalid mode!", mode)
        data_path = "/home/gotoxico/AWAN/DatasetCube_Electrolyzers_Train_4/Train3"
        # data_path = "/mnt/d/DatasetCube_Unlabeled_split_4/Train3"
        # data_path = './Dataset/Train3'
        # data_names = glob.glob(os.path.join(data_path, '*.mat'))
        data_names = glob.glob(os.path.join(data_path, '**', '*.mat'), recursive=True)

        self.keys = data_names
        random.shuffle(self.keys)
        # self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        mat = h5py.File(self.keys[index], 'r')
        hyper = np.float32(np.array(mat['cube']))
        hyper = torch.Tensor(hyper)
        rgb = np.float32(np.array(mat['rgb']))
        rgb = torch.Tensor(rgb)
        mat.close()
        return rgb, hyper


class HyperDatasetTrain4(udata.Dataset):
    def __init__(self, mode='train'):
        if mode != 'train':
            raise Exception("Invalid mode!", mode)
        data_path = "/home/gotoxico/AWAN/DatasetCube_Electrolyzers_Train_4/Train4"
        # data_path = "/mnt/d/DatasetCube_Unlabeled_split_4/Train4"
        # data_path = './Dataset/Train4'
        # data_names = glob.glob(os.path.join(data_path, '*.mat'))
        data_names = glob.glob(os.path.join(data_path, '**', '*.mat'), recursive=True)

        self.keys = data_names
        random.shuffle(self.keys)
        # self.keys.sort()

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        mat = h5py.File(self.keys[index], 'r')
        hyper = np.float32(np.array(mat['cube']))
        hyper = torch.Tensor(hyper)
        rgb = np.float32(np.array(mat['rgb']))
        rgb = torch.Tensor(rgb)
        mat.close()
        return rgb, hyper
