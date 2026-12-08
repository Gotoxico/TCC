from __future__ import division

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
import numpy as np
import os
import hdf5storage

class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def initialize_logger(file_dir):
    logger = logging.getLogger()
    fhandler = logging.FileHandler(filename=file_dir, mode='a')
    formatter = logging.Formatter('%(asctime)s - %(message)s',"%Y-%m-%d %H:%M:%S")
    fhandler.setFormatter(formatter)
    logger.addHandler(fhandler)
    logger.setLevel(logging.INFO)
    return logger


def save_checkpoint(model_path, epoch, iteration, model, optimizer):
    state = {
            'epoch': epoch,
            'iter': iteration,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            }
    
    torch.save(state, os.path.join(model_path, 'net_%depoch.pth' % epoch))


def save_matv73(mat_name, var_name, var):
    hdf5storage.savemat(mat_name, {var_name: var}, format='7.3', store_python_metadata=True)


def record_loss(loss_csv,epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb):
    """ Record many results."""
    loss_csv.write('{},{},{},{},{},{},{},{},{},{},{},{},{}\n'.format(epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb))
    loss_csv.flush()    
    loss_csv.close

# Had to change from separate loss functions, one for val and other for train, due to train`s one taking into account the reconstruction of RGB image using CIE 1964 as SRF (Spectral Response Function). So changed it to take into account MRAE (Mean Relative Absolute Error), RMSE (Root Mean Squared Error) and SAM (Spectral Angle Mapper)
'''
class Loss_train(nn.Module):
    def __init__(self):
        super(Loss_train, self).__init__()

    def forward(self, outputs, label):
        error = torch.abs(outputs - label) / label
        # error = torch.abs(outputs - label)
        rrmse = torch.mean(error.view(-1))
        return rrmse

class Loss_valid(nn.Module):
    def __init__(self):
        super(Loss_valid, self).__init__()

    def forward(self, outputs, label):
        error = torch.abs(outputs - label) / label
        # error = torch.abs(outputs - label)
        rrmse = torch.mean(error.view(-1))
        return rrmse


class LossTrainCSS(nn.Module):
    def __init__(self):
        super(LossTrainCSS, self).__init__()
        self.model_hs2rgb = nn.Conv2d(31, 3, 1, bias=False)
        filtersPath = './cie_1964_w_gain.npz'
        cie_matrix = np.load(filtersPath)['filters']
        cie_matrix = torch.from_numpy(np.transpose(cie_matrix, [1, 0])).unsqueeze(-1).unsqueeze(-1).float()
        self.model_hs2rgb.weight.data = cie_matrix

    def forward(self, outputs, label, rgb_label):
        rrmse = self.mrae_loss(outputs, label)
        # hs2rgb
        with torch.no_grad():
            rgb_tensor = self.model_hs2rgb(outputs)
            rgb_tensor = rgb_tensor / 255
            rgb_tensor = torch.clamp(rgb_tensor, 0, 1) * 255
            # rgb_tensor = torch.tensor(rgb_tensor, dtype=torch.uint8)
            rgb_tensor = torch.tensor(rgb_tensor).byte().float()
            rgb_tensor = rgb_tensor / 255
        rrmse_rgb = self.rgb_mrae_loss(rgb_tensor, rgb_label)
        return rrmse, rrmse_rgb

    def mrae_loss(self, outputs, label):
        error = torch.abs(outputs - label) / label
        mrae = torch.mean(error.view(-1))
        return mrae

    def rgb_mrae_loss(self, outputs, label):
        error = torch.abs(outputs - label)
        mrae = torch.mean(error.view(-1))
        return mrae
'''

# When dataset is inside RGB territory
'''
class HyperSpectral_to_RGB(nn.Module):
    def __init__(self, n_bands=31, filtersPath='/home/gotoxico/AWAN/AWAN_RealWorld_Adaptation_224_Channels/train_bepe/cie_1964_w_gain.npz'):
        super().__init__()

        self.conv = nn.Conv2d(n_bands, 3, kernel_size=1, bias=False)

        cie_matrix = np.load(filtersPath)['filters']
        cie_matrix = torch.from_numpy(np.transpose(cie_matrix, [1, 0])).unsqueeze(-1).unsqueeze(-1).float()

        self.conv.weight.data.copy_(cie_matrix)
        self.conv.weight.requires_grad = False

    def forward(self, x):
        return self.conv(x)
'''

# When dataset is outside RGB territory (Spectralwaste)
class HyperSpectral_to_RGB(nn.Module):
    def __init__(self, n_bands=224):
        super().__init__()
        self.conv = nn.Conv2d(n_bands, 3, kernel_size=1, bias=False)

    def forward(self, x):
        return self.conv(x)

class SpectralMetrics(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred, gt):
        return (
            self.mrae(pred, gt),
            self.rmse(pred, gt),
            self.sam(pred, gt),
        )

    def mrae(self, pred, gt):
        eps = 1e-6
        return torch.mean(torch.abs(pred - gt) / (gt + eps))

    def rmse(self, pred, gt):
        return torch.sqrt(torch.mean((pred - gt) ** 2))

    def sam(self, pred, gt):
        eps = 1e-6

        B, C, H, W = pred.shape

        pred = pred.reshape(B, C, -1)
        gt = gt.reshape(B, C, -1)

        dot = torch.sum(pred * gt, dim=1)

        pred_norm = torch.linalg.norm(pred, dim=1)
        gt_norm = torch.linalg.norm(gt, dim=1)

        cos = dot / (pred_norm * gt_norm + eps)
        cos = torch.clamp(cos, -1 + eps, 1 - eps)

        return torch.mean(torch.acos(cos))

