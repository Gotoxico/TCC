import torch
import torch.nn as nn
import argparse
import torch.optim as optim
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from torch.autograd import Variable
import os
import time
import random
from dataset import HyperDatasetValid, HyperDatasetTrain1, HyperDatasetTrain2, HyperDatasetTrain3, HyperDatasetTrain4  # Clean Data set
from AWAN import AWAN
from utils import AverageMeter, initialize_logger, save_checkpoint, record_loss, SpectralLoss, HyperSpectral_to_RGB, HomoscedasticMultiTaskLoss


os.environ["CUDA_DEVICE_ORDER"] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="SSR")
parser.add_argument("--batchSize", type=int, default=1, help="batch size") # Reducing batch size from less than 32 to decrease memory usage (Gotoxico`s comment)
parser.add_argument("--end_epoch", type=int, default=100+1, help="number of epochs")
parser.add_argument("--init_lr", type=float, default=1e-4, help="initial learning rate")
parser.add_argument("--decay_power", type=float, default=1.5, help="decay power")
parser.add_argument("--trade_off", type=float, default=0, help="trade_off")
parser.add_argument("--max_iter", type=float, default=300000, help="max_iter")  
parser.add_argument("--outf", type=str, default="RealWorldResults", help='path log files')
opt = parser.parse_args()


def main():
    cudnn.benchmark = True

    # load dataset
    print("\nloading dataset ...")
    train_data1 = HyperDatasetTrain1(mode='train')
    train_data2 = HyperDatasetTrain2(mode='train')
    train_data3 = HyperDatasetTrain3(mode='train')
    train_data4 = HyperDatasetTrain4(mode='train')
    print("Train1:%d,Train2:%d,Train3:%d,Train4:%d," % (len(train_data1), len(train_data2), len(train_data3), len(train_data4),))
    val_data = HyperDatasetValid(mode='valid')
    print("Validation set samples: ", len(val_data))
    # Data Loader (Input Pipeline)
    train_loader1 = DataLoader(dataset=train_data1, batch_size=opt.batchSize, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    train_loader2 = DataLoader(dataset=train_data2, batch_size=opt.batchSize, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    train_loader3 = DataLoader(dataset=train_data3, batch_size=opt.batchSize, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    train_loader4 = DataLoader(dataset=train_data4, batch_size=opt.batchSize, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)
    train_loader = [train_loader1, train_loader2, train_loader3, train_loader4]
    val_loader = DataLoader(dataset=val_data, batch_size=1,  shuffle=False, num_workers=2, pin_memory=True)

    # model
    print("\nbuilding models_baseline ...")
    model = AWAN(3, 450, 96, 4)
    # model = AWAN(3, 224, 96, 4) # Changed it to the number of output channels i need and reducing number of internal channels and DRAB`s to reduce memory consumption (Gotoxico`s comment)
    # model = AWAN(3, 224, 192, 8) # Changed it to the number of output channels i need (Gotoxico`s comment)
    print('Parameters number is ', sum(param.numel() for param in model.parameters()))

    hs2rgb = HyperSpectral_to_RGB(n_bands=450)

    if torch.cuda.is_available():
        hs2rgb = hs2rgb.cuda()

    criterion_train = SpectralLoss() # Changed both of them to the same loss function that takes into account MRAE, RMSE and SAM
    criterion_valid = SpectralLoss()
    rgb_criterion = nn.L1Loss()
    mtl_loss = HomoscedasticMultiTaskLoss(num_tasks=4).cuda()

    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)  # batchsize integer times
        hs2rgb = nn.DataParallel(hs2rgb)
    if torch.cuda.is_available():
        model.cuda()
        criterion_train.cuda()
        criterion_valid.cuda()

    # Parameters, Loss and Optimizer
    start_epoch = 0
    iteration = 0
    record_val_loss = 1000
    optimizer = optim.Adam(list(model.parameters()) + list(hs2rgb.parameters()) + list(mtl_loss.parameters()), lr=opt.init_lr, betas=(0.9, 0.999), eps=1e-08, weight_decay=0)

    # visualzation
    if not os.path.exists(opt.outf):
        os.makedirs(opt.outf)
    loss_csv = open(os.path.join(opt.outf, 'loss.csv'), 'a+')
    log_dir = os.path.join(opt.outf, 'train.log')
    logger = initialize_logger(log_dir)

    # Resume
    # resume_file = opt.outf + '/net_10epoch.pth'
    resume_file = ''
    if resume_file:
        if os.path.isfile(resume_file):
            print("=> loading checkpoint '{}'".format(resume_file))
            checkpoint = torch.load(resume_file)
            start_epoch = checkpoint['epoch']
            iteration = checkpoint['iter']
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])

    # start epoch
    for epoch in range(start_epoch+1, opt.end_epoch):
        start_time = time.time()
        hs2rgb.train()
        train_loss, train_mrae, train_rmse, train_sam, train_rgb, iteration, lr = train(train_loader, model, criterion_train, rgb_criterion, hs2rgb, mtl_loss, optimizer, epoch, iteration, opt.init_lr, opt.decay_power, opt.trade_off)
        hs2rgb.eval()
        val_loss, val_mrae, val_rmse, val_sam, val_rgb = validate(val_loader, model, criterion_valid, rgb_criterion, hs2rgb, mtl_loss)
        # Save model
        if abs(val_loss - record_val_loss) < 0.0001 or val_loss < record_val_loss:
            save_checkpoint(opt.outf, epoch, iteration, model, optimizer)
            if val_loss < record_val_loss:
                record_val_loss = val_loss
        # print loss
        end_time = time.time()
        epoch_time = end_time - start_time
        print("Epoch [%02d], Iter[%06d], Time:%.9f, learning rate : %.9f, Train Loss: %.9f Validation Loss: %.9f "
              % (epoch, iteration, epoch_time, lr, train_loss, val_loss))
        
        with torch.no_grad():
            sigmas = torch.exp(mtl_loss.log_vars).cpu()
            print(f"[σ²] MRAE={sigmas[0]:.3f}, RMSE={sigmas[1]:.3f}, SAM={sigmas[2]:.3f}, RGB={sigmas[3]:.3f}")

        # save loss
        record_loss(loss_csv, epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb)
        logger.info("Epoch [%02d], Iter[%06d], Time:%.9f, learning rate : %.9f, Train -> Loss: %.9f | MRAE: %.6f | RMSE: %.6f | SAM: %.6f | RGB: %.6f, Val -> Loss: %.9f | MRAE: %.6f | RMSE: %.6f | SAM: %.6f | RGB: %.6f | [Sigma^2] MRAE: %.6f | RMSE: %.6f | SAM: %.6f | RGB: %.6f" % (epoch, iteration, epoch_time, lr, train_loss, train_mrae, train_rmse, train_sam, train_rgb, val_loss, val_mrae, val_rmse, val_sam, val_rgb, sigmas[0].item(), sigmas[1].item(), sigmas[2].item(), sigmas[3].item()))


# Training
def train(train_loader, model, criterion_train, rgb_criterion, hs2rgb, mtl_loss, optimizer, epoch, iteration, init_lr, decay_power, trade_off):
    model.train()
    random.shuffle(train_loader)
    losses = AverageMeter()
    mrae_meter = AverageMeter()
    rmse_meter = AverageMeter()
    sam_meter  = AverageMeter()
    rgb_meter = AverageMeter()
    for k, train_data_loader in enumerate(train_loader):
        for i, (images, labels) in enumerate(train_data_loader):
            labels = labels.cuda()
            images = images.cuda()
            images = Variable(images)
            labels = Variable(labels)
            # Decaying Learning Rate
            lr = poly_lr_scheduler(optimizer, init_lr, iteration, max_iter=opt.max_iter, power=decay_power)
            iteration = iteration + 1
            # Forward + Backward + Optimize
            output = model(images)
            loss_mrae, loss_rmse, loss_sam = criterion_train(output, labels)
            # RGB consistency
            rgb_pred = torch.clamp(hs2rgb(output), 0.0, 1.0)          # (B, 3, H, W)
            loss_rgb = rgb_criterion(rgb_pred, images)

            # Total loss                    
            loss_all = mtl_loss([loss_mrae, loss_rmse, loss_sam, loss_rgb])
            optimizer.zero_grad()
            loss_all.backward()
            # Calling the step function on an Optimizer makes an update to its parameters
            optimizer.step()
            #  record loss
            losses.update(loss_all.item())
            mrae_meter.update(loss_mrae.item())
            rmse_meter.update(loss_rmse.item())
            sam_meter.update(loss_sam.item())
            rgb_meter.update(loss_rgb.item())
            print('[Epoch:%02d],[Process:%d/%d],[iter:%d],lr=%.9f,train_loss=%.9f, MRAE=%.6f, RMSE=%.6f, SAM=%.6f, RGB=%.6f'
                % (epoch, k+1, len(train_loader), iteration, lr, losses.avg, mrae_meter.avg, rmse_meter.avg, sam_meter.avg, rgb_meter.avg))

    return losses.avg, mrae_meter.avg, rmse_meter.avg, sam_meter.avg, rgb_meter.avg, iteration, lr


# Validate
def validate(val_loader, model, criterion_valid, rgb_criterion, hs2rgb, mtl_loss):
    model.eval()
    losses = AverageMeter()
    mrae_meter = AverageMeter()
    rmse_meter = AverageMeter()
    sam_meter  = AverageMeter()
    rgb_meter = AverageMeter()

    for i, (input, target) in enumerate(val_loader):
        input = input.cuda()
        target = target.cuda()
        with torch.no_grad():
            # compute output
            output = model(input)
            loss_mrae, loss_rmse, loss_sam = criterion_valid(output, target)

            rgb_pred = torch.clamp(hs2rgb(output), 0.0, 1.0)
            loss_rgb = rgb_criterion(rgb_pred, input)

            loss_all = loss_mrae + loss_rmse + loss_sam + loss_rgb

        # record loss
        losses.update(loss_all.item())
        mrae_meter.update(loss_mrae.item())
        rmse_meter.update(loss_rmse.item())
        sam_meter.update(loss_sam.item())
        rgb_meter.update(loss_rgb.item())


    return losses.avg, mrae_meter.avg, rmse_meter.avg, sam_meter.avg, rgb_meter.avg


# Learning rate
def poly_lr_scheduler(optimizer, init_lr, iteration, lr_decay_iter=1, max_iter=100, power=0.9):
    """Polynomial decay of learning rate
        :param init_lr is base learning rate
        :param iter is a current iteration
        :param lr_decay_iter how frequently decay occurs, default is 1
        :param max_iter is number of maximum iterations
        :param power is a polymomial power

    """
    if iteration % lr_decay_iter or iteration > max_iter:
        return optimizer

    lr = init_lr*(1 - iteration/max_iter)**power
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    return lr


if __name__ == '__main__':
    main()
    print(torch.__version__)
