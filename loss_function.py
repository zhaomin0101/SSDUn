import torch
import torch.nn as nn
import torch.nn.functional as func
import torch.nn.functional as F

def Nuclear_norm(inputs):
        _, band, h, w = inputs.shape
        input = torch.reshape(inputs, (band, h*w))
        out = torch.norm(input, p='nuc')
        return out

class SparseKLloss(nn.Module):
    def __init__(self):
        super(SparseKLloss, self).__init__()

    def __call__(self, input, decay=1.0):
        input = torch.sum(input, 0, keepdim=True)
        loss = Nuclear_norm(input)
        return decay*loss

class SumToOneLoss(nn.Module):
    def __init__(self):
        super(SumToOneLoss, self).__init__()
        self.register_buffer('one', torch.tensor(1, dtype=torch.float))
        self.loss = nn.L1Loss(size_average=False)

    def get_target_tensor(self, input):
        target_tensor = self.one
        return target_tensor.expand_as(input)

    def __call__(self, input, gamma_reg=1.0):
        input = torch.sum(input, 1)
        target_tensor = self.get_target_tensor(input)
        loss = self.loss(input, target_tensor)
        return gamma_reg*loss

class Consistentloss_end(nn.Module):
    def __init__(self):
        super(Consistentloss_end, self).__init__()

    def __call__(self, input, input_gt):
        loss = func.mse_loss( input, input_gt, reduction='sum')
        return loss*256*256

class Consistentloss(nn.Module):
    def __init__(self):
        super(Consistentloss, self).__init__()

    def __call__(self, input, input_gt):
        loss = func.mse_loss( input, input_gt, reduction='sum')
        return loss

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpatialSmoothSparseLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, gamma=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, x):
        l1_loss = torch.norm(x, p=1)

        diff_h = torch.abs(x[:, 1:, :] - x[:, :-1, :])
        diff_v = torch.abs(x[1:, :, :] - x[:-1, :, :])
        tv_loss = torch.sum(diff_h) + torch.sum(diff_v)

        if self.gamma > 0:
            c = x.size(-1)
            reshaped = x.reshape(-1, c)
            nuclear_loss = torch.sum(torch.svd(reshaped)[1])
        else:
            nuclear_loss = 0.0

        return self.alpha * l1_loss + self.beta * tv_loss + self.gamma * nuclear_loss

class SmoothnessLoss2D(nn.Module):
    def __init__(self, dim=4, weight=1.0):
        super(SmoothnessLoss2D, self).__init__()
        self.dim = dim
        self.weight = weight

    def forward(self, x):
        first_diff = torch.diff(x, n=1, dim=self.dim)

        second_diff = torch.diff(first_diff, n=1, dim=self.dim)

        loss = torch.mean(torch.abs(second_diff))

        return self.weight * loss


class GaussianSmoothLoss(nn.Module):
    def __init__(self, dim=0, sigma=1.0, weight=1.0, kernel_size=5):
        super(GaussianSmoothLoss, self).__init__()
        self.dim = dim
        self.weight = weight
        self.sigma = sigma
        self.kernel_size = kernel_size

        kernel = self._create_gaussian_kernel()
        self.register_buffer('kernel', kernel)

    def _create_gaussian_kernel(self):
        x = torch.arange(self.kernel_size).float() - (self.kernel_size - 1) / 2.0
        g = torch.exp(-(x**2) / (2 * self.sigma**2))
        g = g / g.sum()
        return g.view(1, 1, 1, self.kernel_size)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = x.unsqueeze(1)

        padding = (self.kernel_size - 1) // 2
        x_padded = x

        x_smooth = F.conv2d(x_padded, 
                           self.kernel.expand(1, 1, 1, -1),
                           padding=0)

        x_smooth = x_smooth.squeeze(1).permute(2, 0, 1)

        loss = torch.mean((x.squeeze(0).permute(2, 0, 1) - x_smooth)**2)

        return self.weight * loss
