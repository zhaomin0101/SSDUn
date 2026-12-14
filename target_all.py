import numpy as np
import torch
import torch.nn as nn

class Target_img(nn.Module):
    def __init__(self, hs_bands, height, width, init):
        super(Target_img, self).__init__()
        self.height = height
        self.width = width
        self.img = nn.Parameter(init)
        self.img.requires_grad = True

    def get_image(self):
        return self.img
    def check(self):
        self.img.data.clamp_(0.0, 1.0)

class Target_abun(nn.Module):
    def __init__(self, hs_bands, height, width, init):
        super(Target_abun, self).__init__()
        self.height = height
        self.width = width
        self.img = nn.Parameter(torch.randn(256, 4, height, width))
        self.img.requires_grad = True

    def get_image(self):
        return self.img

    def check(self):
        self.img.data.clamp_(0.0, 1.0)

    def cut_hsi(Y):
        data = []
        w = 16
        h = 16
        for i in range(256 // w):
            for j in range(256 // h):
                data.append(Y[:, i * w:i * w + w, j * h:j * h + h])
        data = np.stack(data, axis=0)
        return data

class Target_end_0(nn.Module):
    def __init__(self, init):
        super(Target_end_0, self).__init__()
        self.img = nn.Parameter(init)
        self.img.requires_grad = True

    def get_image(self):
        return self.img

    def check(self):
        self.img.data.clamp_(0.0, 1.0)

class Target_end(nn.Module):
    def __init__(self, init):
        super(Target_end, self).__init__()
        self.img = nn.Parameter(init)
        self.img.requires_grad = True

    def get_image(self):
        return self.img

    def check(self):
        self.img.data.clamp_(0.0, 1.0)


def simplex_proj_torch(y):
    if y.dim() == 1:
        y = y.unsqueeze(0)
        return_single = True
    else:
        return_single = False

    n = y.size(-1)
    y_sorted, _ = torch.sort(y, dim=-1, descending=True)

    cumsum = torch.cumsum(y_sorted, dim=-1) - 1
    arange = torch.arange(1, n + 1, device=y.device, dtype=y.dtype)
    thresholds = cumsum / arange.view(1, -1)

    max_threshold = torch.max(thresholds, dim=-1, keepdim=True)[0]

    projected = torch.clamp(y - max_threshold, min=0.0)

    if return_single:
        projected = projected.squeeze(0)

    return projected
