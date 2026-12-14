import os
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as func
import torch.backends.cudnn as cudnn
import matplotlib.pyplot as plt

from data.data_info import DataInfo
from utils.torchkits import torchkits
from utils.ema import EMA
from model.model_abundance import UNet 
from model.gaussian_diffusion_abu_x0 import GaussianDiffusion
import scipy.io as scio


class SpecDiffusionNet(nn.Module):
    def __init__(self, hs_bands, timesteps=1000):
        super().__init__()
        self.hs_bands = hs_bands
        self.timesteps = timesteps
        self.net = UNet(self.timesteps, [4,8,8], [32, 32, 64, 64], 64,
               [True, True, True, True], 'gn')
        self.gauss_diffusion = GaussianDiffusion(denoise_fn=self.net, timesteps=self.timesteps, beta_schedule='cosine', improved=False)
        self._init_weights()

    def forward(self, X, X_con, E_ref=None, lam_rec=1.0, lam_sad=0.0, return_details=False):
        if E_ref is None:
            return self.gauss_diffusion.train_losses(X, X_con)

        t = torch.randint(0, self.timesteps, (X.shape[0],), device=X.device).long()
        noise = torch.randn_like(X)
        x_noisy = self.gauss_diffusion.q_sample(X, t, noise=noise)
        pred_x0 = self.gauss_diffusion.denoise_fn(x_noisy, X_con, t)

        loss_pseudo = func.mse_loss(X, pred_x0)
        Y_rec = torch.einsum('bp,nphw->nbhw', E_ref, pred_x0)
        if lam_rec > 0:
            loss_rec_mse = func.mse_loss(Y_rec, X_con)
        else:
            loss_rec_mse = torch.zeros_like(loss_pseudo)
        if lam_sad > 0:
            cos_sim = func.cosine_similarity(Y_rec, X_con, dim=1, eps=1e-8)
            loss_sad = torch.acos(cos_sim.clamp(-1.0 + 1e-6, 1.0 - 1e-6)).mean()
        else:
            loss_sad = torch.zeros_like(loss_pseudo)
        loss = loss_pseudo + lam_rec * loss_rec_mse + lam_sad * loss_sad
        if return_details:
            return loss, loss_pseudo, loss_rec_mse, loss_sad
        return loss

    def compute_loss(self, output, label=None):
        loss = output
        return loss

    def sample(self, batch_size, A_ref, data, device, continuous=False, idx=None):
        shape = (batch_size, 4, 16, 16)
        generated_spectrum = self.gauss_diffusion.sample(shape=shape, A_ref=A_ref, data=data, device=device, continuous=continuous, idx=idx)
        return generated_spectrum

    def _init_weights(self, init_type='normal'):
        for name, m in self.named_modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                if init_type == 'normal':
                    nn.init.xavier_normal_(m.weight.data)
                elif init_type == 'uniform':
                    nn.init.xavier_uniform_(m.weight.data)
                if hasattr(m, 'bias') and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)
        pass


class SDM_abun(DataInfo):
    def __init__(self, ndata, nratio=8, nsnr=0):
        super().__init__(ndata, nratio, nsnr)
        lr = [5*1e-4, 1e-2, 1e-2, 0.5e-2]
        self.lr = lr[ndata]
        self.model = SpecDiffusionNet(self.hs_bands)
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-6)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=20000, eta_min=1e-6)

        torchkits.get_param_num(self.model)
        pass

    def convert_data(self, img):
        _, B, H, W = img.shape
        img = img.reshape(B, H * W).permute(1, 0)
        return img

    def train(self, max_iter=20000, batch_size=1024, patch_size=16, lam_rec=0, lam_sad=0):
        cudnn.benchmark = True
        save_dir = './model_pth'
        os.makedirs(save_dir, exist_ok=True)
        full_data = scio.loadmat('')['data']  # HSI + pseudo-abundance, shape: (B+R, H, W), H*W=N (pixels), B: bands, R: endmembers
        full_data = torch.from_numpy(full_data).float().cuda()
        _, H, W = full_data.shape

        ref_endmember_file = ''  # reference endmembers, shape: (B, R), B: bands, R: endmembers
        E_ref = torch.from_numpy(scio.loadmat(ref_endmember_file)['weight_vca']).float().cuda()
        Y_full = full_data[0:224]
        A_full = full_data[224:228]
        best_perm, best_err = None, float('inf')
        with torch.no_grad():
            for perm in itertools.permutations(range(E_ref.shape[1])):
                Y_rec = torch.einsum('bp,phw->bhw', E_ref[:, list(perm)], A_full)
                err = ((Y_full - Y_rec) ** 2).mean().item()
                if err < best_err:
                    best_err = err
                    best_perm = perm
        E_ref = E_ref[:, list(best_perm)]

        model = self.model.cuda()
        model.train()

        patches_view = full_data.unfold(1, patch_size, 1).unfold(2, patch_size, 1)
        max_y = H - patch_size + 1
        max_x = W - patch_size + 1
        for epoch in range(0, max_iter):
            lr = self.optimizer.param_groups[0]['lr']
            ys = torch.randint(0, max_y, (batch_size,), device=full_data.device)
            xs = torch.randint(0, max_x, (batch_size,), device=full_data.device)
            batch_data = patches_view[:, ys, xs, :, :].permute(1, 0, 2, 3).contiguous()
            if torch.rand(1).item() < 0.5:
                batch_data = torch.flip(batch_data, dims=[3])
            if torch.rand(1).item() < 0.5:
                batch_data = torch.flip(batch_data, dims=[2])
            k_rot = int(torch.randint(0, 4, (1,)).item())
            if k_rot > 0:
                batch_data = torch.rot90(batch_data, k_rot, dims=[2, 3])

            data = batch_data[:, 224:228, :, :]
            data_con = batch_data[:, 0:224, :, :]
            output, loss_pseudo, loss_rec_mse, loss_sad = self.model(
                data, data_con, E_ref=E_ref,
                lam_rec=lam_rec, lam_sad=lam_sad, return_details=True
            )
            loss = model.compute_loss(output)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            if epoch % 1000 == 0:
                tol = torchkits.to_numpy(loss)
                print(epoch, lr, tol)
                torch.save(self.model.state_dict(), os.path.join(save_dir, 'abun_DDPM_sim.pth'))
            if epoch == max_iter - 1:
                torch.save(self.model.state_dict(), os.path.join(save_dir, 'abun_DDPM_sim_final.pth'))

    def show(self, Y, A_ref, batch_size=512):
        model = self.model.cuda()
        model.eval()
        model.load_state_dict(torch.load('./model_pth/abun_DDPM_sim_final.pth'))
        specs = []
        for start in range(0, Y.shape[0], batch_size):
            end = min(start + batch_size, Y.shape[0])
            y_b = Y[start:end]
            a_b = A_ref[start:end] if A_ref is not None else None
            gen_spec = model.sample(y_b.shape[0], a_b, y_b, device='cuda', continuous=False)
            specs.append(torchkits.to_numpy(gen_spec))
        return np.concatenate(specs, axis=0)


class Target(nn.Module):
    def __init__(self, hs_bands, height, width, init):
        super(Target, self).__init__()
        self.height = height
        self.width = width
        self.img = nn.Parameter(torch.ones(256, hs_bands, height, width))
        self.img.requires_grad = True

    @staticmethod
    def _grid_coords(length, patch_size, stride):
        coords = list(range(0, length - patch_size + 1, stride))
        if coords[-1] != length - patch_size:
            coords.append(length - patch_size)
        return coords

    @staticmethod
    def cut_hsi(Y, patch_size=16, stride=16):
        _, H, W = Y.shape
        ys = Target._grid_coords(H, patch_size, stride)
        xs = Target._grid_coords(W, patch_size, stride)
        data = []
        for y in ys:
            for x in xs:
                data.append(Y[:, y:y + patch_size, x:x + patch_size])
        data = np.stack(data, axis=0)
        return data

    @staticmethod
    def merge_hsi(patches, height=256, width=256, patch_size=16, stride=8):
        C = patches.shape[1]
        ys = Target._grid_coords(height, patch_size, stride)
        xs = Target._grid_coords(width, patch_size, stride)
        out = np.zeros((C, height, width), dtype=np.float64)
        count = np.zeros((1, height, width), dtype=np.float64)
        idx = 0
        for y in ys:
            for x in xs:
                out[:, y:y + patch_size, x:x + patch_size] += patches[idx]
                count[:, y:y + patch_size, x:x + patch_size] += 1.0
                idx += 1
        return (out / count).astype(np.float32)

if __name__ == '__main__':
    ndata, nratio, nsnr = 0, 8, 0  

    abun_net = SDM_abun(ndata=ndata, nratio=nratio, nsnr=nsnr)
    abun_net.train()

    Y = scio.loadmat('')  # observed HSI, shape: (B, N), N: pixels, B: bands
    Y = Y['data_20db']
    A_true = scio.loadmat('')  # ground-truth abundance, shape: (N, R), N: pixels, R: endmembers
    A_true = A_true['abundance_4end_256']
    P = 4
    patch_size = 16
    stride = 8

    Y = Y.reshape([224,256,256])
    Y_np = Target.cut_hsi(Y, patch_size=patch_size, stride=stride)
    Y = torch.tensor(Y_np).float().cuda()

    A_true = A_true.T.reshape([4,256,256])

    A_ref = Target.cut_hsi(A_true, patch_size=patch_size, stride=stride)
    A_ref = torch.tensor(A_ref).cuda().float()
    abun = abun_net.show(Y, A_ref)

    A_hat = Target.merge_hsi(abun, height=256, width=256, patch_size=patch_size, stride=stride)
    out_dir = './results'
    os.makedirs(out_dir, exist_ok=True)
    A_reshaped = A_hat.transpose(1,2,0)
    AA = A_reshaped.reshape([-1,4])
    fig, axes = plt.subplots(1, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(A_reshaped[:, :, i], cmap='jet', vmin=0, vmax=1)
        ax.set_title(f'Channel {i+1}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'subplots.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 4, figsize=(8, 8))
    for i, ax in enumerate(axes.flat):
        ax.imshow(A_true[i, :, :], cmap='jet', vmin=0, vmax=1)
        ax.set_title(f'Channel {i+1}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'subplots_gt.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
