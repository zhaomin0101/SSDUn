import os
import time
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as func
import torch.backends.cudnn as cudnn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from data.data_info import DataInfo
from utils.torchkits import torchkits
from utils.ema import EMA
import scipy.io as scio
from loss_function import Consistentloss, SpatialSmoothSparseLoss
from train_DDPM_abun import SDM_abun
from train_DDPM_endmember import SDM_end
from target_all import Target_img, Target_abun, Target_end
from solver import solve_M_with_reg

class SDP_ESA(DataInfo):
    def __init__(self, ndata, nratio=8, nsnr=0):
        super().__init__(ndata, nratio, nsnr)
        self.abun_net = SDM_abun(ndata, nratio, nsnr)
        self.end_net = SDM_end(ndata, nratio, nsnr)

        lrs = [1e-3, 1e-3, 2.5e-3, 8e-3]
        self.lr = lrs[ndata]
        lams = [0.1, 0.1, 0.1, 1.0]
        self.lam_A, self.lam_B, self.lam_C = lams[ndata], 1, 1e-6
        self.lr_fun = lambda epoch: 1.0
        self.height = 8
        self.width = 8
        self.hs_bands = 4
        pass

    def compute_loss(self, X, hsi, E):
        X = X.permute(0,2,3,1).unsqueeze(3)
        E = E.reshape([16*16,16,16,224,4])
        Y = torch.matmul(X, E.transpose(-1, -2))
        loss = func.mse_loss(Y.squeeze(3).permute(0,3,1,2), hsi, reduction='sum')
        return loss

    def img_to_spec(self, X):
        X = X.reshape(self.hs_bands, -1)
        X = X.permute(1, 0)
        return X

    def spec_to_img(self, X):
        X = X.reshape(1, self.height, self.width, self.hs_bands)
        X = X.permute(0, 3, 1, 2)
        return X

    def train(self, data=0, A_init=0, E_init=0, A_gt=0):
        gt = A_gt.clone()
        cudnn.benchmark = True
        self.hs_bands = 224
        self.height = 16
        self.width = 16
        ddim_timesteps = 50
        t_start_end = 350
        end_timestep_seq = np.linspace(1, t_start_end, ddim_timesteps, dtype=int)
        end_timestep_prev_seq = np.append(np.array([0]), end_timestep_seq[:-1])

        t_init_end = torch.full((E_init.shape[0],), int(end_timestep_seq[-1]), device=E_init.device, dtype=torch.long)
        E_noisy_init = self.end_net.model.gauss_diffusion.q_sample(E_init, t_init_end)
        alpha_bar_start = float(self.end_net.model.gauss_diffusion.alphas_cumprod[int(end_timestep_seq[-1])].item())

        model_img = Target_img(self.hs_bands, self.height, self.width, A_init.clone()).cuda()
        model_abun = Target_abun(self.hs_bands, self.height, self.width, A_init.clone()).cuda()
        model_end = Target_end(E_noisy_init).cuda()
        opt_img = optim.Adam(model_img.parameters(), lr= 1e-4, weight_decay=self.lam_C)
        opt_abu = optim.Adam(model_abun.parameters(), lr= 1e-4, weight_decay=self.lam_C)
        opt_end = optim.Adam(model_end.parameters(), lr= 1e-4, weight_decay=self.lam_C)
        scheduler_img = optim.lr_scheduler.LambdaLR(opt_img, self.lr_fun)
        scheduler_abu = optim.lr_scheduler.LambdaLR(opt_abu, self.lr_fun)
        scheduler_end = optim.lr_scheduler.LambdaLR(opt_end, self.lr_fun)
        torchkits.get_param_num(model_abun)
        consistentloss = Consistentloss().cuda()
        spatial_loss = SpatialSmoothSparseLoss(alpha=0.5, beta=1, gamma=0).cuda()
        self.abun_net.model.load_state_dict(torch.load('./model_pth/abun_DDPM_sim_final.pth'))
        self.abun_net.model.to(device=data.device)
        self.abun_net.model.eval()
        for name, param in self.abun_net.model.named_parameters():
            param.requires_grad = False

        self.end_net.model.load_state_dict(torch.load('./model_pth/end_DDPM_sim_final.pth'))
        self.end_net.model.to(device=data.device)
        self.end_net.model.eval()
        for name, param in self.end_net.model.named_parameters():
            param.requires_grad = False

        timesteps = 1000
        model_img.train()
        ema_img = EMA(model_img, 0.9)
        ema_img.register()

        model_abun.train()
        ema_abun = EMA(model_abun, 0.9)
        ema_abun.register()

        model_end.train()
        ema_end = EMA(model_end, 0.9)
        ema_end.register()

        c = timesteps // ddim_timesteps
        ddim_timestep_seq = np.asarray(list(range(0, timesteps, c)))
        ddim_timestep_seq = ddim_timestep_seq + 1
        ddim_timestep_prev_seq = np.append(np.array([0]), ddim_timestep_seq[:-1])

        def patches_to_full(x, gh=16, gw=16):
            _, C_, H_, W_ = x.shape
            return x.reshape(gh, gw, C_, H_, W_).permute(2, 0, 3, 1, 4).reshape(1, C_, gh * H_, gw * W_)

        def full_to_patches(x_full, gh=16, gw=16, ph=16, pw=16):
            _, C_, _, _ = x_full.shape
            return x_full.reshape(C_, gh, ph, gw, pw).permute(1, 3, 0, 2, 4).reshape(gh * gw, C_, ph, pw)

        data_shifted = full_to_patches(func.pad(patches_to_full(data, 16, 16), (8, 8, 8, 8), mode='reflect'), 17, 17)

        end0 = E_init 
        abun = A_init 
        img = A_init
        endt_0 = E_init

        for step_idx, i in enumerate(reversed(range(ddim_timesteps))):
            lr = opt_abu.param_groups[0]['lr']
            use_shift = (step_idx % 2 == 1)
            abun_bs = data_shifted.shape[0] if use_shift else data.shape[0]
            t = torch.full((abun_bs,), ddim_timestep_seq[i], device=data.device, dtype=torch.long)
            t_end = torch.full((data.shape[0]*16*16,), int(end_timestep_seq[i]), device=data.device, dtype=torch.long)
            prev_t = torch.full((abun_bs,), ddim_timestep_prev_seq[i], device=data.device, dtype=torch.long)
            prev_t_end = torch.full((data.shape[0]*16*16,), int(end_timestep_prev_seq[i]), device=data.device, dtype=torch.long)
            in_steps = 5
            for j in range(in_steps):
                img = model_img.get_image()
                N, C, H, W = img.shape
                grid_h, grid_w = 256 // 16, 256 // 16
                img_2D = img.reshape(grid_h, grid_w, C, H, W)
                img_2D = img_2D.permute(0, 3, 1, 4, 2).reshape(grid_h * H, grid_w * W, C)
                re_loss = self.compute_loss(img, data, endt_0.detach())
                con_loss = consistentloss(img, abun)
                spatialloss = spatial_loss(img_2D)
                loss_img = re_loss + 5*con_loss + 5*spatialloss
                opt_img.zero_grad()
                loss_img.backward()
                opt_img.step()
                model_img.check()
                ema_img.update()

            scheduler_img.step()
            img = model_img.get_image().detach()

            for j in range(in_steps):
                xt = model_abun.get_image()
                if use_shift:
                    xt_in = full_to_patches(func.pad(patches_to_full(xt, 16, 16), (8, 8, 8, 8), mode='reflect'), 17, 17)
                    abun_in = self.abun_net.model.gauss_diffusion.denoise_fn(xt_in, data_shifted, t)
                    abun = full_to_patches(patches_to_full(abun_in, 17, 17)[:, :, 8:-8, 8:-8], 16, 16)
                else:
                    abun = self.abun_net.model.gauss_diffusion.denoise_fn(xt, data, t)
                loss_abu = consistentloss(img, abun)
                opt_abu.zero_grad()
                loss_abu.backward()
                opt_abu.step()
                ema_abun.update()
            scheduler_abu.step()
            abun = abun.detach()
            with torch.no_grad():
                xt_cur = model_abun.get_image()
                if use_shift:
                    xt_in = full_to_patches(func.pad(patches_to_full(xt_cur, 16, 16), (8, 8, 8, 8), mode='reflect'), 17, 17)
                    xt_prev_in = self.abun_net.model.gauss_diffusion.ddim_sample_step(
                        xt_in, data_shifted, t, prev_t, ddim_eta=0.0
                    )
                    xt_prev = full_to_patches(patches_to_full(xt_prev_in, 17, 17)[:, :, 8:-8, 8:-8], 16, 16)
                else:
                    xt_prev = self.abun_net.model.gauss_diffusion.ddim_sample_step(
                        xt_cur, data, t, prev_t, ddim_eta=0.0
                    )
                model_abun.img.data.copy_(xt_prev)

            Y_i = data.permute(0,2,3,1).reshape(256*256,224)
            A = img.permute(0,2,3,1).reshape(256*256,4)
            alpha_bar_cur = float(self.end_net.model.gauss_diffusion.alphas_cumprod[int(end_timestep_seq[i])].item())
            eta1 = 1
            endt_0 = torch.clamp(solve_M_with_reg(Y_i, A, end0, eta1), min=0.0)

            for j in range(in_steps):
                endt = model_end.get_image()
                end0 = self.end_net.model.gauss_diffusion.denoise_fn(endt, t_end, E_init)
                loss_end = consistentloss(end0, endt_0)
                opt_end.zero_grad()
                loss_end.backward()
                opt_end.step()
                ema_end.update()
            scheduler_end.step()
            end0 = end0.detach()
            with torch.no_grad():
                endt_prev = self.end_net.model.gauss_diffusion.ddim_sample_step(
                    model_end.get_image(), E_init, t_end, prev_t_end, ddim_eta=0.0
                )
                model_end.img.data.copy_(endt_prev)

            if step_idx % 10 == 0 or step_idx == ddim_timesteps - 1:
                rmse_a = torch.sqrt(torch.mean((img - gt) ** 2))
                print(
                    f"step={step_idx:2d} t={ddim_timestep_seq[i]:3d} t_e={end_timestep_seq[i]:3d} eta1={eta1:.2f} lr={lr:.5f} "
                    f"rmse_a={rmse_a.item():.5f} "
                    f"loss_img={loss_img.item():.2f} loss_abu={loss_abu.item():.2f} loss_end={loss_end.item():.2f}"
                )

        end_out = endt_0.reshape([256,16,16,224,4])
        end_out = end_out.permute(0,3,4,1,2)
        end_diffu = end0.reshape([256,16,16,224,4])
        end_diffu = end_diffu.permute(0,3,4,1,2)
        abun = img
        end0 = end_out

        abun = torchkits.to_numpy(abun) 
        end0 = torchkits.to_numpy(end0)
        end0_diffu = torchkits.to_numpy(end_diffu)
        return abun, end0, end0_diffu


if __name__ == '__main__':
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    program_start_time = time.perf_counter()

    ndata, nratio, nsnr = 0, 8, 0  
    abun_net = SDM_abun(ndata=ndata, nratio=nratio, nsnr=nsnr)
    abun_net.train()

    end_net = SDM_end(ndata=ndata, nratio=nratio, nsnr=nsnr)
    end_net.train()

    Y = scio.loadmat('')  # observed HSI, shape: (B, N), N: pixels, B: bands
    Y = Y['data_20db']
    A_true = scio.loadmat('')  # ground-truth abundance, shape: (N, R), N: pixels, R: endmembers
    A_true = A_true['abundance_4end_256']
    P = 4
    Y = Y.reshape([224,256,256])
    Y_np = Target_abun.cut_hsi(Y[:,:,:])
    Y = torch.tensor(Y_np).float().cuda()

    A_true = A_true.T.reshape([4,256,256])
    A_true_full = A_true.copy()
    A_ref_np = Target_abun.cut_hsi(A_true)
    A_gt = torch.tensor(A_ref_np).cuda().float()

    A_ref = scio.loadmat('')  # initial abundance patches, shape: (num_patches, R, patch_h, patch_w), num_patches*patch_h*patch_w=N (pixels), R: endmembers
    A_ref = A_ref['data']
    A_ref = torch.tensor(A_ref).cuda().float()
    ref_endmember_file = ''  # reference endmembers, shape: (B, R), B: bands, R: endmembers
    E_ref = torch.from_numpy(scio.loadmat(ref_endmember_file)['weight_vca']).float().cuda()
    best_perm_e, best_err_e = None, float('inf')
    with torch.no_grad():
        for perm in itertools.permutations(range(P)):
            Y_rec_e = torch.einsum('bp,nphw->nbhw', E_ref[:, list(perm)], A_ref)
            err_e = ((Y - Y_rec_e) ** 2).mean().item()
            if err_e < best_err_e:
                best_err_e = err_e
                best_perm_e = perm
    E_ref = E_ref[:, list(best_perm_e)]
    W = E_ref.unsqueeze(0).repeat(256*16*16, 1, 1)
    gams = [1e-3, 1e-3, 1e-3, 1e-1]
    abun_output = []
    net = SDP_ESA(ndata=ndata, nratio=nratio, nsnr=nsnr)
    abun,end0,end0_diffu = net.train(data = Y, A_init = A_ref, E_init = W, A_gt = A_gt)

    out_dir = './results'
    os.makedirs(out_dir, exist_ok=True)

    E_mul = scio.loadmat('')['E_mul']  # ground-truth pixel-wise endmembers, shape: (B, N*R), N: pixels, B: bands, R: endmembers
    E_gt_mean = E_mul.reshape(224, P, -1, order='F').mean(axis=2)

    width = 256
    height = 256
    w = 16
    h = 16
    A_hat = np.zeros([P, width, height])
    E_hat = np.zeros([224, P, width, height])
    E_hat_diffu = np.zeros([224, P, width, height])
    for i in range(width // w):
        for j in range(height // h):
                A_hat[:, i * w:i * w + w, j * h:j * h + h] = abun[height // h * i + j,:,:,:] 
    for i in range(width // w):
        for j in range(height // h):
                E_hat[:, :, i * w:i * w + w, j * h:j * h + h] = end0[height // h * i + j,:,:,:,:]
    for i in range(width // w):
        for j in range(height // h):
                E_hat_diffu[:, :, i * w:i * w + w, j * h:j * h + h] = end0_diffu[height // h * i + j,:,:,:,:] 

    best_rmse, best_perm = min(
        (np.sqrt(np.mean((A_hat[list(perm)] - A_true_full) ** 2)), perm)
        for perm in itertools.permutations(range(P))
    )
    perm_idx = list(best_perm)

    A_hat_aligned = A_hat[perm_idx].astype(np.float32)
    E_hat_aligned = E_hat[:, perm_idx].astype(np.float32)
    E_hat_diffu_aligned = E_hat_diffu[:, perm_idx].astype(np.float32)
    Y_hat = np.einsum('bphw,phw->bhw', E_hat_aligned, A_hat_aligned).astype(np.float32)

    scio.savemat(os.path.join(out_dir, 'abun_hat.mat'), {'data': A_hat_aligned})
    scio.savemat(os.path.join(out_dir, 'end_hat.mat'), {'data': E_hat_aligned})
    scio.savemat(os.path.join(out_dir, 'end_hat_diffu.mat'), {'data': E_hat_diffu_aligned})
    scio.savemat(os.path.join(out_dir, 'hsi_recon.mat'), {'data': Y_hat})

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i in range(4):
        ax = axes[i//2, i%2]
        ax.set_title(f"Endmember {i+1}")
        for j in range(16*16):
            ax.plot(end0[j, :, perm_idx[i], 1, 1], alpha=0.35, linewidth=0.8)
        ax.plot(E_gt_mean[:, i], 'k--', linewidth=1.8, label='GT Mean')
        ax.legend(loc='best', fontsize=8)
        ax.set_xlabel("Band")
        ax.set_ylabel("Reflectance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'E_subplots.png'))
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i in range(4):
        ax = axes[i//2, i%2]
        ax.set_title(f"Endmember {i+1} (DDPM)")
        for j in range(16*16):
            ax.plot(end0_diffu[j, :, perm_idx[i], 1, 1], alpha=0.35, linewidth=0.8)
        ax.plot(E_gt_mean[:, i], 'k--', linewidth=1.8, label='GT Mean')
        ax.legend(loc='best', fontsize=8)
        ax.set_xlabel("Band")
        ax.set_ylabel("Reflectance")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'E_subplots_2.png'))
    plt.close(fig)

    A_reshaped = A_hat.transpose(1,2,0)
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
        ax.imshow(A_true_full[i, :, :], cmap='jet', vmin=0, vmax=1)
        ax.set_title(f'Channel {i+1}')
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'subplots_gt.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
