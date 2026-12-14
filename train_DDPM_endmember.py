import os
import itertools
import scipy.io as scio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn
import matplotlib.pyplot as plt

from data.data_info import DataInfo
from utils.torchkits import torchkits
from utils.ema import EMA
from model.model_endmember_x0 import MLPSkipNetConfig, Activation
from model.gaussian_diffusion_end_x0 import GaussianDiffusion

class SpecDiffusionNet(nn.Module):
    def __init__(self, hs_bands, layers=5, timesteps=1000):
        super().__init__()
        self.hs_bands = hs_bands
        self.timesteps = timesteps

        self.net = MLPSkipNetConfig(num_channels=self.hs_bands,
                                    skip_layers=tuple(range(1, layers)),
                                    num_hid_channels=512,
                                    num_layers=layers,
                                    num_time_emb_channels=64,
                                    activation=Activation.silu,
                                    use_norm=True,
                                    condition_bias=1.0,
                                    dropout=0.001,
                                    last_act=Activation.none,
                                    num_time_layers=2,
                                    time_last_act=False).make_model()
        self.gauss_diffusion = GaussianDiffusion(denoise_fn=self.net, timesteps=self.timesteps, beta_schedule='cosine', improved=False)
        self._init_weights()

    def forward(self, X, Xcon):
        loss = self.gauss_diffusion.train_losses(X,Xcon)
        return loss

    def compute_loss(self, output, label=None):
        loss = output
        return loss

    def sample(self, batch_size, P, x_con, device, continuous=False, idx=None):
        shape = (batch_size, self.hs_bands, P)
        generated_spectrum = self.gauss_diffusion.sample(x_con, shape=shape, device=device, continuous=continuous, idx=idx)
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

class SDM_end(DataInfo):
    def __init__(self, ndata, nratio=8, nsnr=0):
        super().__init__(ndata, nratio, nsnr)
        lr = [5*1e-4, 1e-2, 1e-2, 0.5e-2]
        self.lr = lr[ndata]
        self.lr_fun = lambda epoch: 0.001 * max(2000 - epoch / 10, 1)
        layers = [5, 5, 5, 5]
        self.hs_bands = 224
        self.model = SpecDiffusionNet(self.hs_bands, layers=layers[ndata])
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-6)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=20000, eta_min=1e-6)
        torchkits.get_param_num(self.model)
        pass

    def convert_data(self, img):
        _, B, H, W = img.shape
        img = img.reshape(B, H * W).permute(1, 0)
        return img

    def train(self, max_iter=20000, batch_size=400):
        cudnn.benchmark = True
        save_dir = './model_pth'
        os.makedirs(save_dir, exist_ok=True)
        bundle_data = scio.loadmat('')  # endmember bundles, shape: (M, R, B), M: bundle count, B: bands, R: endmembers
        bundle_data = bundle_data['bundleLibs']
        bundle_data = torch.from_numpy(bundle_data.transpose(0, 2, 1)).float().cuda()
        N, B, P = bundle_data.shape
        ref_endmember_file = ''  # reference endmembers, shape: (B, R), B: bands, R: endmembers
        E_ref = torch.from_numpy(scio.loadmat(ref_endmember_file)['weight_vca']).float().cuda()
        bundle_mean = bundle_data.mean(dim=0)
        best_err, best_perm = min(
            (((bundle_mean[:, list(perm)] - E_ref) ** 2).mean().item(), perm)
            for perm in itertools.permutations(range(P))
        )
        bundle_data = bundle_data[:, :, list(best_perm)]
        print(f"Aligned bundles order to weight_vca: {best_perm}, RMSE: {np.sqrt(best_err):.5f}")
        con_ref = E_ref.unsqueeze(0)
        con_std = bundle_data.std(dim=0, keepdim=True)
        p_idx = torch.arange(P, device=bundle_data.device).unsqueeze(0)
        beta_dist = torch.distributions.Beta(0.5, 0.5)
        w = torch.linspace(-1.0, 1.0, B, device=bundle_data.device).view(1, B, 1)
        w2 = w ** 2 - 1.0 / 3.0
        w_cos = torch.cos(2.0 * np.pi * w)
        model = self.model.cuda()
        model.train()
        ema = EMA(model, 0.999)
        ema.register()
        for epoch in range(0, max_iter):
            lr = self.optimizer.param_groups[0]['lr']
            idx1 = torch.randint(0, N, (batch_size, P), device=bundle_data.device)
            idx2 = torch.randint(0, N, (batch_size, P), device=bundle_data.device)
            e1 = bundle_data[idx1, :, p_idx].permute(0, 2, 1)
            e2 = bundle_data[idx2, :, p_idx].permute(0, 2, 1)
            lam = beta_dist.sample((batch_size, 1, P)).to(bundle_data.device)
            x_batch = lam * e1 + (1.0 - lam) * e2
            scale = 0.95 + 0.10 * torch.rand(batch_size, 1, P, device=bundle_data.device)
            c1 = (2.0 * torch.rand(batch_size, 1, P, device=bundle_data.device) - 1.0) * 0.03
            c2 = (2.0 * torch.rand(batch_size, 1, P, device=bundle_data.device) - 1.0) * 0.03
            c3 = (2.0 * torch.rand(batch_size, 1, P, device=bundle_data.device) - 1.0) * 0.015
            poly_mod = 1.0 + c1 * w + c2 * w2 + c3 * w_cos
            x_batch = torch.clamp(x_batch * scale * poly_mod, min=0.0, max=1.0)

            noise = torch.randn(batch_size, B, P, device=bundle_data.device) * (3.0 * con_std)
            con_batch = torch.clamp(con_ref + noise, min=0.0)
            output = self.model(x_batch, con_batch)
            loss = model.compute_loss(output)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()
            ema.update()
            if epoch % 1000 == 0:
                tol = torchkits.to_numpy(loss)
                print(epoch, lr, tol)
                torch.save(self.model.state_dict(), os.path.join(save_dir, 'end_DDPM_sim.pth'))
            if epoch == max_iter - 1:
                ema.apply_shadow()
                torch.save(self.model.state_dict(), os.path.join(save_dir, 'end_DDPM_sim_final.pth'))


    def show(self, num_samples=30):
        model = self.model.cuda()
        model.eval()
        model.load_state_dict(torch.load('./model_pth/end_DDPM_sim_final.pth'))
        ref_endmember_file = ''  # reference endmembers, shape: (B, R), B: bands, R: endmembers
        E_ref = scio.loadmat(ref_endmember_file)['weight_vca'].astype(np.float32)
        E_init = E_ref.T
        E_init_t = torch.from_numpy(E_ref).cuda()[None, :].repeat(num_samples, 1, 1)
        gen_spec = model.sample(num_samples, 4, E_init_t, device='cuda', continuous=False)
        specs = torchkits.to_numpy(gen_spec)

        triu_idx = np.triu_indices(num_samples, k=1)
        plt.figure(figsize=(10, 8))
        all_stds, all_sads = [], []
        for j in range(4):
            sub = specs[:, :, j]
            std_j = sub.std(axis=0).mean()
            sub_norm = sub / (np.linalg.norm(sub, axis=1, keepdims=True) + 1e-8)
            cos_mat = np.clip(sub_norm @ sub_norm.T, -1.0, 1.0)
            sad_pair = np.arccos(cos_mat[triu_idx]).mean()
            ref_norm = E_init[j] / (np.linalg.norm(E_init[j]) + 1e-8)
            sad_ref = np.arccos(np.clip(sub_norm @ ref_norm, -1.0, 1.0)).mean()
            all_stds.append(std_j)
            all_sads.append(sad_pair)
            print(
                f'Endmember {j+1}: std={std_j:.5f}, '
                f'pairwise_SAD={sad_pair:.5f} rad ({np.degrees(sad_pair):.2f} deg), '
                f'SAD_to_ref={sad_ref:.5f} rad ({np.degrees(sad_ref):.2f} deg)'
            )

            plt.subplot(2, 2, j+1)
            for k in range(num_samples):
                plt.plot(sub[k], alpha=0.45, linewidth=0.9)
            plt.plot(E_init[j], 'k--', linewidth=1.8, label='Ref Endmember')
            plt.title(f'Endmember {j+1} (std={std_j:.4f}, SAD={np.degrees(sad_pair):.2f}°)')
            plt.legend(loc='best', fontsize=8)
        print(f'Overall: mean_std={np.mean(all_stds):.5f}, mean_pairwise_SAD={np.mean(all_sads):.5f} rad ({np.degrees(np.mean(all_sads)):.2f} deg)')
        out_dir = './results'
        os.makedirs(out_dir, exist_ok=True)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'E_subplots.png'))


if __name__ == '__main__':
    ndata, nratio, nsnr = 0, 8, 0
    bundle_file = ''  # endmember bundles, shape: (M, R, B), M: bundle count, B: bands, R: endmembers
    EM_bundles = scio.loadmat(bundle_file)
    EMr = EM_bundles['bundleLibs']
    W = EMr[0]

    plt.figure(figsize=(10, 8))
    for j in range(4):
        plt.subplot(2, 2, j+1)
        plt.plot(W[j,:])
        plt.title(f'Subplot {j+1}')
    out_dir = './results'
    os.makedirs(out_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'E_gt.png'))

    end_net = SDM_end(ndata=ndata, nratio=nratio, nsnr=nsnr)
    end_net.train()
    end_net.show()
