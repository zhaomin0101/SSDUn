import numpy as np
import scipy.io as sio
from utils.toolkits import toolkits


class DataInfo:
    def __init__(self, ndata=0, nratio=8, nsnr=0):
        name = self.__class__.__name__
        self.gen_path = ''
        self.folder_names = ['pavia/', 'ksc/', 'dc/', 'HyperSenti/', 'uh/']
        self.data_names = ['pavia_data_r', 'ksc_data_r', 'dc_data_r', 'hypsen_data_r', 'uh_data_r']
        self.noise = ['_20_30', '_25_35', '_30_40', '_35_45', '_40_50', '_50_60', '']
        self.file_path = self.gen_path + self.folder_names[ndata] + self.data_names[ndata] + str(nratio) + self.noise[
            nsnr] + '.mat'
        mat = sio.loadmat('')  # I_HS: (h, w, B), I_MS: (H, W, b), H*W=N (pixels), B: bands
        hsi, msi = mat['I_HS'], mat['I_MS']
        if 'I_REF' in mat.keys():
            ref = mat['I_REF']
        else:
            ref = np.ones(shape=(msi.shape[0], msi.shape[1], hsi.shape[2]))
        if 'TGT' in mat.keys():
            tgt = mat['TGT']
        else:
            tgt = hsi
        if 'K' in mat.keys():
            psf, srf = mat['K'], mat['R']
        else:
            psf = np.ones(shape=(msi.shape[0] // hsi.shape[0], msi.shape[1] // hsi.shape[1]))
            srf = np.ones(shape=(msi.shape[-1], hsi.shape[-1]))
        self.save_path = self.gen_path + self.folder_names[ndata] + name + '/r' + str(nratio) + self.noise[
            nsnr] + '/'
        hsi = hsi.astype(np.float32)
        msi = msi.astype(np.float32)
        ref = ref.astype(np.float32)
        tgt = tgt.astype(np.float32)
        self.psf = psf.astype(np.float32)
        self.srf = srf.astype(np.float32)
        self.model_save_path = self.save_path + 'model/'
        self.hsi = toolkits.channel_first(hsi)
        self.msi = toolkits.channel_first(msi)
        self.ref = toolkits.channel_first(ref)
        self.tgt = toolkits.channel_first(tgt)
        self.hs_bands, self.ms_bands = self.hsi.shape[1], self.msi.shape[1]
        self.ratio = int(self.msi.shape[-1] / self.hsi.shape[-1])
        self.height, self.width = self.msi.shape[2], self.msi.shape[3]
        pass
