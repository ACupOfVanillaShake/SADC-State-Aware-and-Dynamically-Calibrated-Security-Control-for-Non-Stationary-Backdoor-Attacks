import hashlib
import torch
import numpy as np
from torch.nn import functional as F
from ._transforms import dct,idct
from ._clip import make_nested_projection_getter
class Codec:

    def __init__(self, device='cpu'):
        self.config = {'device': device, 'cs_block_size': 256}
        basis = make_nested_projection_getter(self.config)(256, 256)
        self._basis = basis
        self.basis_sha256 = hashlib.sha256(basis.cpu().numpy().tobytes()).hexdigest()

    def matrix(self, rows, width):
        if width != 256 or not 1 <= rows <= width:
            raise ValueError("Invalid projection dimensions")
        return self._basis[:rows]

    def compress_layer(self, tensor_layer, current_cr):
        vec = tensor_layer.view(-1)
        length = vec.numel()
        original_shape = tensor_layer.shape
        vec_dct = dct(vec.unsqueeze(0)).squeeze(0)
        block_n = self.config['cs_block_size']
        block_m = int(block_n * current_cr)
        if block_m < 1:
            block_m = 1
        phi = self.matrix(block_m, block_n)
        pad_len = (block_n - length % block_n) % block_n
        if pad_len > 0:
            vec_dct = F.pad(vec_dct, (0, pad_len))
        vec_reshaped = vec_dct.view(-1, block_n)
        compressed = torch.matmul(vec_reshaped, phi.t())
        return (compressed.flatten(), length, original_shape)

    def decompress_layer(self, compressed_vec, original_len, original_shape, current_cr):
        block_n = self.config['cs_block_size']
        block_m = int(block_n * current_cr)
        if block_m < 1:
            block_m = 1
        phi = self.matrix(block_m, block_n)
        vec_reshaped = compressed_vec.view(-1, block_m)
        reconstructed_dct = torch.matmul(vec_reshaped, phi)
        compensation = min(np.sqrt(float(block_n) / float(block_m)), 1.5)
        reconstructed_dct *= compensation
        flattened_dct = reconstructed_dct.flatten()[:original_len]
        restored_vec = idct(flattened_dct.unsqueeze(0)).squeeze(0)
        return restored_vec.view(original_shape)
