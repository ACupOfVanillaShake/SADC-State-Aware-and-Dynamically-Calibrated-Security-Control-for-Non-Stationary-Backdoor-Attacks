import math, secrets
def require(ok, message):
    if not ok:
        raise ValueError(message)

class PrivateGaussian:

    def __init__(self):
        self.calls = 0
        self.elements = 0

    def __reduce_ex__(self, protocol):
        raise TypeError('Private randomness is not serializable')

    def __call__(self, value, sigma):
        import numpy as np, torch
        require(math.isfinite(float(sigma)) and sigma > 0, 'Positive finite native sigma')
        chunks = []
        for offset in range(0, value.numel(), 131072):
            n = min(131072, value.numel() - offset)
            pairs = (n + 1) // 2
            words = np.frombuffer(secrets.token_bytes(16 * pairs), dtype='<u8')
            u = ((words >> 12).astype(np.float64) + 0.5) * 2.0 ** (-52)
            radius = np.sqrt(-2.0 * np.log(u[:pairs]))
            angle = 2.0 * np.pi * u[pairs:]
            z = np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1).reshape(-1)[:n]
            chunks.append(torch.from_numpy(z.copy()))
        noise = torch.cat(chunks).to(device=value.device).reshape(value.shape)
        self.calls += 1
        self.elements += value.numel()
        # Apply the checked binary64 scale before rounding the noisy release.
        return (value.double() + noise * sigma).to(dtype=value.dtype)
