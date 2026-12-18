import torch
from torch.nn import functional as F



BANDS = ((1,4), (4,8), (8,13), (13,20), (20,35), (35,80))
CHANNELS = 65
FEATURES = CHANNELS * (CHANNELS - 1) // 2 + CHANNELS
WORDS = (FEATURES + 255) // 256


def spectral_features(x, sample_rate):
    n = x.shape[-1]
    x = x - x.mean(-1, keepdim=True)
    fft = torch.fft.rfft(x * torch.hann_window(n,device=x.device))
    freq = torch.fft.rfftfreq(n, 1/sample_rate, device=x.device)
    rows, cols = torch.triu_indices(CHANNELS, CHANNELS, 1, device=x.device)
    bands = []
    for lo, hi in BANDS:
        part = fft[..., (freq >= lo) & (freq < hi)]
        cov = (part @ part.mH).real / (n * part.shape[-1])
        power = cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-8)
        inv = power.rsqrt()
        corr = cov * inv.unsqueeze(-1) * inv.unsqueeze(-2)
        vec = torch.cat([power.log(), corr[:, rows, cols]], dim=-1)
        bands.append(F.pad(vec,(0,WORDS*256-FEATURES)))
    return torch.stack(bands,dim=1).reshape(len(x),len(BANDS)*WORDS,256)


