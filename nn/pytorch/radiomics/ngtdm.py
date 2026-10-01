import torch


class NgtdmFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy_param = torch.nn.Parameter(torch.empty(0))
        self.output_size = 5

    def forward(self, inp):
        """Coarseness, Contrast, Busyness, Complexity and Strength, as PyRadiomics defines
        them (radiomics/ngtdm.py), vectorised over the batch.

        Input rows are ``[n_i, p_i, s_i]`` per grey level, as radiomics_rs builds them.
        ``p_i`` is recomputed here as ``n_i / Nvp``: the stored column is normalised by
        the whole image's pixel count rather than by the voxels actually counted, so it
        sums to less than 1 whenever any pixel is excluded (masks, image borders).

        Until FEATURE_VERSION 2 Busyness, Complexity and Strength summed over grey-level
        pairs where one level is absent (PyRadiomics sums only over p_i, p_j != 0), and
        Busyness counted every zero |i p_i - j p_j| as 1 instead of 0.

        Every division goes through ``torch.where`` with a safe denominator in the branch
        that is discarded, so a degenerate example cannot put NaN into the gradient.
        """
        if inp.dim() == 4:
            inp = inp[:, 0]
        if inp.dim() != 3:
            inp = inp.unsqueeze(0)
        x = inp.to(dtype=torch.float, device=inp.device)
        gray_levels = x.shape[1]
        n = x[:, :, 0]                                   # voxels per grey level  [B, G]
        s = x[:, :, 2]                                   # s_i                    [B, G]
        present = n > 0                                  # [B, G]
        pair = (present[:, :, None] & present[:, None, :]).to(x.dtype)   # p_i, p_j != 0
        i = torch.arange(1, gray_levels + 1, device=x.device, dtype=x.dtype)
        diff_sq = (i[:, None] - i[None, :]) ** 2         # (i - j)^2  [G, G]
        absdiff = torch.abs(i[:, None] - i[None, :])     # |i - j|    [G, G]

        def safe(d):
            return torch.where(d != 0, d, torch.ones_like(d))

        nvp = n.sum(dim=1)                               # [B]
        p = n / safe(nvp)[:, None]                       # p_i        [B, G]
        ngp = present.sum(dim=1).to(x.dtype)             # grey levels with p_i > 0
        ps = p * s
        sum_ps = ps.sum(dim=1)
        sum_s = s.sum(dim=1)

        coarseness = torch.where(sum_ps != 0, 1 / safe(sum_ps), torch.full_like(sum_ps, 1e6))

        contrast_div = ngp * (ngp - 1)
        contrast = ((p[:, :, None] * p[:, None, :] * diff_sq).sum(dim=(1, 2))
                    * sum_s / safe(nvp))
        contrast = torch.where(contrast_div != 0, contrast / safe(contrast_div),
                               torch.zeros_like(contrast))

        ip = i * p
        busyness_div = (torch.abs(ip[:, :, None] - ip[:, None, :]) * pair).sum(dim=(1, 2))
        busyness = torch.where(busyness_div != 0, sum_ps / safe(busyness_div),
                               torch.zeros_like(sum_ps))

        complexity_num = (ps[:, :, None] + ps[:, None, :]) * pair
        complexity_div = safe(p[:, :, None] + p[:, None, :])
        complexity = (absdiff * complexity_num / complexity_div).sum(dim=(1, 2)) / safe(nvp)

        strength = ((p[:, :, None] + p[:, None, :]) * diff_sq * pair).sum(dim=(1, 2))
        strength = torch.where(sum_s != 0, strength / safe(sum_s), torch.zeros_like(strength))

        return torch.stack([coarseness, contrast, busyness, complexity, strength], dim=1)
