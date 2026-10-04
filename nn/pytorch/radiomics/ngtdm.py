import torch

# Scale of the soft "grey level present" gate 1 - exp(-n / tau) that replaces n > 0.
#
# PyRadiomics' NGTDM uses only grey levels present in the image: Ngp (the number of
# levels with n_i > 0) and pairs of present levels. As a hard test that is a step
# function with zero gradient, and on an Integrated-Gradients path b + a (x - b) a level
# absent at one end switches on or off exactly AT that end (a = 0+ or a = 1-), where no
# quadrature node lands. Measured on split 0 (Radiomics-ROAR-Methodology.md section 9.6):
# that jump was 14% of the explained output change on kermany, 2.5% on liver, and adding
# IG steps did not reduce it.
#
# n_i is a pixel count, so a present level has n >= 1 and the gate is 1 - exp(-20), which
# is 1.0 in float32: every feature on a real image (or a sliding-window / Vuong kernel) is
# bit-identical to the hard test. Only fractional counts -- the interior of an IG path --
# see the smooth rise, which IG then integrates: the kermany completeness error fell from
# 16.9% to 2.1% at the same 32 Gauss-Legendre steps (radiomics_saliency/config.py, ig_rule).
# 0 restores the hard test.
PRESENCE_TAU = 0.05


def presence(n: torch.Tensor, tau: float = None) -> torch.Tensor:
    """Soft indicator of n > 0 for non-negative counts n (see PRESENCE_TAU)."""
    tau = PRESENCE_TAU if tau is None else tau
    if tau <= 0:
        return (n > 0).to(n.dtype)
    return 1 - torch.exp(-n.clamp_min(0) / tau)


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

        "Present" is the soft gate ``presence(n)`` (see PRESENCE_TAU): identical to
        ``n > 0`` on integer counts, differentiable in between.
        """
        if inp.dim() == 4:
            inp = inp[:, 0]
        if inp.dim() != 3:
            inp = inp.unsqueeze(0)
        x = inp.to(dtype=torch.float, device=inp.device)
        gray_levels = x.shape[1]
        n = x[:, :, 0]                                   # voxels per grey level  [B, G]
        s = x[:, :, 2]                                   # s_i                    [B, G]
        present = presence(n)                            # ~ n > 0, [B, G]
        pair = present[:, :, None] * present[:, None, :]  # ~ p_i, p_j != 0
        i = torch.arange(1, gray_levels + 1, device=x.device, dtype=x.dtype)
        diff_sq = (i[:, None] - i[None, :]) ** 2         # (i - j)^2  [G, G]
        absdiff = torch.abs(i[:, None] - i[None, :])     # |i - j|    [G, G]

        def safe(d):
            return torch.where(d != 0, d, torch.ones_like(d))

        nvp = n.sum(dim=1)                               # [B]
        p = n / safe(nvp)[:, None]                       # p_i        [B, G]
        ngp = present.sum(dim=1)                         # grey levels with p_i > 0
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
