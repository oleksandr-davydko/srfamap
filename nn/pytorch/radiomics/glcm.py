import sys
import torch


class GlcmFeatures(torch.nn.Module):
    # 60 iterations: on symmetric GLCMs MCC is a genuine eigenvalue below 1 with a small
    # spectral gap, and 30 left up to 4e-4 relative error (5e-7 at 60, measured on the
    # test images; ~18% more time in this layer).
    def __init__(self, gray_levels: int = 256, mcc_power_iters: int = 60, mcc_subspace_block: int = 6):
        super().__init__()
        self.output_size = 24
        self.gray_levels = gray_levels
        # Orthogonal (block power) iteration settings for the Maximal Correlation
        # Coefficient. ``block`` vectors are iterated together and QR-reorthonormalised
        # each step, so the columns converge to the leading eigenvectors *in order*;
        # more iterations converge them more tightly (matters only when the spectrum
        # is clustered). block > 2 gives the 2nd eigenvector some margin.
        self.mcc_power_iters = mcc_power_iters
        self.mcc_subspace_block = mcc_subspace_block
        self.dummy_param = torch.nn.Parameter(torch.empty(0))
        self.register_buffer('difference_index', torch.arange(0, gray_levels - 1, dtype=torch.float32))
        self.register_buffer('sum_index', torch.arange(2, gray_levels * 2, dtype=torch.float32))

    def get_difference_average(self, p_x_minus_y) -> torch.Tensor:
        return torch.sum(p_x_minus_y * torch.arange(0, 255).to(self.dummy_param.device), dim=1)

    def get_difference_variance(self, difference_average: float, p_x_minus_y) -> torch.Tensor:
        kda = (torch.arange(255).repeat(difference_average.size(0)).reshape(difference_average.size(0), 255).to(self.dummy_param.device) - difference_average.reshape(-1, 1)) ** 2
        return torch.sum(kda * p_x_minus_y, dim=1)

    def get_difference_entropy(self, p_x_minus_y) -> torch.Tensor:
        return -torch.sum(p_x_minus_y * torch.log2_(p_x_minus_y + sys.float_info.epsilon), dim=1)

    def maximal_correlation_coefficient(self, x_normed, px, py) -> torch.Tensor:
        """Maximal Correlation Coefficient: ``sqrt`` of the second-largest
        eigenvalue of ``q = diag(1/px) @ x_normed @ diag(1/py) @ x_normed^T``, where
        ``px[i] = sum_j p(i, j)`` is the row marginal and ``py[j] = sum_i p(i, j)`` the
        column marginal (PyRadiomics' definition).

        With the marginals the right way round every entry of ``G`` below is at most 1
        (``p(i, j) <= px[i]`` and ``p(i, j) <= py[j]``), so ``S`` is bounded and the
        iteration cannot overflow. Before this was corrected the marginals were
        transposed, ``G`` reached ~1e12 on sparse asymmetric chest X-ray GLCMs, the
        batched QR overflowed float32, and whole saliency maps came out NaN.

        ``q`` is not symmetric, but it is *similar* to the symmetric PSD matrix
        ``S = G @ G^T`` with ``G = x_normed / (sqrt(px) * sqrt(py))`` (because
        ``q = D1 (x_normed D2 x_normed^T)`` with positive diagonal ``D1`` factors
        out as ``D1^{1/2} S D1^{-1/2}``), so it has the *same*, real, non-negative
        eigenvalues. Instead of a full non-symmetric ``eigvals`` — whose forward is
        O(n^3) and whose backward, evaluated at every Integrated Gradients step,
        was the dominant cost of this layer — we recover only the leading
        eigenvectors of ``S`` with orthogonal (block power) iteration plus a
        Rayleigh-Ritz extraction:

          * a block of ``mcc_subspace_block`` vectors is iterated together and
            QR-reorthonormalised each step, converging to the top invariant
            subspace; a small ``block x block`` Rayleigh-Ritz solve then rotates
            that subspace onto its eigenvectors and reads off the 2nd. All of this
            runs under ``no_grad`` — the vectors only need to be accurate, not
            differentiable — and Rayleigh-Ritz makes it converge in ~20 iterations
            instead of the hundreds raw per-vector iteration would need;
          * the second eigenvalue is then returned as the Rayleigh quotient
            ``u2^T S u2 = ||G^T u2||^2`` of the *detached* 2nd eigenvector, whose
            gradient ``dλ = u2^T dS u2`` is exact at an eigenvector and flows back
            through nothing more expensive than a single matmul.

        The small symmetric solve is hardened (symmetrised + ``nan_to_num``) and, if
        it still fails to converge on a degenerate spectrum (empty matrices,
        repeated eigenvalues), falls back to the raw sorted 2nd subspace vector — so
        this never raises the LAPACK errors a bare ``eigh`` throws. The fallback is
        applied per row: a batch-wide fallback would make one example's value depend
        on which other examples share its batch. Numerically equivalent to
        ``sort(eigvals(q).real)[-2]``.
        """
        eps = sys.float_info.epsilon
        g = x_normed / (torch.sqrt(px.unsqueeze(2) + eps) * torch.sqrt(py.unsqueeze(1) + eps))
        batch, n, _ = g.shape
        block = max(2, min(self.mcc_subspace_block, n))
        gt = g.transpose(1, 2)

        def apply_s(mat):
            # S @ mat = G @ (G^T @ mat), never forming the n*n matrix S.
            return torch.bmm(g, torch.bmm(gt, mat))

        with torch.no_grad():
            # Deterministic, batch-position-independent init so attributions stay
            # reproducible (relativeInputStability relies on it).
            generator = torch.Generator(device=g.device).manual_seed(0)
            v = torch.randn(1, n, block, generator=generator, device=g.device, dtype=g.dtype)
            v = v.expand(batch, -1, -1).contiguous()
            v, _ = torch.linalg.qr(v)
            for _ in range(self.mcc_power_iters):
                v, _ = torch.linalg.qr(apply_s(v))
            # Rayleigh-Ritz: eigenpairs of the small projection T = V^T S V =
            # (G^T V)^T (G^T V). Its eigenvalues are the top Ritz values (ascending),
            # so the second-largest Ritz vector, lifted back by V, is the 2nd
            # eigenvector of S. Symmetrise + sanitise T so the tiny eigh is stable.
            w = torch.bmm(gt, v)
            t = torch.bmm(w.transpose(1, 2), w)
            t = torch.nan_to_num(0.5 * (t + t.transpose(1, 2)))
            # Orthogonal iteration already sorts columns by eigenvalue; column 1 is a
            # (less tightly converged) second eigenvector, used wherever the Ritz
            # solve fails or yields non-finite vectors -- row by row, never batch-wide.
            fallback = v[:, :, 1:2]
            try:
                _, ritz_vectors = torch.linalg.eigh(t)
                u2 = torch.bmm(v, ritz_vectors[:, :, -2:-1])
            except RuntimeError:
                u2 = torch.cat([self._row_ritz_vector(v[r:r + 1], t[r:r + 1], fallback[r:r + 1])
                                for r in range(batch)])
            row_ok = torch.isfinite(u2).all(dim=1, keepdim=True)
            u2 = torch.where(row_ok, u2, fallback)

        gu = torch.bmm(gt, u2)
        # eps floor keeps the sqrt gradient finite where the second eigenvalue is 0
        # (degenerate/empty matrices); there the upstream gradient is 0, so the
        # feature and its gradient both stay 0 instead of becoming inf/NaN.
        second_largest = torch.sum(gu * gu, dim=(1, 2))
        return torch.sqrt(second_largest.clamp_min(0) + eps)

    @staticmethod
    def _row_ritz_vector(v, t, fallback):
        try:
            _, ritz_vectors = torch.linalg.eigh(t)
            return torch.bmm(v, ritz_vectors[:, :, -2:-1])
        except RuntimeError:
            return fallback

    def forward(self, inp):
        if inp.dim() == 4:
            inp = inp[:, 0]
        if inp.dim() != 3:
            inp = inp.unsqueeze(0)
        x = inp.to(self.dummy_param.device)
        x_sum = torch.sum(x, dim=(1, 2))
        x_sum[x_sum == 0] = 1
        x_normed = x / x_sum.reshape(-1, 1, 1)
        inx_x = (torch.arange(x.shape[1]) + 1).to(self.dummy_param.device)
        inx_y = (torch.arange(x.shape[2]) + 1).to(self.dummy_param.device)
        i = (torch.arange(x.shape[1]) + 1).repeat(x.shape[2], 1).transpose(1, 0).to(self.dummy_param.device)
        j = (torch.arange(x.shape[2]) + 1).repeat(x.shape[1], 1).to(self.dummy_param.device)
        # Marginals as PyRadiomics defines them: px is indexed by the row grey level i
        # (summing over j, dim=2), py by the column grey level j (summing over i,
        # dim=1). These were transposed until FEATURE_VERSION 2; this repo's GLCMs are
        # asymmetric, so the swap changed Correlation, IMC1, MCC and SumSquares (the
        # cluster features only use mu_x + mu_y and were unaffected).
        px = torch.sum(x_normed, dim=2)
        py = torch.sum(x_normed, dim=1)
        mu_x = torch.sum(px * inx_x.reshape(1, -1), dim=1)
        mu_y = torch.sum(py * inx_y.reshape(1, -1), dim=1)
        mu_x_matrix = mu_x.reshape(-1, 1, 1)
        mu_y_matrix = mu_y.reshape(-1, 1, 1)
        # Every property is computed on the normalised matrix p(i, j). The incoming
        # matrices are raw co-occurrence counts, so ClusterTendency, Contrast,
        # JointAverage and MaximumProbability -- previously read off the counts --
        # scaled with the number of pixel pairs instead of describing the texture.
        cluster_prominence = torch.sum(((i + j - mu_x_matrix - mu_y_matrix) ** 4) * x_normed, dim=(1, 2))
        cluster_shade = torch.sum(((i + j - mu_x_matrix - mu_y_matrix) ** 3) * x_normed, dim=(1, 2))
        cluster_tendency = torch.sum(((i + j - mu_x_matrix - mu_y_matrix) ** 2) * x_normed, dim=(1, 2))
        autocorr = torch.sum(i * j * x_normed, dim=(1, 2))
        contrast = torch.sum(((i - j) ** 2) * x_normed, dim=(1, 2))
        joint_avg = torch.sum(i * x_normed, dim=(1, 2))
        flat_x_normed = x_normed.reshape(x.shape[0], -1)
        diff_indices = torch.abs(i - j).reshape(-1).long()
        valid_diff = diff_indices < self.difference_index.numel()
        p_x_minus_y = torch.zeros(
            (x.shape[0], self.difference_index.numel()),
            dtype=x_normed.dtype,
            device=x_normed.device)
        if valid_diff.any():
            p_x_minus_y.scatter_add_(
                1,
                diff_indices[valid_diff].unsqueeze(0).expand(x.shape[0], -1),
                flat_x_normed[:, valid_diff])
        difference_average = self.get_difference_average(p_x_minus_y)
        difference_entropy = self.get_difference_entropy(p_x_minus_y)
        difference_variance = self.get_difference_variance(difference_average, p_x_minus_y)
        # Replacing a zero denominator in place after a ``** 0.5`` leaves the pow's
        # infinite derivative at 0 in the graph (0 * inf = NaN in backward), so the
        # degenerate case is selected with ``where`` on a clamped product instead.
        variance_product = (torch.sum(x_normed * (i - mu_x_matrix) ** 2, dim=(1, 2))
                            * torch.sum(x_normed * (j - mu_y_matrix) ** 2, dim=(1, 2)))
        degenerate = variance_product <= 0
        correlation_denom = torch.where(
            degenerate, torch.ones_like(variance_product),
            torch.sqrt(variance_product.clamp_min(sys.float_info.epsilon)))
        correlation = (torch.sum(x_normed * (i - mu_x_matrix) * (j - mu_y_matrix), dim=(1, 2))) / correlation_denom
        joint_energy = torch.sum(x_normed ** 2, dim=(1, 2))
        joint_entropy = -torch.sum(x_normed * torch.log2_(x_normed + sys.float_info.epsilon), dim=(1, 2))
        hx = -torch.sum(px * torch.log2_(px + sys.float_info.epsilon), dim=1)
        hy = -torch.sum(py * torch.log2_(py + sys.float_info.epsilon), dim=1)
        hxy = -torch.sum(x_normed *torch.log2_(x_normed + sys.float_info.epsilon), dim=(1, 2))
        margin_probs_cartesian_prod = px.unsqueeze(2) * py.unsqueeze(1)
        hxy1 = - torch.sum(x_normed * torch.log2_(margin_probs_cartesian_prod + sys.float_info.epsilon), dim=(1, 2))
        hxy2 = - torch.sum(margin_probs_cartesian_prod * torch.log2_(margin_probs_cartesian_prod + sys.float_info.epsilon), dim=(1, 2))
        imc1_denom = torch.max(hx, hy)
        imc1_denom = torch.where(imc1_denom > 0, imc1_denom, torch.ones_like(imc1_denom))
        imc1 = (hxy - hxy1) / imc1_denom
        # HXY2 >= HXY in exact arithmetic; rounding can make the radicand slightly
        # negative, which a bare sqrt turns into NaN. PyRadiomics returns 0 there.
        imc2 = torch.sqrt((1 - torch.exp(-2 * (hxy2 - hxy))).clamp_min(0) + sys.float_info.epsilon)
        k_indexes = self.difference_index.to(x_normed.dtype)
        idm = torch.sum(p_x_minus_y / (1 + k_indexes ** 2), dim=1)
        # Maximal Correlation Coefficient: sqrt of the second-largest eigenvalue of
        # Q = diag(1/px) @ x_normed @ diag(1/py) @ x_normed^T. Recovered via matvec-only
        # block power iteration on the symmetric matrix similar to Q (see the method),
        # replacing the full non-symmetric eigvals whose backward dominated this layer.
        maximal_correlation_coefficient = self.maximal_correlation_coefficient(x_normed, px, py)
        idmn = torch.sum(p_x_minus_y / (1 + ((k_indexes ** 2) / (self.gray_levels ** 2))), dim=1)
        id = torch.sum(p_x_minus_y / (1 + k_indexes), dim=1)
        # PyRadiomics: Idn normalises the difference by Ng (previously a hard-coded 9),
        # and InverseVariance sums p_{x-y}(k) / k^2 over k >= 1 (previously / (1 + k)^2
        # over every k, a different quantity).
        idn = torch.sum(p_x_minus_y / (1 + (k_indexes / self.gray_levels)), dim=1)
        inverse_variance = torch.sum(p_x_minus_y[:, 1:] / k_indexes[1:] ** 2, dim=1)
        maximum_probability = torch.max(x_normed.reshape(x.shape[0], -1), dim=1).values
        sum_indices = (i + j).reshape(-1).long()
        valid_sum = (sum_indices >= 2) & (sum_indices < (self.gray_levels * 2))
        p_x_plus_y = torch.zeros(
            (x.shape[0], self.sum_index.numel()),
            dtype=x_normed.dtype,
            device=x_normed.device)
        if valid_sum.any():
            p_x_plus_y.scatter_add_(
                1,
                (sum_indices[valid_sum] - 2).unsqueeze(0).expand(x.shape[0], -1),
                flat_x_normed[:, valid_sum])
        k_plus_index = self.sum_index.to(x_normed.dtype)
        sum_average = torch.sum(p_x_plus_y * k_plus_index, dim=1)
        sum_entropy = -torch.sum(p_x_plus_y * torch.log2(p_x_plus_y + sys.float_info.epsilon), dim=1)
        s_of_squares = torch.sum(x_normed * ((i - mu_x_matrix) ** 2), dim=(1, 2))
        # Stack along dim=1: concatenating the 24 (B,) vectors and reshaping to
        # (-1, 24) -- as this did until FEATURE_VERSION 2 -- is only correct for B=1;
        # for a batch it interleaves different examples' features into each row. Feature
        # extraction runs one image at a time and was unaffected, but every batched
        # Integrated Gradients call scrambled the GLCM features across its steps.
        ft = torch.stack([
            autocorr,
            cluster_prominence,
            cluster_shade,
            cluster_tendency,
            contrast,
            joint_avg,
            correlation,
            difference_average, #7
            difference_entropy,
            difference_variance,
            joint_energy,
            joint_entropy,
            imc1, #12
            imc2,
            idm,
            maximal_correlation_coefficient,
            idmn,
            id,
            idn,
            inverse_variance, #18
            maximum_probability,
            sum_average,
            sum_entropy,
            s_of_squares,
        ], dim=1)
        return ft