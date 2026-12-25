import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """Channel-wise 2D LayerNorm implemented via fused F.layer_norm."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2)


class SimpleGate(nn.Module):
    """Activation-free multiplicative gating from NAFNet (Chen et al., ECCV 2022)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """Nonlinear Activation Free Block (Chen et al., ECCV 2022)."""

    def __init__(
        self,
        c: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_out_rate: float = 0.0,
    ):
        super().__init__()
        dw_channel = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1, padding=0, stride=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channel,
            dw_channel,
            kernel_size=3,
            padding=1,
            stride=1,
            groups=dw_channel,
            bias=True,
        )
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1, padding=0, stride=1, bias=True)

        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1, padding=0, stride=1, bias=True),
        )
        self.sg = SimpleGate()

        ffn_channel = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1, padding=0, stride=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1, padding=0, stride=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        x = x * self.sca(x)
        x = self.conv3(x)
        x = self.dropout1(x)
        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)
        return y + x * self.gamma


class HaarDWT(nn.Module):
    """Parameter-free orthonormal 2D Haar Discrete Wavelet Transform."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        self.register_buffer("filters", torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1))

    def forward(self, x: torch.Tensor):
        B, C, H, W = x.shape
        pad_h = H % 2
        pad_w = W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        w = self.filters.to(dtype=x.dtype, device=x.device).repeat(C, 1, 1, 1)
        out = F.conv2d(x, w, stride=2, groups=C)
        out = out.view(B, C, 4, out.shape[2], out.shape[3])
        ll = out[:, :, 0]
        hf = out[:, :, 1:].reshape(B, 3 * C, out.shape[3], out.shape[4])
        return ll, hf


class HaarIDWT(nn.Module):
    """Exact inverse 2D Haar DWT via transposed grouped convolution."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        self.register_buffer("filters", torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1))

    def forward(self, ll: torch.Tensor, hf: torch.Tensor, target_hw):
        B, C, h, w = ll.shape
        hf_split = hf.view(B, C, 3, h, w)
        all_sub = torch.cat([ll.unsqueeze(2), hf_split], dim=2).reshape(B, 4 * C, h, w)
        filt = self.filters.to(dtype=ll.dtype, device=ll.device).repeat(C, 1, 1, 1)
        out = F.conv_transpose2d(all_sub, filt, stride=2, groups=C)
        return out[:, :, : target_hw[0], : target_hw[1]]


class OrthogonalBasisBank(nn.Module):
    """
    Continuous orthogonality-regularized degradation basis bank.
    Performs spatially-varying soft retrieval over learnable key-value atoms
    without task-specific partitioning.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_atoms: int = 32,
        key_dim: int = 64,
        topk: int = 32,
        max_scale: float = 15.0,
    ):
        super().__init__()
        self.num_atoms = num_atoms
        self.key_dim = key_dim
        self.topk = min(topk, num_atoms)
        self.max_scale = float(max_scale)

        self.query_proj = nn.Sequential(
            nn.Conv2d(in_dim, key_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(key_dim, key_dim, kernel_size=1, bias=True),
        )
        self.keys = nn.Parameter(torch.empty(num_atoms, key_dim))
        self.values = nn.Parameter(torch.empty(num_atoms, out_dim))
        nn.init.orthogonal_(self.keys)
        nn.init.orthogonal_(self.values)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))

    def forward(self, feat: torch.Tensor, return_weights: bool = False):
        B, _, h, w = feat.shape
        q = self.query_proj(feat)
        device_type = "cuda" if feat.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            q_flat = F.normalize(q.flatten(2).transpose(1, 2).float(), dim=-1)
            k_norm = F.normalize(self.keys.float(), dim=-1)

            scale = self.log_scale.float().clamp(max=math.log(self.max_scale)).exp()
            logits = torch.matmul(q_flat, k_norm.t()) * scale

            if self.topk < self.num_atoms:
                top_vals, top_idx = torch.topk(logits, self.topk, dim=-1)
                top_w = F.softmax(top_vals, dim=-1)
                weights = torch.zeros_like(logits, dtype=top_w.dtype).scatter_(-1, top_idx, top_w)
            else:
                weights = F.softmax(logits, dim=-1)

            out = torch.matmul(weights, self.values.float())
        out = out.transpose(1, 2).reshape(B, -1, h, w).to(feat.dtype)
        if return_weights:
            return out, weights.mean(dim=1)
        return out

    def ortho_loss(self) -> torch.Tensor:
        k = F.normalize(self.keys.float(), dim=-1)
        v = F.normalize(self.values.float(), dim=-1)
        eye = torch.eye(self.num_atoms, device=k.device, dtype=torch.float32)
        lk = ((torch.matmul(k, k.t()) - eye) ** 2).mean()
        lv = ((torch.matmul(v, v.t()) - eye) ** 2).mean()
        return lk + lv


class FrequencySpatialODB(nn.Module):
    """
    Frequency-Spatial Orthogonal Degradation Bank (FS-ODB).
    Decouples low-frequency and high-frequency degradation subspaces via a
    parameter-free 2D Haar DWT and reconstructs continuous priors via IDWT.
    """

    def __init__(
        self,
        chan: int = 512,
        num_atoms: int = 32,
        key_dim: int = 64,
        topk: int = 32,
        use_freq_split: bool = True,
        max_scale: float = 15.0,
    ):
        super().__init__()
        self.use_freq_split = use_freq_split
        if use_freq_split:
            self.dwt = HaarDWT()
            self.idwt = HaarIDWT()
            self.low_bank = OrthogonalBasisBank(
                chan, chan, num_atoms=num_atoms, key_dim=key_dim, topk=topk, max_scale=max_scale
            )
            self.high_bank = OrthogonalBasisBank(
                chan * 3, chan * 3, num_atoms=num_atoms, key_dim=key_dim, topk=topk, max_scale=max_scale
            )
            self.out_refine = nn.Conv2d(chan, chan, kernel_size=1)
        else:
            self.global_bank = OrthogonalBasisBank(
                chan, chan, num_atoms=num_atoms * 2, key_dim=key_dim, topk=topk * 2, max_scale=max_scale
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_freq_split:
            return self.global_bank(x)
        H, W = x.shape[-2], x.shape[-1]
        ll, hf = self.dwt(x)
        p_ll = self.low_bank(ll)
        p_hf = self.high_bank(hf)
        prior = self.idwt(p_ll, p_hf, (H, W))
        return self.out_refine(prior)

    def ortho_loss(self) -> torch.Tensor:
        if not self.use_freq_split:
            return self.global_bank.ortho_loss()
        return 0.5 * (self.low_bank.ortho_loss() + self.high_bank.ortho_loss())


class LightResidualEncoder(nn.Module):
    """
    Lightweight residual degradation encoder active during both training and inference.
    Encodes [sg(I_coarse), R_tilde] to bottleneck resolution (H/16, W/16).
    """

    def __init__(self, in_ch: int = 6, base_ch: int = 24, out_ch: int = 512):
        super().__init__()
        self.intro = nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1)
        dims = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]
        blk_nums = [1, 1, 1, 2]
        self.stages = nn.ModuleList()
        self.downs = nn.ModuleList()
        for d, n in zip(dims, blk_nums):
            self.stages.append(nn.Sequential(*[NAFBlock(d) for _ in range(n)]))
            self.downs.append(nn.Conv2d(d, d * 2, kernel_size=2, stride=2))
        self.proj = nn.Sequential(
            NAFBlock(dims[-1] * 2),
            nn.Conv2d(dims[-1] * 2, out_ch, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.intro(x)
        for stage, down in zip(self.stages, self.downs):
            x = stage(x)
            x = down(x)
        return self.proj(x)


class SALRModulator(nn.Module):
    """
    Spatially-Adaptive Low-Rank Modulation (SALR-Mod).
    Conditions each decoder stage on the calibrated prior via pixel-wise spatial
    gating and instance-conditioned low-rank channel mixing.
    """

    def __init__(self, feat_ch: int, prior_ch: int, rank: int = 8):
        super().__init__()
        self.rank = rank
        self.prior_align = nn.Conv2d(prior_ch, feat_ch, kernel_size=1)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(feat_ch * 2, feat_ch // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(feat_ch // 2, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.gen_v = nn.Linear(feat_ch, feat_ch * rank)
        self.gen_u = nn.Linear(feat_ch, feat_ch * rank)
        self.gamma = nn.Parameter(torch.zeros(1, feat_ch, 1, 1))
        self.norm = LayerNorm2d(feat_ch)

    def forward(self, feat: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        B, C, H, W = feat.shape
        p = F.interpolate(prior, size=(H, W), mode="bilinear", align_corners=False)
        p = self.prior_align(p)

        s_gate = self.spatial_gate(torch.cat([feat, p], dim=1))

        p_vec = p.mean(dim=(-2, -1))
        V = self.gen_v(p_vec).view(B, self.rank, C) / math.sqrt(C)
        U = self.gen_u(p_vec).view(B, C, self.rank) / math.sqrt(self.rank)

        x_flat = self.norm(feat).flatten(2)
        h = F.gelu(torch.bmm(V, x_flat))
        mod = torch.bmm(U, h).view(B, C, H, W)

        return feat + self.gamma * (s_gate * (mod + p))


class FSBRNet(nn.Module):
    """
    FSBRNet: Frequency-Spatial Basis Retrieval with Closed-Loop Self-Calibration
    for All-in-One Blind Image Restoration.

    Default configuration matches the unified 19.82M / 21.79 GMACs (at 256x256)
    architecture evaluated across 3-degradation and 5-degradation benchmarks.
    """

    def __init__(
        self,
        img_channel: int = 3,
        width: int = 32,
        middle_blk_num: int = 1,
        enc_blk_nums=(2, 2, 4, 18),
        dec_blk_nums=(2, 2, 2, 2),
        num_atoms: int = 32,
        key_dim: int = 64,
        topk: int = 32,
        rank: int = 8,
        use_fsodb: bool = True,
        use_rbsc: bool = True,
        use_salr: bool = True,
        norm_res: bool = True,
        max_scale: float = 15.0,
    ):
        super().__init__()
        self.use_fsodb = use_fsodb
        self.use_rbsc = use_rbsc
        self.use_salr = use_salr
        self.norm_res = norm_res
        self.padder_size = 2 ** len(enc_blk_nums)

        # 1. Four-stage NAFNet Encoder
        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1)
        self.encoders = nn.ModuleList()
        self.downs = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, chan * 2, kernel_size=2, stride=2))
            chan *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        bot_ch = chan

        # 2. FS-ODB: Frequency-Spatial Orthogonal Degradation Bank
        self.fs_odb = FrequencySpatialODB(
            chan=bot_ch,
            num_atoms=num_atoms,
            key_dim=key_dim,
            topk=topk,
            use_freq_split=use_fsodb,
            max_scale=max_scale,
        )

        # Gated bottleneck fusion
        self.bot_fuse = nn.Sequential(
            nn.Conv2d(bot_ch * 2, bot_ch, kernel_size=1),
            nn.Sigmoid(),
        )

        # 3. RBSC: Residual-Bootstrapped Self-Calibration
        if self.use_rbsc:
            self.coarse_up = nn.Sequential(
                nn.Conv2d(bot_ch, width * 4, kernel_size=1),
                nn.GELU(),
                nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
                nn.Conv2d(width * 4, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            )
            self.coarse_head = nn.Sequential(
                nn.Conv2d(width * 2, width, kernel_size=3, padding=1),
                nn.GELU(),
                nn.Conv2d(width, img_channel, kernel_size=3, padding=1),
            )
            self.res_encoder = LightResidualEncoder(in_ch=img_channel * 2, base_ch=24, out_ch=bot_ch)
            self.cal_gate = nn.Sequential(
                nn.Conv2d(bot_ch * 2, bot_ch // 4, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(bot_ch // 4, bot_ch, kernel_size=1),
                nn.Sigmoid(),
            )

        # 4. Multi-scale Decoder with SALR-Mod
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        self.salr_mods = nn.ModuleList() if self.use_salr else None
        dec_ch = bot_ch
        for num in dec_blk_nums:
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(dec_ch, dec_ch * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            dec_ch //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(dec_ch) for _ in range(num)]))
            if self.use_salr:
                self.salr_mods.append(SALRModulator(feat_ch=dec_ch, prior_ch=bot_ch, rank=rank))

        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1)

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        if mod_pad_h > 0 or mod_pad_w > 0:
            x = F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")
        return x

    def _normalize_residual(self, res_map: torch.Tensor) -> torch.Tensor:
        if not self.norm_res:
            return res_map
        rms = res_map.float().pow(2).mean(dim=(1, 2, 3), keepdim=True).add(1e-4).sqrt().to(res_map.dtype)
        return (res_map / rms).clamp(-4.0, 4.0)

    def forward(self, inp: torch.Tensor, clean: torch.Tensor = None, return_aux: bool = False):
        _, _, H, W = inp.shape
        x_in = self.check_image_size(inp)

        # Encode
        x = self.intro(x_in)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)
        x_bot = self.middle_blks(x)

        # Pass-1 blind prior retrieval
        prior_init = self.fs_odb(x_bot)

        # Pass-2 closed-loop self-calibration (RBSC)
        coarse_img = None
        res_distill_loss = x_bot.new_tensor(0.0)
        if self.use_rbsc:
            c_feat = self.coarse_up(x_bot + prior_init)
            coarse_full = (x_in + self.coarse_head(torch.cat([c_feat, encs[0]], dim=1))).clamp(0.0, 1.0)
            coarse_img = coarse_full[:, :, :H, :W]

            res_in = self._normalize_residual(x_in - coarse_full.detach())
            q_res = self.res_encoder(torch.cat([coarse_full.detach(), res_in], dim=1))
            prior_cal = self.fs_odb(q_res)

            alpha = self.cal_gate(torch.cat([prior_init, prior_cal], dim=1))
            prior = prior_init * (1.0 - alpha) + prior_cal * alpha

            # Label-free target-conditioned residual distillation (training only)
            if self.training and clean is not None:
                clean_pad = self.check_image_size(clean)
                gt_res_in = self._normalize_residual(x_in - clean_pad)
                with torch.no_grad():
                    q_gt = self.res_encoder(torch.cat([clean_pad, gt_res_in], dim=1))
                q_res_n = F.normalize(q_res.float().flatten(1), dim=-1)
                q_gt_n = F.normalize(q_gt.float().flatten(1), dim=-1)
                res_distill_loss = (1.0 - (q_res_n * q_gt_n).sum(dim=-1)).mean()
        else:
            prior = prior_init

        # Bottleneck fusion
        gate = self.bot_fuse(torch.cat([x_bot, prior], dim=1))
        feat = x_bot * (1.0 - gate) + prior * gate

        # Multi-scale modulated decoding
        for idx, (up, decoder, enc_skip) in enumerate(zip(self.ups, self.decoders, encs[::-1])):
            feat = up(feat) + enc_skip
            if self.use_salr:
                feat = self.salr_mods[idx](feat, prior)
            feat = decoder(feat)

        out = (self.ending(feat) + x_in)[:, :, :H, :W]

        if return_aux:
            return {
                "restored": out,
                "coarse": coarse_img,
                "ortho_loss": self.fs_odb.ortho_loss(),
                "res_distill_loss": res_distill_loss,
            }
        return out
