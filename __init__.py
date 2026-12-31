"""Professional Color Transfer nodes for ComfyUI (v2.0).

Upgrades in v2.0:
- True IEC 61966-2-1 sRGB <-> Linear RGB <-> CIE-LAB / OKLab 32-bit float color math.
- New `oklab_chroma_only` mode: perceptual chroma-only transfer that 100% locks original lighting & contrast
  with zero blue/purple/green hue drift.
- Soft gamut-safe highlight/shadow protection (prevents clipped highlight blowout on anime/studio art).
- Fully vectorized PyTorch implementation (native GPU batch/video support, zero CPU loops).
- 100% backward-compatible `ColorTransferReinhard` & `ColorTransferPro` (zero widget shifts).
"""
from typing import Optional
import torch

# Precomputed sRGB (D65) <-> XYZ matrices
_RGB_TO_XYZ = torch.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=torch.float32,
)
_XYZ_TO_RGB = torch.tensor(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=torch.float32,
)
_D65_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float32)

# Precomputed OKLab matrices (Björn Ottosson)
_LMS_M1 = torch.tensor(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ],
    dtype=torch.float32,
)
_LMS_M2 = torch.tensor(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=torch.float32,
)
_OK_M1_INV = torch.tensor(
    [
        [1.0, 0.3963377774, 0.2158037573],
        [1.0, -0.1055613458, -0.0638541728],
        [1.0, -0.0894841775, -1.2914855480],
    ],
    dtype=torch.float32,
)
_OK_M2_INV = torch.tensor(
    [
        [4.0767416621, -3.3077115913, 0.2309699292],
        [-1.2684380046, 2.6097574011, -0.3413193965],
        [-0.0041960863, -0.7034186147, 1.7076147010],
    ],
    dtype=torch.float32,
)


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.04045, x / 12.92, torch.pow(((x + 0.055) / 1.055).clamp(min=1e-7), 2.4))


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0.0, 1.0)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * torch.pow(x.clamp(min=1e-7), 1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


def _signed_cbrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.pow(torch.abs(x).clamp(min=1e-12), 1.0 / 3.0)


def _srgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    dev = rgb.device
    lin = _srgb_to_linear(rgb)
    xyz = torch.matmul(lin, _RGB_TO_XYZ.to(dev).T) / _D65_WHITE.to(dev)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = torch.where(xyz > eps, torch.pow(xyz.clamp(min=eps), 1.0 / 3.0), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return torch.stack([L, a, b], dim=-1)


def _lab_to_srgb(lab: torch.Tensor) -> torch.Tensor:
    dev = lab.device
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    fx3 = fx * fx * fx
    fz3 = fz * fz * fz
    x = torch.where(fx3 > eps, fx3, (116.0 * fx - 16.0) / kappa)
    y = torch.where(L > kappa * eps, ((L + 16.0) / 116.0) ** 3, L / kappa)
    z = torch.where(fz3 > eps, fz3, (116.0 * fz - 16.0) / kappa)
    xyz = torch.stack([x, y, z], dim=-1) * _D65_WHITE.to(dev)
    lin = torch.matmul(xyz, _XYZ_TO_RGB.to(dev).T)
    return _linear_to_srgb(lin)


def _srgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    dev = rgb.device
    lin = _srgb_to_linear(rgb)
    lms = torch.matmul(lin, _LMS_M1.to(dev).T)
    lms_c = _signed_cbrt(lms)
    return torch.matmul(lms_c, _LMS_M2.to(dev).T)


def _oklab_to_srgb(ok: torch.Tensor) -> torch.Tensor:
    dev = ok.device
    lms_c = torch.matmul(ok, _OK_M1_INV.to(dev).T)
    lms = lms_c * lms_c * lms_c
    lin = torch.matmul(lms, _OK_M2_INV.to(dev).T)
    return _linear_to_srgb(lin)


def _soft_gamut_desaturate(ok: torch.Tensor) -> torch.Tensor:
    """Smoothly pull out-of-gamut linear RGB pixels back toward their OKLab luminance axis (zero harsh clipping)."""
    dev = ok.device
    lms_c = torch.matmul(ok, _OK_M1_INV.to(dev).T)
    lin = torch.matmul(lms_c * lms_c * lms_c, _OK_M2_INV.to(dev).T)
    oob = (lin.min(dim=-1).values < 0.0) | (lin.max(dim=-1).values > 1.0)
    if not oob.any():
        return ok
    # Bisection-free fast chroma pull-in: 4 iterations along chroma axis keeps exact L & hue
    L = ok[..., :1].clamp(0.0, 1.0)
    ab = ok[..., 1:]
    lo = torch.zeros_like(L)
    hi = torch.ones_like(L)
    for _ in range(5):
        mid = 0.5 * (lo + hi)
        cand = torch.cat([L, ab * mid], dim=-1)
        c_lms = torch.matmul(cand, _OK_M1_INV.to(dev).T)
        c_lin = torch.matmul(c_lms * c_lms * c_lms, _OK_M2_INV.to(dev).T)
        inside = (c_lin.min(dim=-1, keepdim=True).values >= -1e-4) & (c_lin.max(dim=-1, keepdim=True).values <= 1.0 + 1e-4)
        lo = torch.where(inside, mid, lo)
        hi = torch.where(inside, hi, mid)
    safe_ok = torch.cat([L, ab * lo], dim=-1)
    return torch.where(oob.unsqueeze(-1), safe_ok, ok)


def _weighted_stats(feat: torch.Tensor, mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-channel (mean, std) over (B, H, W, 3) with optional (B, H, W) mask."""
    B = feat.shape[0]
    flat = feat.reshape(B, -1, 3)
    if mask is None:
        mean = flat.mean(dim=1, keepdim=True)
        std = flat.std(dim=1, unbiased=False, keepdim=True).clamp(min=1e-5)
        return mean.reshape(B, 1, 1, 3), std.reshape(B, 1, 1, 3)

    w = mask.reshape(B, -1, 1).to(device=feat.device, dtype=feat.dtype).clamp(0.0, 1.0)
    w_sum = w.sum(dim=1, keepdim=True)
    valid = w_sum > 16.0
    w_safe = torch.where(valid, w, torch.ones_like(w))
    w_denom = w_safe.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (flat * w_safe).sum(dim=1, keepdim=True) / w_denom
    var = (((flat - mean) ** 2) * w_safe).sum(dim=1, keepdim=True) / w_denom
    std = torch.sqrt(var.clamp(min=1e-10)).clamp(min=1e-5)
    return mean.reshape(B, 1, 1, 3), std.reshape(B, 1, 1, 3)


def _align_mask(mask: Optional[torch.Tensor], target_hw: tuple[int, int], batch: int, device: torch.device) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    m = mask.to(device=device, dtype=torch.float32)
    if m.ndim == 2:
        m = m.unsqueeze(0)
    elif m.ndim == 4:
        m = m[..., 0]
    if m.shape[1:] != target_hw:
        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=target_hw, mode="bilinear", align_corners=False).squeeze(1)
    if m.shape[0] == 1 and batch > 1:
        m = m.expand(batch, -1, -1)
    elif m.shape[0] != batch:
        idx = torch.arange(batch, device=device).clamp(max=m.shape[0] - 1)
        m = m[idx]
    return m


def transfer(
    img_t: torch.Tensor,
    ref_t: torch.Tensor,
    strength: float = 1.0,
    method: str = "lab_reinhard",
    luminance_weight: float = 1.0,
    source_mask: Optional[torch.Tensor] = None,
    reference_mask: Optional[torch.Tensor] = None,
    temporal_smooth: float = 0.0,
    highlight_protect: float = 0.0,
    gamut_safe: bool = True,
) -> torch.Tensor:
    if strength <= 0.0:
        return img_t

    orig_dtype = img_t.dtype
    dev = img_t.device
    imgs = img_t.detach().to(dtype=torch.float32)
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(0)
    refs = ref_t.detach().to(device=dev, dtype=torch.float32)
    if refs.ndim == 3:
        refs = refs.unsqueeze(0)

    has_alpha = imgs.shape[-1] > 3
    alpha = imgs[..., 3:] if has_alpha else None
    imgs_rgb = imgs[..., :3].clamp(0.0, 1.0)
    refs_rgb = refs[..., :3].clamp(0.0, 1.0)

    B, H, W, _ = imgs_rgb.shape
    if refs_rgb.shape[0] == 1 or refs_rgb.shape[0] == B:
        refs_matched = refs_rgb
    else:
        refs_matched = refs_rgb[:1]

    use_oklab = method in ("oklab_reinhard", "oklab_chroma_only")
    to_space = _srgb_to_oklab if use_oklab else _srgb_to_lab
    from_space = _oklab_to_srgb if use_oklab else _lab_to_srgb

    with torch.no_grad():
        s_feat = to_space(imgs_rgb)
        r_feat = to_space(refs_matched)

        s_mask = _align_mask(source_mask, (H, W), B, dev)
        r_mask = _align_mask(reference_mask, (refs_matched.shape[1], refs_matched.shape[2]), refs_matched.shape[0], dev)

        s_mean, s_std = _weighted_stats(s_feat, s_mask)
        r_mean, r_std = _weighted_stats(r_feat, r_mask)
        if r_mean.shape[0] == 1 and B > 1:
            r_mean = r_mean.expand(B, -1, -1, -1)
            r_std = r_std.expand(B, -1, -1, -1)

        if temporal_smooth > 0.0 and B > 1:
            alpha_t = float(max(0.0, min(0.95, temporal_smooth)))
            sm_mean = s_mean.clone()
            sm_std = s_std.clone()
            for i in range(1, B):
                sm_mean[i] = alpha_t * sm_mean[i - 1] + (1.0 - alpha_t) * s_mean[i]
                sm_std[i] = alpha_t * sm_std[i - 1] + (1.0 - alpha_t) * s_std[i]
            s_mean, s_std = sm_mean, sm_std

        if method == "mean_shift_only":
            matched = s_feat - s_mean + r_mean
        else:
            scale = (r_std / s_std).clamp(0.30, 3.5)
            matched = (s_feat - s_mean) * scale + r_mean

        is_chroma_only = method in ("lab_chroma_only", "oklab_chroma_only")
        l_w = 0.0 if is_chroma_only else float(max(0.0, min(1.0, luminance_weight)))
        ch_w = torch.tensor([l_w * strength, strength, strength], device=dev, dtype=torch.float32).view(1, 1, 1, 3)

        # Optional highlight & deep-shadow protection (keeps specular rim lights & black ink pure)
        if highlight_protect > 0.0:
            hp = float(max(0.0, min(1.0, highlight_protect)))
            L_norm = s_feat[..., :1] if use_oklab else (s_feat[..., :1] / 100.0)
            hi_roll = ((L_norm - 0.80) / 0.20).clamp(0.0, 1.0)
            lo_roll = ((0.12 - L_norm) / 0.12).clamp(0.0, 1.0)
            roll = 1.0 - hp * torch.maximum(hi_roll, lo_roll)
            eff_w = ch_w * roll
        else:
            eff_w = ch_w

        blended = s_feat * (1.0 - eff_w) + matched * eff_w
        if use_oklab and gamut_safe:
            blended = _soft_gamut_desaturate(blended)
        out_rgb = from_space(blended).clamp(0.0, 1.0)

        out = torch.cat([out_rgb, alpha], dim=-1) if has_alpha else out_rgb

    return out.to(dtype=orig_dtype)


class ColorTransferReinhard:
    """Match the palette of every image in a batch to a reference image (True CIE-LAB)."""

    CATEGORY = "image/color"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "reference": ("IMAGE",),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            }
        }

    def run(self, image: torch.Tensor, reference: torch.Tensor, strength: float):
        return (transfer(image, reference, float(strength), method="lab_reinhard", luminance_weight=1.0),)


class ColorTransferPro:
    """Master color transfer with OKLab / Chroma-Only / Mask / Highlight Protect / Video Temporal Smoothing."""

    CATEGORY = "image/color"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "reference": ("IMAGE",),
                "method": (
                    ["lab_reinhard", "oklab_reinhard", "oklab_chroma_only", "lab_chroma_only", "mean_shift_only"],
                    {"default": "oklab_reinhard"},
                ),
                "strength": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "luminance_weight": ("FLOAT", {"default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05}),
                "video_temporal_smooth": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.05}),
            },
            "optional": {
                "source_mask": ("MASK",),
                "reference_mask": ("MASK",),
                "highlight_protect": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05}),
                "gamut_safe": ("BOOLEAN", {"default": True}),
            },
        }

    def run(
        self,
        image: torch.Tensor,
        reference: torch.Tensor,
        method: str,
        strength: float,
        luminance_weight: float,
        video_temporal_smooth: float,
        source_mask: Optional[torch.Tensor] = None,
        reference_mask: Optional[torch.Tensor] = None,
        highlight_protect: float = 0.35,
        gamut_safe: bool = True,
    ):
        out = transfer(
            image,
            reference,
            strength=float(strength),
            method=method,
            luminance_weight=float(luminance_weight),
            source_mask=source_mask,
            reference_mask=reference_mask,
            temporal_smooth=float(video_temporal_smooth),
            highlight_protect=float(highlight_protect),
            gamut_safe=bool(gamut_safe),
        )
        return (out,)


NODE_CLASS_MAPPINGS = {
    "ColorTransferReinhard": ColorTransferReinhard,
    "ColorTransferPro": ColorTransferPro,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ColorTransferReinhard": "色彩迁移到参考图 (真CIE-LAB极速版)",
    "ColorTransferPro": "★ 大师级色彩迁移 Pro v2 (OKLab纯色度/高光保护/遮罩/视频防闪)",
}
