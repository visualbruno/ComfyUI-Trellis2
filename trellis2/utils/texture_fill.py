import torch
import torch.nn.functional as F


# Pull-push gutter fill from Sprint3D (https://github.com/AlayaLab/sprint3d, src/sprint3d/mesh/bake.py),
# Apache License 2.0. Texels outside mask get the mip-averaged value of their neighbourhood, valid texels
# are unchanged. Runs on the GPU in a fraction of a second where cv2.inpaint takes ~20 s at 4096^2.
def pullpush_fill(attrs, mask):
    x = (attrs * mask[..., None]).permute(2, 0, 1).unsqueeze(0)
    w = mask[None, None].to(attrs.dtype)
    levels = [(x, w)]
    while levels[-1][0].shape[-1] > 1:
        x_prev, w_prev = levels[-1]
        levels.append((F.avg_pool2d(x_prev, 2), F.avg_pool2d(w_prev, 2)))
    x_c, w_c = levels[-1]
    filled = x_c / w_c.clamp_min(1e-8)
    for x_l, w_l in reversed(levels[:-1]):
        up = F.interpolate(filled, size=x_l.shape[-2:], mode="bilinear", align_corners=False)
        filled = torch.where(w_l > 0, x_l / w_l.clamp_min(1e-8), up)
    return torch.where(mask[..., None], attrs, filled[0].permute(1, 2, 0))
