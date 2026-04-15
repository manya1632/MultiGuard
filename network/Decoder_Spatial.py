from . import *


class SpatialDecoder_F(nn.Module):
    """
    Spatial tamper localization decoder.

    Input  : noised image after a deepfake attack  (B, 3, H, W)
    Output : per-pixel manipulation probability map (B, 1, H, W), sigmoid-activated.
             Values near 1.0  →  pixel was manipulated (deepfaked region)
             Values near 0.0  →  pixel is authentic

    Architecture: lightweight 4-level U-Net (one level shallower than DW_Decoder)
    so it adds minimal parameters while still capturing spatial context.
    """

    def __init__(self, blocks=2, attention=None):
        super(SpatialDecoder_F, self).__init__()

        # ── encoder (down) path ──────────────────────────────────────────────
        self.conv1 = ConvBlock(3,   16,  blocks=blocks)   # H×W,   16ch  [d0]
        self.down1 = _Down(16,  32,  blocks=blocks)        # H/2,   32ch  [d1]
        self.down2 = _Down(32,  64,  blocks=blocks)        # H/4,   64ch  [d2]
        self.down3 = _Down(64,  128, blocks=blocks)        # H/8,  128ch  [d3] ← bottleneck

        # ── decoder (up) path with skip connections ──────────────────────────
        self.up2  = _UP(128, 64)
        self.att2 = ResBlock(64 * 2, 64,  blocks=blocks, attention=attention)

        self.up1  = _UP(64, 32)
        self.att1 = ResBlock(32 * 2, 32,  blocks=blocks, attention=attention)

        self.up0  = _UP(32, 16)
        self.att0 = ResBlock(16 * 2, 16,  blocks=blocks, attention=attention)

        # ── final 1×1 conv → single-channel spatial map ──────────────────────
        self.Conv_1x1 = nn.Conv2d(16, 1, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        # down path — save skip features
        d0 = self.conv1(x)          # (B, 16,  H,   W)
        d1 = self.down1(d0)         # (B, 32,  H/2, W/2)
        d2 = self.down2(d1)         # (B, 64,  H/4, W/4)
        d3 = self.down3(d2)         # (B, 128, H/8, W/8)  bottleneck

        # up path — concatenate skips
        u2 = self.up2(d3)                          # (B, 64,  H/4, W/4)
        u2 = torch.cat((d2, u2), dim=1)            # (B, 128, H/4, W/4)
        u2 = self.att2(u2)                         # (B, 64,  H/4, W/4)

        u1 = self.up1(u2)                          # (B, 32,  H/2, W/2)
        u1 = torch.cat((d1, u1), dim=1)            # (B, 64,  H/2, W/2)
        u1 = self.att1(u1)                         # (B, 32,  H/2, W/2)

        u0 = self.up0(u1)                          # (B, 16,  H,   W)
        u0 = torch.cat((d0, u0), dim=1)            # (B, 32,  H,   W)
        u0 = self.att0(u0)                         # (B, 16,  H,   W)

        out = self.Conv_1x1(u0)                    # (B, 1,   H,   W)
        return torch.sigmoid(out)                  # values in [0, 1]


# ── helper sub-modules (private, prefixed with _ to avoid name collisions) ──

class _Down(nn.Module):
    def __init__(self, in_channels, out_channels, blocks):
        super(_Down, self).__init__()
        self.layer = torch.nn.Sequential(
            ConvBlock(in_channels, in_channels, stride=2),
            ConvBlock(in_channels, out_channels, blocks=blocks)
        )

    def forward(self, x):
        return self.layer(x)


class _UP(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(_UP, self).__init__()
        self.conv = ConvBlock(in_channels, out_channels)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)
