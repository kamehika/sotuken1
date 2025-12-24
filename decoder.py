import torch
import torch.nn as nn

# --- 共通パーツ: 畳み込みブロック (encoder.pyと同じもの) ---
def vgg_conv_block(in_channels, out_channels, num_convs):
    layers = []
    for i in range(num_convs):
        conv_in = in_channels if i == 0 else out_channels
        layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))
    return nn.Sequential(*layers)

class PictogramDecoder(nn.Module):
    def __init__(self, out_channels=1):
        super(PictogramDecoder, self).__init__()

        # === デコーダ層の定義 ===
        # 32x32 -> 64x64 (512ch -> 256ch)
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = vgg_conv_block(256, 256, 3)

        # 64x64 -> 128x128 (256ch -> 128ch)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = vgg_conv_block(128, 128, 3)

        # 128x128 -> 256x256 (128ch -> 64ch)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = vgg_conv_block(64, 64, 2)

        # 256x256 -> 512x512 (64ch -> 32ch)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = vgg_conv_block(32, 32, 2)

        # 最終出力: 32ch -> 1ch
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, b):
        """
        b: [Batch, 512, 32, 32] の特徴マップを入力
        """
        d4 = self.upconv4(b); d4 = self.dec4(d4)
        d3 = self.upconv3(d4); d3 = self.dec3(d3)
        d2 = self.upconv2(d3); d2 = self.dec2(d2)
        d1 = self.upconv1(d2); d1 = self.dec1(d1)

        output = self.final_conv(d1)
        # 画像の範囲を -1.0 〜 1.0 に収める
        return torch.clamp(output, -1.0, 1.0)