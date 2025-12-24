# model.py (VGG風・1チャンネル版)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models # VGG構造の理解に役立つが、今回はカスタム実装のため直接使用しない

# --- 畳み込みブロックの定義 ---
# VGGの基本ブロック：3x3 convを繰り返す
def vgg_conv_block(in_channels, out_channels, num_convs):
    layers = []
    for i in range(num_convs):
        # 最初の畳み込みはin_channelsを使用
        if i == 0:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        # 2回目以降はout_channelsを使用
        else:
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))

        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))

    return nn.Sequential(*layers)

class PictogramVGGNet(nn.Module):
    def __init__(self):
        super(PictogramVGGNet, self).__init__()

        # === エンコーダ (VGG風: 4段階のダウンサンプリング) ===
        # 512 -> 256 (★修正点: 1ch -> 64ch)
        self.enc1 = vgg_conv_block(1, 64, 2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 256 -> 128 (64ch -> 128ch)
        self.enc2 = vgg_conv_block(64, 128, 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 128 -> 64 (128ch -> 256ch)
        self.enc3 = vgg_conv_block(128, 256, 3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 64 -> 32 (256ch -> 512ch)
        self.enc4 = vgg_conv_block(256, 512, 3)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # === ボトルネック ===
        self.bottleneck = vgg_conv_block(512, 512, 3)

        # === デコーダ (アップサンプリング + 畳み込み) ===
        # 32 -> 64 (512ch -> 256ch)
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = vgg_conv_block(256, 256, 3) # conv_blockのin_channelsは256

        # 64 -> 128 (256ch -> 128ch)
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = vgg_conv_block(128, 128, 3)

        # 128 -> 256 (128ch -> 64ch)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = vgg_conv_block(64, 64, 2)

        # 256 -> 512 (64ch -> 32ch)
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = vgg_conv_block(32, 32, 2)

        # === 最終出力 ===
        # 512x512, 32ch -> 512x512, (★修正点: 1ch)
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        # エンコーダ
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)

        # ボトルネック
        b = self.bottleneck(p4)

        # デコーダ (スキップコネクションなし)
        d4 = self.upconv4(b); d4 = self.dec4(d4)
        d3 = self.upconv3(d4); d3 = self.dec3(d3)
        d2 = self.upconv2(d3); d2 = self.dec2(d2)
        d1 = self.upconv1(d2); d1 = self.dec1(d1)

        output = self.final_conv(d1)
        return torch.clamp(output, -1.0, 1.0)