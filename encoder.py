# encoder.py
import torch
import torch.nn as nn

# --- 共通パーツ: 畳み込みブロック ---
def vgg_conv_block(in_channels, out_channels, num_convs):
    """
    VGGスタイルの畳み込みブロック
    3x3 Conv -> ReLU -> BatchNorm を繰り返す
    """
    layers = []
    for i in range(num_convs):
        # 最初の1層目だけ入力チャネル数が異なる場合がある
        conv_in = in_channels if i == 0 else out_channels
        layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))
    return nn.Sequential(*layers)

# --- エンコーダクラス ---
class PictogramEncoder(nn.Module):
    def __init__(self, in_channels=1):
        super(PictogramEncoder, self).__init__()

        # === 各階層の定義 ===
        # 512x512 -> 256x256
        self.enc1 = vgg_conv_block(in_channels, 64, 2)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 256x256 -> 128x128
        self.enc2 = vgg_conv_block(64, 128, 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 128x128 -> 64x64
        self.enc3 = vgg_conv_block(128, 256, 3)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # 64x64 -> 32x32
        self.enc4 = vgg_conv_block(256, 512, 3)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # === ボトルネック (特徴抽出の最終層) ===
        # 32x32 のまま、より深い特徴へ
        self.bottleneck = vgg_conv_block(512, 512, 3)

    def forward(self, x):
        """
        入力 x: [Batch, 1, 512, 512]
        出力: [Batch, 512, 32, 32] の特徴マップ
        """
        # 各ブロックを順番に通過
        x = self.pool1(self.enc1(x))
        x = self.pool2(self.enc2(x))
        x = self.pool3(self.enc3(x))
        x = self.pool4(self.enc4(x))
        
        # ボトルネック層
        x = self.bottleneck(x)
        
        return x
