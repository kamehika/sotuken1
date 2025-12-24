# test_train2.py
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import random
import matplotlib.pyplot as plt

# --- 1. 設定とパス ---
BASE_DIR = "/workspace"
IMAGE_DIR = os.path.join(BASE_DIR, "images")  # データセットがある場所
SAVE_DIR = os.path.join(BASE_DIR, "test_train2") # 保存先
ENCODER_WEIGHTS = os.path.join(BASE_DIR, 'best_pictogram_encoder.pth')
DECODER_WEIGHTS = os.path.join(BASE_DIR, 'best_pictogram_decoder.pth')

# 保存先フォルダがなければ作成
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 2. モデル構造の定義 (省略版: クラス定義は train2.py と同一) ---
def vgg_conv_block(in_channels, out_channels, num_convs):
    layers = []
    for i in range(num_convs):
        conv_in = in_channels if i == 0 else out_channels
        layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))
    return nn.Sequential(*layers)

class PictogramEncoder(nn.Module):
    def __init__(self, in_channels=1):
        super(PictogramEncoder, self).__init__()
        self.enc1 = vgg_conv_block(in_channels, 64, 2); self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = vgg_conv_block(64, 128, 2); self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = vgg_conv_block(128, 256, 3); self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = vgg_conv_block(256, 512, 3); self.pool4 = nn.MaxPool2d(2, 2)
        self.bottleneck = vgg_conv_block(512, 512, 3)
    def forward(self, x):
        x = self.pool1(self.enc1(x)); x = self.pool2(self.enc2(x))
        x = self.pool3(self.enc3(x)); x = self.pool4(self.enc4(x))
        return self.bottleneck(x)

class PictogramDecoder(nn.Module):
    def __init__(self, out_channels=1):
        super(PictogramDecoder, self).__init__()
        self.upconv4 = nn.ConvTranspose2d(512, 256, 2, stride=2); self.dec4 = vgg_conv_block(256, 256, 3)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2); self.dec3 = vgg_conv_block(128, 128, 3)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2); self.dec2 = vgg_conv_block(64, 64, 2)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2); self.dec1 = vgg_conv_block(32, 32, 2)
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)
    def forward(self, x):
        x = self.dec4(self.upconv4(x)); x = self.dec3(self.upconv3(x))
        x = self.dec2(self.upconv2(x)); x = self.dec1(self.upconv1(x))
        return self.final_conv(x)

# --- 3. ランダムテスト実行 ---
def run_random_test():
    # 1. モデルの準備と重みのロード
    encoder = PictogramEncoder().to(device)
    decoder = PictogramDecoder().to(device)
    encoder.load_state_dict(torch.load(ENCODER_WEIGHTS, map_location=device))
    decoder.load_state_dict(torch.load(DECODER_WEIGHTS, map_location=device))
    encoder.eval()
    decoder.eval()

    # 2. ランダムに画像を選択
    all_images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not all_images:
        print("画像が見つかりません。")
        return
    
    selected_img_name = random.choice(all_images)
    img_path = os.path.join(IMAGE_DIR, selected_img_name)
    print(f"選択された画像: {selected_img_name}")

    # 3. 前処理
    image_pil = Image.open(img_path).convert('L') # 1ch
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
    ])
    input_tensor = transform(image_pil).unsqueeze(0).to(device)
    input_normalized = (input_tensor * 2) - 1

    # 4. 推論
    with torch.no_grad():
        output = decoder(encoder(input_normalized))
        output = torch.clamp(output, -1.0, 1.0)

    # 5. 表示用に変換
    input_disp = (input_normalized.squeeze().cpu().numpy() + 1) / 2
    output_disp = (output.squeeze().cpu().numpy() + 1) / 2

    # 6. 保存
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.title(f"Input: {selected_img_name}")
    plt.imshow(input_disp, cmap='gray')
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.title("Recovered (Decoder)")
    plt.imshow(output_disp, cmap='gray')
    plt.axis('off')

    save_path = os.path.join(SAVE_DIR, f"result_{selected_img_name}")
    plt.savefig(save_path)
    plt.close() # メモリ解放
    print(f"結果を保存しました: {save_path}")

if __name__ == "__main__":
    run_random_test()