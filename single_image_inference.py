# single_image_inference.py

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import argparse

# --- 1. モデル構造の定義 (訓練時と同一: 入力1ch, 出力1ch) ---
def vgg_conv_block(in_channels, out_channels, num_convs):
    layers = []
    for i in range(num_convs):
        if i == 0:
            layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1))
        else:
            layers.append(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))
    return nn.Sequential(*layers)

class PictogramVGGNet(nn.Module):
    def __init__(self):
        super(PictogramVGGNet, self).__init__()
        # === 入力: 1ch ===
        self.enc1 = vgg_conv_block(1, 64, 2); self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = vgg_conv_block(64, 128, 2); self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc3 = vgg_conv_block(128, 256, 3); self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc4 = vgg_conv_block(256, 512, 3); self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        # === ボトルネック ===
        self.bottleneck = vgg_conv_block(512, 512, 3)
        # === デコーダ ===
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2); self.dec4 = vgg_conv_block(256, 256, 3) 
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2); self.dec3 = vgg_conv_block(128, 128, 3)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2); self.dec2 = vgg_conv_block(64, 64, 2) 
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2); self.dec1 = vgg_conv_block(32, 32, 2)
        # === 最終出力: 1ch ===
        self.final_conv = nn.Conv2d(32, 1, kernel_size=1) 

    def forward(self, x):
        e1 = self.enc1(x); p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)
        b = self.bottleneck(p4)
        d4 = self.upconv4(b); d4 = self.dec4(d4)
        d3 = self.upconv3(d4); d3 = self.dec3(d3)
        d2 = self.upconv2(d3); d2 = self.dec2(d2)
        d1 = self.upconv1(d2); d1 = self.dec1(d1)
        return self.final_conv(d1)


# --- 2. 推論処理の実行 ---
def run_single_inference(model_path, input_path, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. モデルの初期化と重みのロード
    model = PictogramVGGNet().to(device)
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval() 
        print(f"モデルの重み '{model_path}' をロードしました。")
    except Exception as e:
        print(f"モデルロードエラー: モデルファイルが見つからないか、構造が一致しません。エラー: {e}")
        return

    # 2. 画像の前処理（入力画像をモノクロ1chに変換）
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(), 
    ])
    
    try:
        # 画像の読み込み（入力画像として扱う）
        image_pil = Image.open(input_path).convert('L') # <-- モノクロ1chに変換
        
        # テンソル化と正規化 [-1, 1]
        x_input_tensor = transform(image_pil) 
        x_input_normalized = (x_input_tensor * 2) - 1 # 1chのまま正規化
        
        # バッチ次元を追加し、デバイスに移動
        x_input_batch = x_input_normalized.unsqueeze(0).to(device)
        print(f"入力画像 '{input_path}' をロードし、モノクロ1chテンソルに変換しました。")

    except FileNotFoundError:
        print(f"エラー: 入力画像ファイル '{input_path}' が見つかりません。パスを確認してください。")
        return
    except Exception as e:
        print(f"画像処理エラー: {e}")
        return

    # 3. 推論の実行
    with torch.no_grad():
        y_pred_tensor = model(x_input_batch).cpu().squeeze(0) # 出力は [1, 512, 512]

    # 4. 後処理と保存
    # テンソル([-1, 1]) -> PIL画像([0, 255], Lモード)
    img_unnormalized = (y_pred_tensor + 1) / 2
    img_unnormalized = torch.clamp(img_unnormalized, 0, 1) 
    
    # [1, H, W] -> [H, W] -> PIL (Lモード)
    image_np = (img_unnormalized.squeeze(0).numpy() * 255).astype(np.uint8)
    output_image_pil = Image.fromarray(image_np, 'L') # 'L'モードで保存
    
    output_image_pil.save(output_path)
    print(f"\n✅ 推論結果 (グレースケールピクトグラム) を '{output_path}' に保存しました。")


# --- 3. コマンドライン引数の処理 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference on a single image file using the trained PictogramVGGNet model.')
    parser.add_argument('--model_path', type=str, default='/workspace/best_pictogram_i2i_net.pth', help='Path to the trained model .pth file.')
    parser.add_argument('--input_path', type=str, required=True, help='Path to the input image file (e.g., road_test.png).')
    parser.add_argument('--output_path', type=str, default='/workspace/predicted_road_pictogram.png', help='Path to save the output image.')
    
    args = parser.parse_args()
    
    run_single_inference(args.model_path, args.input_path, args.output_path)