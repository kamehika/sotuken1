# docker_inference.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import os
import argparse
import random
import matplotlib.pyplot as plt
import pandas as pd 

# --- 1. パスの定義 (Docker環境) ---
BASE_DIR = "/workspace"
IMAGE_DIR = os.path.join(BASE_DIR, "images")
VAL_CSV = os.path.join(BASE_DIR, "val.csv") 
# モデルファイル名は訓練コードの保存名に一致させる
MODEL_PATH = os.path.join(BASE_DIR, "best_pictogram_i2i_net.pth") 
OUTPUT_DIR = os.path.join(BASE_DIR, "inference_results") 

# --- 2. モデル構造の定義 (訓練時と同一: 入力1ch, 出力1ch) ---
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
        # === エンコーダ: 入力チャネルを 1 に修正 ===
        self.enc1 = vgg_conv_block(1, 64, 2); self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc2 = vgg_conv_block(64, 128, 2); self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc3 = vgg_conv_block(128, 256, 3); self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc4 = vgg_conv_block(256, 512, 3); self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        # === ボトルネック ===
        self.bottleneck = vgg_conv_block(512, 512, 3)
        # === デコーダ (スキップコネクションなし) ===
        self.upconv4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2); self.dec4 = vgg_conv_block(256, 256, 3) 
        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2); self.dec3 = vgg_conv_block(128, 128, 3)
        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2); self.dec2 = vgg_conv_block(64, 64, 2) 
        self.upconv1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2); self.dec1 = vgg_conv_block(32, 32, 2)
        # === 最終出力: 出力チャネルを 1 に修正 ===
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


# --- 3. データセットクラス（推論用）の定義 ---
class InferenceDataset(torch.utils.data.Dataset):
    def __init__(self): 
        self.data_frame = pd.read_csv(VAL_CSV, encoding='utf-8')
        self.image_dir = IMAGE_DIR
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx]['image_name']
        img_path = os.path.join(self.image_dir, img_name)
        
        image_pil = Image.open(img_path).convert('RGB')
        
        # ターゲット画像 (Y: RGB/3ch) の正規化 [-1, 1]
        y_target = self.transform(image_pil)
        y_target_normalized = (y_target * 2) - 1

        # 入力画像 (X: 1chモノクロ) の生成と正規化 [-1, 1]
        x_input_gray_pil = image_pil.convert('L') # 1ch
        x_input_gray_tensor = transforms.ToTensor()(x_input_gray_pil) 
        x_input_normalized = (x_input_gray_tensor * 2) - 1
        
        prompt = self.data_frame.iloc[idx]['prompt_used']

        # 訓練コードのキー 'input_canny' の代わりとして、1chモノクロ画像を割り当てる
        return {"input_canny": x_input_normalized, 
                "target_image": y_target_normalized,
                "caption": prompt}
                

# --- 4. 推論実行関数 ---
def run_docker_inference(num_samples): 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # モデルのロード (固定パスを使用)
    model = PictogramVGGNet().to(device)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"モデルの重み '{MODEL_PATH}' をロードしました。")
    except Exception as e:
        print(f"モデルロードエラー: {e}")
        return

    # データセットの初期化 (引数なしで初期化)
    try:
        val_dataset = InferenceDataset()
        print(f"データセットをロードしました。総サンプル数: {len(val_dataset)}")
    except Exception as e:
        print(f"データセットロードエラー: {e}。パス ({VAL_CSV} または {IMAGE_DIR}) を確認してください。")
        return

    # ランダムインデックスの選択
    num_samples = min(num_samples, len(val_dataset))
    random_indices = random.sample(range(len(val_dataset)), num_samples)

    # PIL画像に変換して保存する関数
    def save_tensor_as_image(tensor, path, is_monochrome_output=False):
        img_unnormalized = (tensor + 1) / 2
        img_unnormalized = torch.clamp(img_unnormalized, 0, 1)

        # 出力が1chの場合の処理
        if is_monochrome_output:
             # (1, H, W) -> (H, W)
            image_np = (img_unnormalized.squeeze(0).numpy() * 255).astype(np.uint8)
            output_image_pil = Image.fromarray(image_np, 'L') # Lモードで保存
        else:
            # (C, H, W) -> (H, W, C)
            image_np = (img_unnormalized.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            output_image_pil = Image.fromarray(image_np, 'RGB')
            
        output_image_pil.save(path)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True) 
    
    print("\n--- 推論開始 ---")
    
    with torch.no_grad():
        for i, idx in enumerate(random_indices):
            data = val_dataset[idx]
            
            x_input = data['input_canny'].unsqueeze(0).to(device) 
            y_target = data['target_image'].squeeze(0) 
            caption = data['caption']
            
            # 予測 (出力は 1ch)
            y_pred_tensor = model(x_input).cpu().squeeze(0) # [1, 512, 512]
            
            base_filename = f"sample_{idx}_id_{caption.split(', ')[-1]}"
            
            # --- 画像の保存 ---
            
            # 1. 入力 (モノクロ/1ch) の保存
            save_tensor_as_image(x_input.cpu().squeeze(0), 
                                 os.path.join(OUTPUT_DIR, f"{base_filename}_01_Input.png"),
                                 is_monochrome_output=True)

            # 2. 正解 (ターゲット/3ch) の保存
            save_tensor_as_image(y_target, 
                                 os.path.join(OUTPUT_DIR, f"{base_filename}_02_Target.png"),
                                 is_monochrome_output=False)

            # 3. 予測 (生成/1ch) の保存 (予測はモノクロ画像になります)
            save_tensor_as_image(y_pred_tensor, 
                                 os.path.join(OUTPUT_DIR, f"{base_filename}_03_Predicted.png"),
                                 is_monochrome_output=True)

            print(f"Sample {i+1}/{num_samples}: ID {caption.split(', ')[-1]} の結果を保存しました。")

    print("\n--- 推論完了 ---")


# --- 5. コマンドライン引数の処理 ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run inference for the PictogramVGGNet model using fixed paths.')
    parser.add_argument('--num_samples', type=int, default=5, help='Number of random samples to test.')
    
    args = parser.parse_args()
    
    # 固定パスで関数を実行
    run_docker_inference(args.num_samples)