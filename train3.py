# train3.py 写真→ピクトグラムの特徴ベクトルを抽出するエンコーダ部分を訓練するコード
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import os

# --- 1. パスの定義 ---
BASE_DIR = "/workspace"
PHOTO_DIR = os.path.join(BASE_DIR, "picture")  # 入力：写真フォルダ
TARGET_DIR = os.path.join(BASE_DIR, "images")   # ターゲット：ピクトグラムフォルダ
TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
VAL_CSV = os.path.join(BASE_DIR, "val.csv")

# 重みのパス
LOAD_DECODER_PATH = os.path.join(BASE_DIR, 'best_pictogram_decoder.pth')
SAVE_ENCODER_PATH = os.path.join(BASE_DIR, 'best_photo_encoder.pth')

LOG_DIR = os.path.join(BASE_DIR, "runs/photo_to_pic_experiment")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 2. モデル構造の定義 ---

def vgg_conv_block(in_channels, out_channels, num_convs):
    layers = []
    for i in range(num_convs):
        conv_in = in_channels if i == 0 else out_channels
        layers.append(nn.Conv2d(conv_in, out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.BatchNorm2d(out_channels))
    return nn.Sequential(*layers)

class PhotoEncoder(nn.Module):
    def __init__(self, in_channels=3): # 写真入力なので3chに変更
        super(PhotoEncoder, self).__init__()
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

# --- 3. データセットクラス ---
class PhotoToPicDataset(Dataset):
    def __init__(self, csv_file, photo_dir, target_dir, transform=None):
        self.data_frame = pd.read_csv(csv_file, encoding='utf-8')
        self.photo_dir = photo_dir
        self.target_dir = target_dir
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx]['image_name']
        
        # 入力画像（写真）の読み込み (RGB 3ch)
        photo_path = os.path.join(self.photo_dir, img_name)
        photo_pil = Image.open(photo_path).convert('RGB')
        x_input = self.transform(photo_pil)
        x_input_normalized = (x_input * 2) - 1

        # ターゲット画像（ピクトグラム）の読み込み (L 1ch)
        target_path = os.path.join(self.target_dir, img_name)
        target_pil = Image.open(target_path).convert('L')
        y_target = transforms.ToTensor()(target_pil)
        y_target_normalized = (y_target * 2) - 1

        return {"input_photo": x_input_normalized, "target_pic": y_target_normalized}

# --- 4. 訓練関数の定義 ---
def train_photo_encoder(encoder, decoder, criterion, optimizer, train_loader, val_loader, device, num_epochs=100):
    writer = SummaryWriter(LOG_DIR)
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # 訓練フェーズ
        encoder.train()
        decoder.eval() # デコーダーは常にevalモード
        train_loss = 0.0

        for data in train_loader:
            optimizer.zero_grad()
            x_input = data['input_photo'].to(device) # 3ch
            y_target = data['target_pic'].to(device)  # 1ch

            # デコーダーの勾配を計算しない
            with torch.no_grad():
                pass # 構造上、後段で通すのでここでは何もしない

            # 推論
            features = encoder(x_input)
            y_pred = decoder(features) # 1ch出力

            loss = criterion(y_pred, y_target) 
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 検証フェーズ
        encoder.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                x_input = data['input_photo'].to(device)
                y_target = data['target_pic'].to(device)
                y_pred = decoder(encoder(x_input))
                loss = criterion(y_pred, y_target)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        writer.add_scalar('Loss/Train', avg_train_loss, epoch)
        writer.add_scalar('Loss/Validation', avg_val_loss, epoch)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(encoder.state_dict(), SAVE_ENCODER_PATH)
            print(f"Encoder model saved to {SAVE_ENCODER_PATH}")

    writer.close()

# --- 5. 実行 ---
if __name__ == "__main__":
    transform = transforms.Compose([transforms.Resize((512, 512)), transforms.ToTensor()])

    # モデル準備
    encoder = PhotoEncoder(in_channels=3).to(device) # 写真用に3ch
    decoder = PictogramDecoder(out_channels=1).to(device)

    # デコーダーのロードと固定
    if os.path.exists(LOAD_DECODER_PATH):
        decoder.load_state_dict(torch.load(LOAD_DECODER_PATH, map_location=device))
        print("Pre-trained Decoder loaded.")
    else:
        print("Warning: Pre-trained Decoder NOT found.")

    for param in decoder.parameters():
        param.requires_grad = False # デコーダーの重みを更新しない
    decoder.eval()

    # オプティマイザーはエンコーダーのみ
    optimizer = torch.optim.Adam(encoder.parameters(), lr=0.0003)
    criterion = nn.L1Loss()

    # データ準備
    train_dataset = PhotoToPicDataset(TRAIN_CSV, PHOTO_DIR, TARGET_DIR, transform)
    val_dataset = PhotoToPicDataset(VAL_CSV, PHOTO_DIR, TARGET_DIR, transform)
    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)

    train_photo_encoder(encoder, decoder, criterion, optimizer, train_loader, val_loader, device)