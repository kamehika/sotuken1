# train.py (Encoder/Decoder 分割・L1 Loss 版)
# -*- coding: utf-8 -*-

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

# --- 1. パスの定義 ---
BASE_DIR = "/workspace"
IMAGE_DIR = os.path.join(BASE_DIR, "images")
TRAIN_CSV = os.path.join(BASE_DIR, "train.csv")
VAL_CSV = os.path.join(BASE_DIR, "val.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'best_pictogram_i2i_net.pth')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- 2. モデル構造の定義 (分割版) ---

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
        self.enc1 = vgg_conv_block(in_channels, 64, 2)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = vgg_conv_block(64, 128, 2)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = vgg_conv_block(128, 256, 3)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = vgg_conv_block(256, 512, 3)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.bottleneck = vgg_conv_block(512, 512, 3)

    def forward(self, x):
        x = self.pool1(self.enc1(x))
        x = self.pool2(self.enc2(x))
        x = self.pool3(self.enc3(x))
        x = self.pool4(self.enc4(x))
        return self.bottleneck(x)

class PictogramDecoder(nn.Module):
    def __init__(self, out_channels=1):
        super(PictogramDecoder, self).__init__()
        self.upconv4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec4 = vgg_conv_block(256, 256, 3)
        self.upconv3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = vgg_conv_block(128, 128, 3)
        self.upconv2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = vgg_conv_block(64, 64, 2)
        self.upconv1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec1 = vgg_conv_block(32, 32, 2)
        self.final_conv = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.dec4(self.upconv4(x))
        x = self.dec3(self.upconv3(x))
        x = self.dec2(self.upconv2(x))
        x = self.dec1(self.upconv1(x))
        return self.final_conv(x)

class PictogramVGGNet(nn.Module):
    def __init__(self):
        super(PictogramVGGNet, self).__init__()
        self.encoder = PictogramEncoder(in_channels=1)
        self.decoder = PictogramDecoder(out_channels=1)

    def forward(self, x):
        features = self.encoder(x)
        output = self.decoder(features)
        return torch.clamp(output, -1.0, 1.0)

# --- 3. データセットクラス ---
class PictogramDataset(Dataset):
    def __init__(self, csv_file, image_dir, transform=None):
        self.data_frame = pd.read_csv(csv_file, encoding='utf-8')
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        img_name = self.data_frame.iloc[idx]['image_name']
        img_path = os.path.join(self.image_dir, img_name)
        
        image_pil = Image.open(img_path).convert('RGB')
        y_target = self.transform(image_pil)
        y_target_normalized = (y_target * 2) - 1

        x_input_gray_pil = image_pil.convert('L')
        x_input_tensor = transforms.ToTensor()(x_input_gray_pil) 
        x_input_normalized = (x_input_tensor * 2) - 1
        
        prompt = self.data_frame.iloc[idx]['prompt_used']

        return {"input_canny": x_input_normalized, 
                "target_image": y_target_normalized, 
                "caption": prompt} 

# --- 4. 訓練ループ ---
def train_model_with_validation(model, criterion, optimizer, train_loader, val_loader, device, num_epochs=100):
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        # 訓練フェーズ
        model.train()
        train_loss = 0.0
        for data in train_loader:
            optimizer.zero_grad()
            x_input = data['input_canny'].to(device)
            y_target = data['target_image'].to(device)

            y_pred = model(x_input)
            
            # Loss計算のために、y_pred(1ch)をターゲット(3ch)に合わせる
            y_pred_3ch = y_pred.repeat(1, 3, 1, 1) 
            loss = criterion(y_pred_3ch, y_target) 
            
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # 検証フェーズ
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for data in val_loader:
                x_input = data['input_canny'].to(device) 
                y_target = data['target_image'].to(device) 
                y_pred = model(x_input)
                y_pred_3ch = y_pred.repeat(1, 3, 1, 1)
                loss = criterion(y_pred_3ch, y_target)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print("Model Saved!")

    print('Finished Training')
    return model

# --- 5. 実行 ---
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(), 
    ])

    model = PictogramVGGNet().to(device)
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)

    train_dataset = PictogramDataset(csv_file=TRAIN_CSV, image_dir=IMAGE_DIR, transform=transform)
    val_dataset = PictogramDataset(csv_file=VAL_CSV, image_dir=IMAGE_DIR, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2)

    model = train_model_with_validation(model, criterion, optimizer, train_loader, val_loader, device, num_epochs=100)