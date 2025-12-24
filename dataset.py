# dataset.py

import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import cv2 

# --- 前処理の設定 ---
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(), # [0, 1]スケール (1ch)
])

class PictogramDataset(Dataset):
    """I2I訓練用に Target(Y) をそのまま Input(X) として返すDatasetクラス"""
    def __init__(self, csv_file, image_dir, transform=None):
        self.data_frame = pd.read_csv(csv_file, encoding='utf-8')
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.data_frame)

    def __getitem__(self, idx):
        # 1. ターゲット画像 (Y) の読み込み (グレースケール L = 1ch)
        img_name = self.data_frame.iloc[idx]['image_name']
        img_path = os.path.join(self.image_dir, img_name)
        image_pil = Image.open(img_path).convert('L') 

        # 2. ターゲットテンソル [-1, 1] に正規化
        y_target = self.transform(image_pil)
        y_normalized = (y_target * 2) - 1 # [-1, 1]

        # 3. 入力Xを、ターゲット画像Yと同じテンソルにする (Identity Mapping)
        x_input_normalized = y_normalized
        
        # 4. 学習用テキスト (ここでは未使用だが構造を維持)
        prompt = self.data_frame.iloc[idx]['prompt_used'] 
        
        # 5. CPUテンソルで返却
        return {"input_canny": x_input_normalized, 
                "target_image": y_normalized,    
                "caption": prompt}