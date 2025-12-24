# vgg_loss.py

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import VGG16_Weights

class VGGPerceptualLoss(nn.Module):
    def __init__(self, device='cuda'):
        super(VGGPerceptualLoss, self).__init__()
        
        # VGG-16をロードし、固定する (評価モード)
        # ILSVRCの重みを使用
        vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.to(device)
        
        # 損失計算に使用する層までを切り出す (標準的な 'conv3_3' や 'conv4_2' が使われる)
        # ここでは 'conv3_3' のインデックス 16 までを使用
        target_layer_index = 16 
        layers = []
        for i in range(target_layer_index + 1):
            layers.append(vgg[i])

        self.vgg_features = nn.Sequential(*layers).eval()
        for param in self.vgg_features.parameters():
            param.requires_grad = False

        self.criterion = nn.L1Loss() 

    def forward(self, pred_1ch, target_3ch):
        # ⚠️ 予測画像 (pred_1ch) は 1ch モデルの出力なので、VGG Loss用に 3ch に複製する
        if pred_1ch.size(1) == 1:
            # 1chを3chに複製
            pred_3ch = pred_1ch.repeat(1, 3, 1, 1) 
        else:
            pred_3ch = pred_1ch
            
        # ターゲット (target_3ch) は既に3chであると仮定（データセットから取得）

        # VGGに入力し特徴マップを取得
        pred_features = self.vgg_features(pred_3ch)
        target_features = self.vgg_features(target_3ch)
        
        # 特徴マップ間のL1誤差を計算
        loss = self.criterion(pred_features, target_features)
        return loss