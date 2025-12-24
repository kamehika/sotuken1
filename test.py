
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader # DataLoader自体はテスト不要だが、環境の整合性のため
# ★★★ モデルクラスは model.py で定義し、同じディレクトリ階層にあることを前提とします ★★★
from model import PictogramI2INet 


# --- 1. 環境設定とパス ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE_DIR = "/workspace"
MODEL_PATH = os.path.join(BASE_DIR, 'best_pictogram_i2i_net.pth') # 訓練中に保存された最適なモデル
# ★★★ ここにテストしたい外部画像ファイルのパスを記入してください ★★★
EXTERNAL_IMAGE_PATH = "/workspace/girl.png" 


# --- 2. ユーティリティ定義 (訓練時と同じ処理) ---
# 1チャンネル グレースケールに対応
transform = transforms.Compose([
    transforms.Resize((512, 512)), 
    transforms.ToTensor(), # [0, 1]スケール (1ch)
])

def test_external_image_i2i(model, input_image_path, device):
    """
    指定された外部画像を読み込み、Cannyマップを生成してI2I変換を試行し、結果を可視化します。
    """
    model.eval()
    
    # 1. 入力画像の読み込みとグレースケール変換
    try:
        image_pil = Image.open(input_image_path).convert('L') # 1ch (グレースケール)
    except FileNotFoundError:
        print(f"エラー: 入力ファイルが見つかりません: {input_image_path}")
        return

    # 2. Cannyエッジ (構造ガイド X) の生成
    image_np = np.array(image_pil) 
    canny_np = cv2.Canny(image_np, 100, 200)
    
    # テンソルに変換し、正規化 [-1, 1]
    x_input = torch.from_numpy(canny_np).float() / 255.0
    x_input = x_input.unsqueeze(0) # 1チャンネルのまま
    x_input_normalized = (x_input * 2) - 1
    
    x_input_batch = x_input_normalized.unsqueeze(0).to(device) # バッチ次元を追加

    # 3. モデルによる生成 (順伝播)
    with torch.no_grad():
        y_pred_tensor = model(x_input_batch) 
        
    # 4. 表示用の逆正規化と次元変換 (予測結果 Y_pred)
    # 予測結果 [-1, 1] -> [0, 1] に戻し、NumPyに変換
    y_pred_np = ((y_pred_tensor.squeeze().cpu().numpy()) + 1) / 2
    y_pred_np = np.clip(y_pred_np, 0, 1)
    
    # Canny入力 (X) の表示用 NumPy
    x_canny_np = ((x_input_normalized.squeeze().cpu().numpy()) + 1) / 2
    
    # ターゲット画像 (Y_target) の表示用 NumPy [0, 1]
    y_target_unnormalized_np = np.array(image_pil) / 255.0 # 元の入力画像を表示用にスケーリング


    # 5. 可視化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(x_canny_np, cmap='gray')
    axes[0].set_title("Input Guide (Canny Map)", fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(y_target_unnormalized_np, cmap='gray') # 元の入力画像
    axes[1].set_title("Original Input Image", fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(y_pred_np, cmap='gray')
    axes[2].set_title("Predicted Pictogram Output", fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()


# --- 3. 実行ブロック (モデルのロードとテスト) ---
if __name__ == "__main__":
    
    # モデルのインスタンス化
    # ⚠️ model.py で定義された PictogramI2INet がグレースケール (1ch) 仕様であることを前提とします
    try:
        model_test = PictogramI2INet().to(device)

        # 訓練済み重みのロード
        model_test.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print("訓練済みベストモデルをロードしました。")

        # I2I変換テストの実行
        test_external_image_i2i(model_test, EXTERNAL_IMAGE_PATH, device)

    except FileNotFoundError:
        # パスがMODEL_PATHを参照していない可能性があるため、エラーメッセージを一般化
        print(f"エラー: 必須ファイル（モデルまたはテスト画像）が見つかりません。パスを確認してください。")
    except Exception as e:
        print(f"I2I変換テスト中にエラーが発生しました: {e}")