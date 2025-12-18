import argparse
import cv2
import glob
import matplotlib
import numpy as np
import os
import torch
from PIL import Image, ImageDraw, ImageFont

from depth_anything_v2.dpt import DepthAnythingV2


def add_depth_values_overlay(image_bgr, depth_map, depth_min, depth_max, roi_bbox=None):
    """
    在彩色深度圖上以網格方式疊加 0-1 正規化的深度數值。
    
    參數:
    - image_bgr: HxWx3, uint8, OpenCV BGR 影像（深度可視化結果）
    - depth_map: HxW, float32/float64，模型輸出的原始深度值
    - depth_min, depth_max: 該張圖的最小/最大深度，用來做 0-1 正規化
    """
    # 轉成 RGB 給 PIL 畫字
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(image_rgb).convert('RGB')
    draw = ImageDraw.Draw(img_pil)

    # 嘗試載入系統字型，失敗則退回預設字型
    font_size = 16
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", font_size)
    except Exception:
        try:
            font = ImageFont.truetype("/System/Library/Fonts/Arial.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

    h, w = depth_map.shape

    # 決定要畫數值的範圍：如果有 ROI，就只在 ROI 內畫；否則整張圖
    if roi_bbox is not None:
        x1, y1, x2, y2 = roi_bbox
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h, y2))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    # 網格間距：大約 8 格，不要太密
    grid_size = max(15, min(h, w) // 8)

    for y in range(max(grid_size, y1), min(h - grid_size, y2), grid_size):
        for x in range(max(grid_size, x1), min(w - grid_size, x2), grid_size):
            depth_val = float(depth_map[y, x])

            # 正規化到 0-1 範圍（這裡用傳入的 depth_min/depth_max，通常是 ROI 的 min/max）
            if depth_max > depth_min:
                norm_val = (depth_val - depth_min) / (depth_max - depth_min)
            else:
                norm_val = 0.5

            # 顯示三位小數
            value_text = f"{norm_val:.3f}"

            text_color = (255, 255, 255)  # 白字
            bg_fill = (0, 0, 0)           # 黑底

            # 取得文字邊界，兼容較舊的 PIL
            try:
                bbox = draw.textbbox((x, y), value_text, font=font)
            except Exception:
                try:
                    tw, th = draw.textsize(value_text, font=font)
                    bbox = (x, y, x + tw, y + th)
                except Exception:
                    bbox = (x, y, x + 50, y + 20)

            padding = 4
            # 畫背景框提高可讀性
            draw.rectangle(
                [bbox[0] - padding, bbox[1] - padding,
                 bbox[2] + padding, bbox[3] + padding],
                fill=bg_fill,
                outline=None
            )
            # 畫文字
            draw.text((x, y), value_text, fill=text_color, font=font)

    # 轉回 BGR 給 OpenCV 存檔
    annotated_rgb = np.array(img_pil)
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
    return annotated_bgr


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Depth Anything V2')
    
    parser.add_argument('--img-path', type=str)
    parser.add_argument('--input-size', type=int, default=518)
    parser.add_argument('--outdir', type=str, default='./vis_depth')
    
    parser.add_argument('--encoder', type=str, default='vitl', choices=['vits', 'vitb', 'vitl', 'vitg'])
    
    parser.add_argument('--pred-only', dest='pred_only', action='store_true', help='only display the prediction')
    parser.add_argument('--grayscale', dest='grayscale', action='store_true', help='do not apply colorful palette')
    parser.add_argument(
        '--roi',
        type=float,
        nargs=4,
        metavar=('LEFT', 'TOP', 'RIGHT', 'BOTTOM'),
        help='相對座標的 ROI，值介於 0~1，例如: 0.1 0.1 0.5 0.9（只在此範圍計算/顯示深度）'
    )
    
    args = parser.parse_args()
    
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    
    depth_anything = DepthAnythingV2(**model_configs[args.encoder])
    depth_anything.load_state_dict(torch.load(f'checkpoints/depth_anything_v2_{args.encoder}.pth', map_location='cpu'))
    depth_anything = depth_anything.to(DEVICE).eval()
    
    if os.path.isfile(args.img_path):
        if args.img_path.endswith('txt'):
            with open(args.img_path, 'r') as f:
                filenames = f.read().splitlines()
        else:
            filenames = [args.img_path]
    else:
        filenames = glob.glob(os.path.join(args.img_path, '**/*'), recursive=True)
    
    os.makedirs(args.outdir, exist_ok=True)
    
    cmap = matplotlib.colormaps.get_cmap('Spectral_r')
    
    for k, filename in enumerate(filenames):
        print(f'Progress {k+1}/{len(filenames)}: {filename}')
        
        raw_image = cv2.imread(filename)
        
        # 原始深度 (float, H x W)
        depth_raw = depth_anything.infer_image(raw_image, args.input_size)
        depth_min, depth_max = depth_raw.min(), depth_raw.max()

        base_name = os.path.splitext(os.path.basename(filename))[0]

        # 如果有指定 ROI（相對座標 0~1），只對 ROI 內進行 0-1 正規化與統計
        roi_bbox = None
        use_min = depth_min
        use_max = depth_max

        if args.roi is not None:
            left_rel, top_rel, right_rel, bottom_rel = args.roi
            # 夾在 0~1 之間，避免超出範圍
            left_rel = float(min(max(left_rel, 0.0), 1.0))
            right_rel = float(min(max(right_rel, 0.0), 1.0))
            top_rel = float(min(max(top_rel, 0.0), 1.0))
            bottom_rel = float(min(max(bottom_rel, 0.0), 1.0))

            h, w = depth_raw.shape
            x1 = int(left_rel * w)
            x2 = int(right_rel * w)
            y1 = int(top_rel * h)
            y2 = int(bottom_rel * h)

            if x2 > x1 and y2 > y1:
                roi_bbox = (x1, y1, x2, y2)
                roi_depth = depth_raw[y1:y2, x1:x2]
                if roi_depth.size > 0:
                    # 只用 ROI 內的深度範圍做 0-1 正規化
                    use_min = roi_depth.min()
                    use_max = roi_depth.max()

                    if use_max > use_min:
                        roi_norm = (roi_depth - use_min) / (use_max - use_min)
                    else:
                        roi_norm = np.full_like(roi_depth, 0.5, dtype=np.float32)

                    roi_mean = float(roi_norm.mean())
                    roi_min = float(roi_norm.min())
                    roi_max = float(roi_norm.max())

                    # 將 ROI 統計結果寫入文字檔（全部都是 ROI 內 0-1 相對深度）
                    roi_txt_path = os.path.join(args.outdir, base_name + '_roi.txt')
                    with open(roi_txt_path, 'w', encoding='utf-8') as f:
                        f.write(f'roi_relative: left={left_rel:.3f}, top={top_rel:.3f}, right={right_rel:.3f}, bottom={bottom_rel:.3f}\n')
                        f.write(f'roi_depth_min_raw: {float(use_min):.6f}\n')
                        f.write(f'roi_depth_max_raw: {float(use_max):.6f}\n')
                        f.write(f'roi_depth_mean_0_1: {roi_mean:.6f}\n')
                        f.write(f'roi_depth_min_0_1: {roi_min:.6f}\n')
                        f.write(f'roi_depth_max_0_1: {roi_max:.6f}\n')

        # 視覺化用的 0-255 深度圖（仍然用全圖的 depth_min/depth_max，保持顏色一致）
        depth_vis = (depth_raw - depth_min) / (depth_max - depth_min) * 255.0 if depth_max > depth_min else depth_raw * 0
        depth_vis = depth_vis.astype(np.uint8)
        
        if args.grayscale:
            depth_img = np.repeat(depth_vis[..., np.newaxis], 3, axis=-1)
        else:
            depth_img = (cmap(depth_vis)[:, :, :3] * 255).astype(np.uint8)
            depth_img = depth_img[:, :, ::-1]  # RGB -> BGR 給 OpenCV

        # 帶 0-1 數值標籤的版本（只在 ROI 內畫，並用 ROI 的 min/max 正規化）
        depth_with_values = add_depth_values_overlay(
            depth_img.copy(), depth_raw, float(use_min), float(use_max), roi_bbox=roi_bbox
        )

        # 如果有 ROI，在 values 圖上畫出白色框方便對照
        if roi_bbox is not None:
            x1, y1, x2, y2 = roi_bbox
            cv2.rectangle(depth_with_values, (x1, y1), (x2, y2), color=(255, 255, 255), thickness=2)
        
        if args.pred_only:
            cv2.imwrite(os.path.join(args.outdir, base_name + '.png'), depth_img)
        else:
            split_region = np.ones((raw_image.shape[0], 50, 3), dtype=np.uint8) * 255
            combined_result = cv2.hconcat([raw_image, split_region, depth_img])
            cv2.imwrite(os.path.join(args.outdir, base_name + '.png'), combined_result)

        # 額外多存一張：只有帶數值標籤的深度圖
        cv2.imwrite(os.path.join(args.outdir, base_name + '_values.png'), depth_with_values)