"""
BayerNet Inference Script - RGB output only, no PSNR calculation
Use this script when only Bayer to RGB inference is needed (rgb-dir not required)
"""
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import os
import glob


class BayerNet(nn.Module):
    """BayerNet model definition"""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, 1), nn.Sigmoid()
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    import argparse
    parser = argparse.ArgumentParser(description='BayerNet Inference - RGB output only')
    parser.add_argument('--model', required=True, help='Model checkpoint file path (.pth)')
    parser.add_argument('--bayer-dir', required=True, help='Bayer image directory (model input)')
    parser.add_argument('--output-dir', default='./inference_results', help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"Loading model: {args.model}")
    model = BayerNet()
    checkpoint = torch.load(args.model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    print(f"Model loaded")

    # Find all Bayer images
    bayer_files = sorted(glob.glob(os.path.join(args.bayer_dir, "*.png")))

    print(f"\nProcessing {len(bayer_files)} images...")

    for i, bayer_path in enumerate(bayer_files):
        filename = os.path.basename(bayer_path)

        # Load Bayer image
        bayer_img = Image.open(bayer_path).convert('L')
        bayer_np = np.array(bayer_img).astype(np.float32) / 255.0
        bayer_tensor = torch.from_numpy(bayer_np).unsqueeze(0).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            rgb_pred_tensor = model(bayer_tensor)

        rgb_pred_np = rgb_pred_tensor.squeeze().cpu().permute(1, 2, 0).numpy()

        # Save result
        result_img = (rgb_pred_np * 255).astype(np.uint8)
        output_path = os.path.join(args.output_dir, filename)
        Image.fromarray(result_img).save(output_path)

        print(f"  [{i+1}/{len(bayer_files)}] {filename}")

    print(f"\nDone! Results saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
