"""
BayerNet - GPU Enabled
use for de-mosaic

"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import os
import glob

class BayerPattern:
    RGGB = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}

    @staticmethod
    def get_channel_mask(bayer, pattern=None):
        if pattern is None:
            pattern = BayerPattern.RGGB
        B, _, H, W = bayer.shape
        device = bayer.device
        r_mask = torch.zeros(B, 1, H, W, device=device)
        g_mask = torch.zeros(B, 1, H, W, device=device)
        b_mask = torch.zeros(B, 1, H, W, device=device)
        for y in range(2):
            for x in range(2):
                idx = pattern[(y % 2, x % 2)]
                mask = torch.zeros(H, W, device=device)
                mask[y::2, x::2] = 1.0
                if idx == 0:
                    r_mask += mask.unsqueeze(0).unsqueeze(0)
                elif idx == 1:
                    g_mask += mask.unsqueeze(0).unsqueeze(0)
                else:
                    b_mask += mask.unsqueeze(0).unsqueeze(0)
        return r_mask, g_mask, b_mask

class BayerNet(nn.Module):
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

class BayerDatasetWithBayer(Dataset):
    def __init__(self, bayer_dir, rgb_dir):
        self.bayer_files = sorted(glob.glob(os.path.join(bayer_dir, "*.png")))
        self.rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        print(f"Bayer: {len(self.bayer_files)}, RGB: {len(self.rgb_files)}")

    def __len__(self):
        return len(self.bayer_files)

    def __getitem__(self, idx):
        bayer = np.array(Image.open(self.bayer_files[idx]).convert('L')).astype(np.float32) / 255.0
        rgb = np.array(Image.open(self.rgb_files[idx]).convert('RGB')).astype(np.float32) / 255.0
        return torch.from_numpy(bayer).unsqueeze(0), torch.from_numpy(rgb).permute(2, 0, 1)

def train_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    total = 0
    for i, (bayer, rgb) in enumerate(loader):
        bayer, rgb = bayer.to(device), rgb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(bayer), rgb)
        loss.backward()
        optimizer.step()
        total += loss.item()
        if (i+1) % 20 == 0:
            print(f"  Batch {i+1}, Loss: {loss.item():.4f}")
    return total / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total = 0
    with torch.no_grad():
        for bayer, rgb in loader:
            bayer, rgb = bayer.to(device), rgb.to(device)
            total += criterion(model(bayer), rgb).item()
    return total / len(loader)

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--bayer-dir', required=True)
    p.add_argument('--rgb-dir', required=True)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--save-dir', default='./checkpoints')
    p.add_argument('--device', default='cuda')
    a = p.parse_args()

    device = torch.device(a.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    os.makedirs(a.save_dir, exist_ok=True)

    ds = BayerDatasetWithBayer(a.bayer_dir, a.rgb_dir)
    if len(ds) == 0:
        print("No images!")
        return

    train_ds, val_ds = torch.utils.data.random_split(ds, [int(0.9*len(ds)), len(ds)-int(0.9*len(ds))])
    train_ld = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_ld = DataLoader(val_ds, batch_size=a.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = BayerNet().to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.L1Loss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(1, a.epochs + 1):
        print(f"\nEpoch {epoch}/{a.epochs}")
        train_loss = train_epoch(model, train_ld, criterion, optimizer, device, epoch)
        val_loss = validate(model, val_ld, criterion, device)
        print(f"Train: {train_loss:.4f}, Val: {val_loss:.4f}")
        torch.save({'epoch': epoch, 'model': model.state_dict()}, os.path.join(a.save_dir, f'epoch_{epoch}.pth'))
        print("  Saved")

    print("\nDone!")

if __name__ == '__main__':
    main()
