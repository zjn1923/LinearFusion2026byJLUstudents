"""
RGB to RGGB Bayer Converter - Batch Directory Mode

We use a simple method
"""
import argparse, os, glob, numpy as np
from PIL import Image

def rgb_to_bayer(rgb):
    H, W = rgb.shape[:2]
    bayer = np.zeros((H, W), dtype=rgb.dtype)
    bayer[0::2, 0::2] = rgb[0::2, 0::2, 0]
    bayer[0::2, 1::2] = rgb[0::2, 1::2, 1]
    bayer[1::2, 0::2] = rgb[1::2, 0::2, 1]
    bayer[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return bayer

def convert(input_path, output_path):
    img = Image.open(input_path).convert('RGB')
    arr = np.array(img).astype(np.uint8)
    bayer = rgb_to_bayer(arr)
    Image.fromarray(bayer).save(output_path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', required=True, help='Input directory')
    parser.add_argument('-o', required=True, help='Output directory')
    args = parser.parse_args()

    os.makedirs(args.o, exist_ok=True)
    files = glob.glob(os.path.join(args.d, "*.png"))

    if not files:
        print(f"No PNG files found in {args.d}")
        return

    print(f"Found {len(files)} files")
    for i, f in enumerate(files, 1):
        name = os.path.basename(f)
        print(f"[{i}/{len(files)}] {name}")
        convert(f, os.path.join(args.o, name))
    print("Done!")

if __name__ == '__main__':
    main()
