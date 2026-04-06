import argparse, os, numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import entropy
import csv, glob

def calculate_entropy(img):
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    return entropy(hist, base=2)

def calculate_std(img):
    return np.std(img)

def calculate_sf(img):
    M, N = img.shape
    RF = np.sqrt(np.sum(np.diff(img, axis=0)**2) / (M*N))
    CF = np.sqrt(np.sum(np.diff(img, axis=1)**2) / (M*N))
    return np.sqrt(RF**2 + CF**2)

def calculate_ag(img):
    sx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    sy = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    gx = ndimage.convolve(img.astype(np.float32), sx)
    gy = ndimage.convolve(img.astype(np.float32), sy)
    return np.mean(np.sqrt(gx**2 + gy**2))

def calculate_mi(img1, img2):
    h2d, _, _ = np.histogram2d(img1.ravel(), img2.ravel(), bins=256, range=[[0,256],[0,256]])
    h2d = h2d / h2d.sum()
    px = h2d.sum(axis=1); px = px[px>0]
    py = h2d.sum(axis=0); py = py[py>0]
    h2d_nz = h2d[h2d>0]
    HX = -np.sum(px * np.log2(px))
    HY = -np.sum(py * np.log2(py))
    HXY = -np.sum(h2d_nz * np.log2(h2d_nz))
    return HX + HY - HXY

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-f', '--fusion-dir', type=str, required=True)
    parser.add_argument('-ir', '--infrared', type=str, default=None)
    parser.add_argument('-vis', '--visible', type=str, default=None)
    parser.add_argument('-ir-dir', '--infrared-dir', type=str, default=None)
    parser.add_argument('-vis-dir', '--visible-dir', type=str, default=None)
    parser.add_argument('-o', '--output', type=str, default='metrics.csv')
    args = parser.parse_args()

    print("\nFusion Image Quality Metrics Calculation V3")
    print("="*60)

    if not os.path.exists(args.fusion_dir):
        print(f"Error: Directory does not exist"); return 1

    fusion_files = sorted(glob.glob(os.path.join(args.fusion_dir, "*.png")))
    fusion_files.extend(sorted(glob.glob(os.path.join(args.fusion_dir, "*.jpg"))))
    print(f"Found {len(fusion_files)} fusion images")

    ir_img_global, vis_img_global = None, None
    ir_dir_images, vis_dir_images = {}, {}

    if args.infrared and os.path.exists(args.infrared):
        ir_img_global = np.array(Image.open(args.infrared).convert('L'))
        print(f"  IR (single): {args.infrared}")
    if args.visible and os.path.exists(args.visible):
        vis_img_global = np.array(Image.open(args.visible).convert('L'))
        print(f"  VIS (single): {args.visible}")

    if args.infrared_dir and os.path.isdir(args.infrared_dir):
        for f in glob.glob(os.path.join(args.infrared_dir, "*.png")):
            ir_dir_images[os.path.basename(f)] = np.array(Image.open(f).convert('L'))
        print(f"  IR directory: {args.infrared_dir} ({len(ir_dir_images)} images)")

    if args.visible_dir and os.path.isdir(args.visible_dir):
        for f in glob.glob(os.path.join(args.visible_dir, "*.png")):
            vis_dir_images[os.path.basename(f)] = np.array(Image.open(f).convert('L'))
        print(f"  VIS directory: {args.visible_dir} ({len(vis_dir_images)} images)")

    print()
    results = []
    for i, fpath in enumerate(fusion_files):
        fname = os.path.basename(fpath)
        fusion = np.array(Image.open(fpath).convert('L'))
        ir_img = ir_dir_images.get(fname, ir_img_global)
        vis_img = vis_dir_images.get(fname, vis_img_global)
        metrics = {'filename':fname,'EN':calculate_entropy(fusion),'SD':calculate_std(fusion),'SF':calculate_sf(fusion),'AG':calculate_ag(fusion),'MI_IR':calculate_mi(fusion,ir_img) if ir_img is not None else None,'MI_VIS':calculate_mi(fusion,vis_img) if vis_img is not None else None}
        results.append(metrics)
        print(f"  [{i+1:2d}/{len(fusion_files)}] {fname}")

    keys = ['EN','SD','SF','AG','MI_IR','MI_VIS']
    means = {k: np.mean([r[k] for r in results if r[k] is not None]) if any(r[k] is not None for r in results) else None for k in keys}

    print("\n" + "="*90)
    print(f"{'Filename':<22} {'EN':>10} {'SD':>10} {'SF':>10} {'AG':>10} {'MI_IR':>10} {'MI_VIS':>10}")
    print("-"*90)
    for r in results:
        en, sd, sf, ag = f"{r['EN']:.6f}", f"{r['SD']:.6f}", f"{r['SF']:.6f}", f"{r['AG']:.6f}"
        mi_ir = f"{r['MI_IR']:.6f}" if r['MI_IR'] is not None else "N/A"
        mi_vis = f"{r['MI_VIS']:.6f}" if r['MI_VIS'] is not None else "N/A"
        print(f"{r['filename']:<22} {en:>10} {sd:>10} {sf:>10} {ag:>10} {mi_ir:>10} {mi_vis:>10}")
    print("-"*90)
    en, sd, sf, ag = f"{means['EN']:.6f}", f"{means['SD']:.6f}", f"{means['SF']:.6f}", f"{means['AG']:.6f}"
    mi_ir = f"{means['MI_IR']:.6f}" if means['MI_IR'] is not None else "N/A"
    mi_vis = f"{means['MI_VIS']:.6f}" if means['MI_VIS'] is not None else "N/A"
    print(f"{'MEAN':<22} {en:>10} {sd:>10} {sf:>10} {ag:>10} {mi_ir:>10} {mi_vis:>10}")
    print("="*90)

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename','EN','SD','SF','AG','MI_IR','MI_VIS'])
        writer.writeheader()
        writer.writerows(results)
        writer.writerow({'filename':'MEAN','EN':means['EN'],'SD':means['SD'],'SF':means['SF'],'AG':means['AG'],'MI_IR':means.get('MI_IR'),'MI_VIS':means.get('MI_VIS')})
    print(f"\n  Results saved: {args.output}")
    return 0

if __name__ == '__main__':
    exit(main())
