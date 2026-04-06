"""
lr_sim1.py - Inverse Gamma Pipeline for NIR Images

This script processes NIR (Near-Infrared) grayscale images with inverse gamma correction.
The processing pipeline is:
    1. Load NIR grayscale image (2D, HxW)
    2. Scale to 0-255 range if needed (proportional scaling)
    3. Apply inverse gamma correction (same as sRGB standard)
    4. Output linear NIR values

Input: sNIR image (grayscale, 2D, same size as sRGB)
Output: Linear NIR values in range [0, 1]


"""

import numpy as np
import argparse
from PIL import Image
import os


# =============================================================================
# 1. Standard sRGB Gamma Curve Parameters (Same as lr_sim3)
# =============================================================================

SRGB_ALPHA = 0.055  # Threshold offset for sRGB region
SRGB_GAMMA = 2.4    # Gamma exponent for sRGB region
SRGB_THRESHOLD = 0.0031308  # Linear/sRGB transition point (0.04045 in sRGB space)


# =============================================================================
# 2. Image Scaling Functions
# =============================================================================

def scale_to_255(image):
    """
    Scale image to 0-255 range if the input values are not in this range.
    Uses proportional scaling: new_value = (old_value - min) / (max - min) * 255

    Args:
        image: numpy array with any value range (2D grayscale)

    Returns:
        numpy array scaled to 0-255 range, dtype uint8
    """
    img_min = image.min()
    img_max = image.max()

    # If already 0-255 range, return as uint8
    if img_min == 0 and img_max == 255:
        return image.astype(np.uint8)

    # Scale proportionally to 0-255
    if img_max > img_min:
        scaled = (image - img_min) * (255.0 / (img_max - img_min))
        return scaled.astype(np.uint8)

    # Edge case: all values are the same
    return np.zeros_like(image, dtype=np.uint8)


# =============================================================================
# 3. Inverse Gamma Correction (Same as lr_sim3)
# =============================================================================

def inverse_gamma(image):
    """
    Apply inverse gamma correction to convert sRGB gamma-encoded values to linear space.

    The sRGB gamma curve has two regions:
    - Linear region: value <= 0.0031308, uses value / 12.92
    - Gamma region: value > 0.0031308, uses ((value + 0.055) / 1.055) ^ 2.4

    Args:
        image: numpy array of shape (H, W) or (H, W, 3) with values in range [0, 255]

    Returns:
        numpy array with linear space values in range [0, 1]
    """
    # Normalize to [0, 1]
    img_normalized = image.astype(np.float32) / 255.0

    # Apply inverse gamma using vectorized operations
    linear = np.where(
        img_normalized <= SRGB_THRESHOLD,
        img_normalized / 12.92,
        ((img_normalized + SRGB_ALPHA) / (1 + SRGB_ALPHA)) ** SRGB_GAMMA
    )

    return linear.astype(np.float32)


# =============================================================================
# 4. Image I/O Functions
# =============================================================================

def load_nir_image(path):
    """
    Load NIR grayscale image and convert to numpy array.

    NIR images are typically 2D grayscale (HxW) with values in any range [0, X].
    If the image has multiple channels, it will be converted to grayscale.

    Args:
        path: Path to input NIR image file

    Returns:
        numpy array of shape (H, W) with grayscale values
    """
    img = Image.open(path)

    # Convert to grayscale if not already
    if img.mode != 'L':
        img = img.convert('L')

    return np.array(img)


def save_image(image, path):
    """
    Save linear NIR image as PNG.

    Args:
        image: numpy array with linear values in range [0, 1]
        path: Output file path
    """
    # Convert from [0, 1] to [0, 255]
    output = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(output).save(path)


# =============================================================================
# 5. Single Image Processing
# =============================================================================

def process_single_image(input_path, output_path):
    """
    Process a single NIR image: scale to 0-255 if needed, then apply inverse gamma.

    Args:
        input_path: Path to input NIR PNG image (grayscale, 2D)
        output_path: Path to save output linear NIR image

    Returns:
        True if successful, False otherwise
    """
    try:
        # Load NIR image
        img = load_nir_image(input_path)
        print(f"Loaded NIR image: {input_path}")
        print(f"  Original shape: {img.shape}, dtype: {img.dtype}")
        print(f"  Value range: [{img.min()}, {img.max()}]")

        # Scale to 0-255 if needed
        if img.max() != 255 or img.min() != 0:
            img_scaled = scale_to_255(img)
            print(f"  Scaled to 0-255 range")
        else:
            img_scaled = img

        # Apply inverse gamma
        linear = inverse_gamma(img_scaled)
        print(f"  Processed to linear space")
        print(f"  Output shape: {linear.shape}, dtype: {linear.dtype}")
        print(f"  Output range: [{linear.min():.6f}, {linear.max():.6f}]")

        # Save result
        save_image(linear, output_path)
        print(f"Saved linear NIR image: {output_path}")

        return True

    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False


# =============================================================================
# 6. Batch Directory Processing
# =============================================================================

def process_directory(input_dir, output_dir, file_pattern="*.png"):
    """
    Process all NIR images in a directory.

    Args:
        input_dir: Directory containing input NIR images
        output_dir: Directory to save output linear NIR images
        file_pattern: File pattern to match (default: "*.png")

    Returns:
        Number of successfully processed images
    """
    import glob

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Find all matching files
    search_pattern = os.path.join(input_dir, file_pattern)
    files = sorted(glob.glob(search_pattern))

    print(f"Found {len(files)} files in {input_dir}")

    success_count = 0
    for f in files:
        filename = os.path.basename(f)
        output_path = os.path.join(output_dir, filename)
        print(f"\nProcessing: {filename}")
        if process_single_image(f, output_path):
            success_count += 1

    print(f"\nSuccessfully processed {success_count}/{len(files)} images")
    return success_count


# =============================================================================
# 7. Verification and Testing
# =============================================================================

def verify_image_dimensions():
    """
    Verify that the processing works correctly for grayscale images.
    Tests with both standard 0-255 range and arbitrary range inputs.
    """
    print("=" * 60)
    print("Verifying lr_sim1.py with grayscale test images")
    print("=" * 60)

    H, W = 480, 640

    # Test 1: Standard 0-255 range
    print("\n[Test 1] Standard 0-255 range input:")
    test_image_1 = np.random.randint(0, 256, (H, W), dtype=np.uint8)
    print(f"  Input shape: {test_image_1.shape}, dtype: {test_image_1.dtype}")
    print(f"  Value range: [{test_image_1.min()}, {test_image_1.max()}]")

    linear_1 = inverse_gamma(test_image_1)
    print(f"  Output shape: {linear_1.shape}, dtype: {linear_1.dtype}")
    print(f"  Output range: [{linear_1.min():.6f}, {linear_1.max():.6f}]")

    assert linear_1.shape == test_image_1.shape, "Dimension mismatch!"
    print("  ✓ Dimensions preserved")

    # Test 2: Arbitrary range (e.g., 0-65535 for 16-bit)
    print("\n[Test 2] Arbitrary range input (0-65535):")
    test_image_2 = np.random.randint(0, 65536, (H, W), dtype=np.uint16)
    print(f"  Input shape: {test_image_2.shape}, dtype: {test_image_2.dtype}")
    print(f"  Value range: [{test_image_2.min()}, {test_image_2.max()}]")

    # Scale to 0-255
    test_image_2_scaled = scale_to_255(test_image_2)
    print(f"  Scaled shape: {test_image_2_scaled.shape}, dtype: {test_image_2_scaled.dtype}")
    print(f"  Scaled range: [{test_image_2_scaled.min()}, {test_image_2_scaled.max()}]")

    linear_2 = inverse_gamma(test_image_2_scaled)
    print(f"  Output shape: {linear_2.shape}, dtype: {linear_2.dtype}")
    print(f"  Output range: [{linear_2.min():.6f}, {linear_2.max():.6f}]")

    assert linear_2.shape == test_image_2.shape, "Dimension mismatch!"
    print("  ✓ Dimensions preserved")

    # Test 3: Float range (0.0-1.0)
    print("\n[Test 3] Float range input (0.0-1.0):")
    test_image_3 = np.random.rand(H, W).astype(np.float32)
    print(f"  Input shape: {test_image_3.shape}, dtype: {test_image_3.dtype}")
    print(f"  Value range: [{test_image_3.min():.6f}, {test_image_3.max():.6f}]")

    test_image_3_scaled = scale_to_255(test_image_3)
    print(f"  Scaled range: [{test_image_3_scaled.min()}, {test_image_3_scaled.max()}]")

    linear_3 = inverse_gamma(test_image_3_scaled)
    print(f"  Output shape: {linear_3.shape}, dtype: {linear_3.dtype}")
    print(f"  Output range: [{linear_3.min():.6f}, {linear_3.max():.6f}]")

    assert linear_3.shape == test_image_3.shape, "Dimension mismatch!"
    print("  ✓ Dimensions preserved")

    print("\n" + "=" * 60)
    print("All verification tests passed!")
    print("=" * 60)

    return True


# =============================================================================
# 8. Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Process NIR grayscale images with inverse gamma correction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Verify with random test images
  python lr_sim1.py --verify

  # Process single image
  python lr_sim1.py -i input_nir.png -o output_linear.png

  # Process directory (batch mode)
  python lr_sim1.py -d /path/to/input_nir_folder -o /path/to/output_folder

Notes:
  - Input NIR images should be grayscale (2D, HxW)
  - If input values are not in 0-255 range, they will be scaled proportionally
  - Output images are linear NIR values in [0, 1] range
  - Image dimensions (HxW) are preserved throughout processing
        """
    )

    parser.add_argument("-i", "--input", help="Input NIR image path (grayscale)")
    parser.add_argument("-o", "--output", help="Output linear NIR image path")
    parser.add_argument("-d", "--dir", help="Input directory (batch processing)")
    parser.add_argument("--output-dir", help="Output directory for batch processing")
    parser.add_argument("--verify", action="store_true",
                        help="Run verification tests with sample images")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()

    if args.verify:
        # Run verification
        verify_image_dimensions()

    elif args.input and args.output:
        # Process single image
        process_single_image(args.input, args.output)

    elif args.dir and args.output_dir:
        # Process directory
        process_directory(args.dir, args.output_dir)

    else:
        # Show help
        parser.print_help()
        print("\nUse --verify to test, or provide input/output paths.")


if __name__ == "__main__":
    main()
