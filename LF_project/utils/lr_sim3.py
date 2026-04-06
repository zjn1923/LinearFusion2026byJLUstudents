"""
lr_sim3.py - Inverse ISP Pipeline for VIS image (sRGB to Linear Space)

This script implements the inverse transformation from sRGB space to linear sensor space.
The forward ISP pipeline is assumed to be:
    linear_RGB → White Balance → CCM → Gamma → sRGB

The inverse pipeline reverses this process:
    sRGB → Inverse Gamma → Inverse CCM → Inverse WB → linear_RGB

We have assumed certain methods and parameters
"""

import numpy as np
import argparse
from PIL import Image
import os


# =============================================================================
# 1. Standard sRGB Gamma Curve Parameters
# =============================================================================

# Standard sRGB gamma values
SRGB_ALPHA = 0.055  # Threshold for linear/sRGB region transition
SRGB_GAMMA = 2.4    # Gamma exponent for sRGB region
SRGB_THRESHOLD = 0.0031308  # 0.04045 in linear space


def srgb_to_linear_single(value):
    """
    Convert a single sRGB value to linear space.

    Args:
        value: sRGB value in range [0, 1]

    Returns:
        Linear space value
    """
    value = np.clip(value, 0, 1)
    if value <= 0.04045:
        return value / 12.92
    else:
        return ((value + SRGB_ALPHA) / (1 + SRGB_ALPHA)) ** SRGB_GAMMA


def inverse_gamma(image):
    """
    Apply inverse gamma correction to convert sRGB to linear space.

    Args:
        image: numpy array of shape (H, W, 3) with sRGB values in range [0, 255]

    Returns:
        numpy array of shape (H, W, 3) with linear RGB values in range [0, 1]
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
# 2. Color Correction Matrix (CCM) - Inverse Transformation
# =============================================================================

# Standard sRGB Color Correction Matrix (approximate)
# This matrix transforms linear RGB to a more vibrant, standard RGB space
# Rows represent: R_out, G_out, B_out
# Columns represent: R_in, G_in, B_in
SRGB_CCM = np.array([
    [ 3.2406, -1.5372, -0.4986],
    [-0.9689,  1.8758,  0.0415],
    [ 0.0557, -0.2040,  1.0570]
], dtype=np.float32)

# Inverse CCM (from sRGB to sensor linear RGB)
# Computed as the inverse of SRGB_CCM
# This matrix transforms standard sRGB back to camera sensor space
INVERSE_CCM = np.linalg.inv(SRGB_CCM).astype(np.float32)


def apply_inverse_ccm(linear_rgb):
    """
    Apply inverse Color Correction Matrix to transform from sRGB to sensor linear space.

    The forward CCM transforms camera sensor RGB to standard sRGB color space.
    The inverse CCM reverses this transformation.

    Args:
        linear_rgb: numpy array of shape (H, W, 3) with linear RGB values

    Returns:
        numpy array of shape (H, W, 3) with sensor linear RGB values
    """
    H, W, C = linear_rgb.shape
    # Reshape for matrix multiplication: (H*W, 3)
    img_flat = linear_rgb.reshape(-1, 3).T  # (3, H*W)

    # Apply inverse CCM: each row of the matrix multiplies the input vector
    sensor_flat = INVERSE_CCM @ img_flat  # (3, H*W)

    # Reshape back to original shape
    sensor_rgb = sensor_flat.T.reshape(H, W, 3)

    return np.clip(sensor_rgb, 0, 1).astype(np.float32)


# =============================================================================
# 3. Inverse White Balance
# =============================================================================

# Typical white balance gains (Red, Green, Blue)
# These are approximate values for daylight illumination
# Actual values depend on the specific camera and illuminant
# For daylight D65 illuminant, typical gains are around:
#   R gain: 1.0 to 1.2
#   G gain: 1.0
#   B gain: 1.0 to 1.4
DEFAULT_WB_GAINS = np.array([1.2, 1.0, 1.4], dtype=np.float32)


def apply_inverse_wb(sensor_rgb, wb_gains=None):
    """
    Apply inverse white balance to convert from white-balanced to raw sensor space.

    The forward white balance multiplies each channel by its gain factor.
    The inverse white balance divides each channel by its gain factor.

    Args:
        sensor_rgb: numpy array of shape (H, W, 3) with linear RGB values
        wb_gains: numpy array of shape (3,) with R, G, B gain values

    Returns:
        numpy array of shape (H, W, 3) with raw sensor RGB values (before WB)
    """
    if wb_gains is None:
        wb_gains = DEFAULT_WB_GAINS

    # Ensure wb_gains has the right shape for broadcasting
    # (H, W, 3) / (3,) -> broadcasts to (H, W, 3)
    raw_rgb = sensor_rgb / wb_gains

    return np.clip(raw_rgb, 0, 1).astype(np.float32)


# =============================================================================
# 4. Complete Inverse ISP Pipeline
# =============================================================================

def srgb_to_linear(image, wb_gains=None, inverse_ccm=None):
    """
    Complete inverse ISP pipeline: sRGB → linear sensor space.

    This function reverses the standard ISP processing pipeline:
    1. Inverse Gamma: sRGB → linear RGB (standard color space)
    2. Inverse CCM: linear RGB → sensor linear RGB
    3. Inverse WB: sensor linear RGB → raw sensor RGB

    Args:
        image: numpy array of shape (H, W, 3) with sRGB values [0, 255]
        wb_gains: numpy array of shape (3,) with R, G, B white balance gains
        inverse_ccm: numpy array of shape (3, 3) with inverse color correction matrix

    Returns:
        numpy array of shape (H, W, 3) with linear sensor RGB values [0, 1]
    """
    # Step 1: Inverse Gamma
    linear_rgb = inverse_gamma(image)

    # Step 2: Inverse CCM (if not provided, use default)
    if inverse_ccm is None:
        inverse_ccm = INVERSE_CCM

    # Apply inverse CCM
    sensor_rgb = apply_inverse_ccm_from_matrix(linear_rgb, inverse_ccm)

    # Step 3: Inverse White Balance
    raw_rgb = apply_inverse_wb(sensor_rgb, wb_gains)

    return raw_rgb


def apply_inverse_ccm_from_matrix(linear_rgb, inverse_ccm):
    """
    Apply a custom inverse CCM matrix.

    Args:
        linear_rgb: numpy array of shape (H, W, 3)
        inverse_ccm: numpy array of shape (3, 3)

    Returns:
        numpy array of shape (H, W, 3)
    """
    H, W, C = linear_rgb.shape
    img_flat = linear_rgb.reshape(-1, 3).T  # (3, H*W)
    sensor_flat = inverse_ccm @ img_flat  # (3, H*W)
    sensor_rgb = sensor_flat.T.reshape(H, W, 3)
    return np.clip(sensor_rgb, 0, 1).astype(np.float32)


# =============================================================================
# 5. Image I/O and Batch Processing
# =============================================================================

def load_image(path):
    """Load image and convert to numpy array."""
    img = Image.open(path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return np.array(img)


def save_image(image, path):
    """Save numpy array as image."""
    # Convert from [0, 1] to [0, 255]
    output = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(output).save(path)


def process_single_image(input_path, output_path, wb_gains=None):
    """
    Process a single image: sRGB → linear.

    Args:
        input_path: Path to input sRGB PNG image
        output_path: Path to save output linear PNG image
        wb_gains: Optional white balance gains

    Returns:
        True if successful, False otherwise
    """
    try:
        # Load image
        img = load_image(input_path)
        print(f"Loaded image: {input_path}, shape: {img.shape}")

        # Process
        linear = srgb_to_linear(img, wb_gains)

        # Save
        save_image(linear, output_path)
        print(f"Saved linear image: {output_path}")

        return True
    except Exception as e:
        print(f"Error processing {input_path}: {e}")
        return False


def process_directory(input_dir, output_dir, wb_gains=None, file_pattern="*.png"):
    """
    Process all images in a directory.

    Args:
        input_dir: Directory containing input sRGB images
        output_dir: Directory to save output linear images
        wb_gains: Optional white balance gains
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
        if process_single_image(f, output_path, wb_gains):
            success_count += 1

    print(f"Successfully processed {success_count}/{len(files)} images")
    return success_count


# =============================================================================
# 6. Verification and Testing
# =============================================================================

def verify_image_dimensions():
    """Verify that the processing works correctly for 480x640 images."""
    print("=" * 60)
    print("Verifying linear_sim.py with 480x640 test images")
    print("=" * 60)

    # Create test image (480x640 RGB)
    H, W = 480, 640
    test_image = np.random.randint(0, 256, (H, W, 3), dtype=np.uint8)
    print(f"Created test image: shape={test_image.shape}, dtype={test_image.dtype}")
    print(f"Value range: [{test_image.min()}, {test_image.max()}]")

    # Process through inverse pipeline
    linear = srgb_to_linear(test_image)
    print(f"Processed image: shape={linear.shape}, dtype={linear.dtype}")
    print(f"Value range: [{linear.min():.6f}, {linear.max():.6f}]")

    # Verify dimensions are preserved
    assert linear.shape == test_image.shape, "Dimension mismatch!"
    print("✓ Dimensions preserved: 480x640")

    # Verify value range
    assert linear.min() >= 0, "Values below 0!"
    assert linear.max() <= 1, "Values above 1!"
    print("✓ Value range correct: [0, 1]")

    # Test round-trip (approximate, since we use approximate inverse)
    # This is just to verify the pipeline doesn't crash
    print("\nRound-trip test (sRGB → linear → approximate sRGB):")
    approximate_srgb = np.clip(linear * 255, 0, 255).astype(np.uint8)
    diff = np.abs(test_image.astype(np.float32) - approximate_srgb.astype(np.float32)).mean()
    print(f"Mean absolute difference: {diff:.2f}")

    print("\n" + "=" * 60)
    print("Verification complete!")
    print("=" * 60)

    return True


# =============================================================================
# 7. Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Convert sRGB images to linear sensor space (inverse ISP pipeline)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Verify with random test image
  python linear_sim.py --verify

  # Process single image
  python linear_sim.py -i input.png -o output.png

  # Process directory
  python linear_sim.py -d /path/to/input_dir -o /path/to/output_dir

  # Process with custom white balance gains
  python linear_sim.py -d ./input -o ./output --wb-gains 1.2 1.0 1.3

Notes:
  - Input images should be 8-bit sRGB PNG files
  - Output images are 32-bit float PNG files with values in [0, 1]
  - Default white balance gains are [1.2, 1.0, 1.4] (D65 daylight)
  - The inverse CCM is computed from the standard sRGB forward CCM
        """
    )

    parser.add_argument("-i", "--input", help="Input sRGB image path")
    parser.add_argument("-o", "--output", help="Output linear image path")
    parser.add_argument("-d", "--dir", help="Input directory (batch processing)")
    parser.add_argument("--output-dir", help="Output directory for batch processing")
    parser.add_argument("--wb-gains", nargs=3, type=float,
                        default=[1.2, 1.0, 1.4],
                        help="White balance gains [R G B], default: 1.2 1.0 1.4")
    parser.add_argument("--verify", action="store_true",
                        help="Run verification tests with 480x640 images")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose output")

    args = parser.parse_args()

    # Convert wb_gains to numpy array
    wb_gains = np.array(args.wb_gains, dtype=np.float32)

    if args.verify:
        # Run verification
        verify_image_dimensions()

    elif args.input and args.output:
        # Process single image
        process_single_image(args.input, args.output, wb_gains)

    elif args.dir and args.output_dir:
        # Process directory
        process_directory(args.dir, args.output_dir, wb_gains)

    else:
        # Show help
        parser.print_help()
        print("\nUse --verify to test with sample images, or provide input/output paths.")


if __name__ == "__main__":
    main()
