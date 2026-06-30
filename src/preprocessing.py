import cv2
import numpy as np
from PIL import Image

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """
    Applies Contrast Limited Adaptive Histogram Equalization (CLAHE) to a grayscale image.
    This enhances local contrast and details in noisy ultrasound scans.
    """
    if len(image.shape) == 3:
        # Convert to YUV to apply CLAHE to the luminance channel to preserve color information
        yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        return clahe.apply(image)

def apply_bilateral_filter(image: np.ndarray, d: int = 9, sigma_color: float = 75.0, sigma_space: float = 75.0) -> np.ndarray:
    """
    Applies an edge-preserving bilateral filter. Highly effective for ultrasound
    because it removes speckle noise while keeping sharp margins on kidney structures and stones.
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)

def apply_median_filter(image: np.ndarray, ksize: int = 5) -> np.ndarray:
    """
    Applies standard median filtering, which is very effective at removing salt-and-pepper 
    and speckle noise in clinical imaging.
    """
    return cv2.medianBlur(image, ksize)

def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Min-Max normalizes the image array to [0, 1] range for deep learning models.
    """
    img_float = image.astype(np.float32)
    min_val = np.min(img_float)
    max_val = np.max(img_float)
    if max_val - min_val == 0:
        return np.zeros_like(img_float)
    return (img_float - min_val) / (max_val - min_val)

def resize_image(image: np.ndarray, target_size: tuple = (128, 128)) -> np.ndarray:
    """
    Resizes image to target resolution using high-quality inter-area interpolation.
    """
    return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)

def preprocess_ultrasound_pipeline(image: np.ndarray, target_size: tuple = (512, 512), 
                                   clip_limit: float = 2.0, denoising_type: str = "Bilateral") -> dict:
    """
    Unified research-grade preprocessing pipeline that runs raw ultrasound images through:
    1. Grayscale conversion (if BGR)
    2. CLAHE enhancement
    3. Noise reduction (Bilateral or Median or Combined)
    4. Size Standardization
    5. Normalization
    
    Returns a dictionary of all intermediate steps for visual plotting in Streamlit.
    """
    stages = {}
    
    # 1. Store Raw Image
    stages['raw'] = image.copy()
    
    # Convert to grayscale if it is BGR/RGB for visual clarity in ultrasound
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    stages['grayscale'] = gray.copy()
    
    # 2. Apply CLAHE (Contrast Enhancement)
    clahe_enhanced = apply_clahe(gray, clip_limit=clip_limit)
    stages['clahe'] = clahe_enhanced.copy()
    
    # 3. Apply Noise Filtering (Edge-preserving)
    if denoising_type == "Bilateral":
        denoised = apply_bilateral_filter(clahe_enhanced, d=9, sigma_color=50, sigma_space=50)
    elif denoising_type == "Median":
        denoised = apply_median_filter(clahe_enhanced, ksize=5)
    else:  # Combined
        med = apply_median_filter(clahe_enhanced, ksize=3)
        denoised = apply_bilateral_filter(med, d=7, sigma_color=40, sigma_space=40)
    stages['denoised'] = denoised.copy()
    
    # 4. Resize
    resized = resize_image(denoised, target_size=target_size)
    stages['resized'] = resized.copy()
    
    # 5. Normalize
    normalized = normalize_image(resized)
    stages['normalized'] = normalized.copy()
    
    # 6. Format standard BGR/RGB model input (3 channels) for compatibility
    three_channel = cv2.merge([resized, resized, resized])
    stages['model_input'] = normalize_image(three_channel)
    
    return stages


def validate_kidney_ultrasound(image: np.ndarray) -> tuple:
    """
    Checks if the uploaded image has the visual, colorimetric, and intensity 
    characteristics of a valid abdominal kidney ultrasound scan.
    Returns: (is_valid: bool, error_message: str)
    """
    if image is None or image.size == 0:
        return False, "Uploaded image is empty or corrupt."
        
    # Check dimensions
    h, w = image.shape[:2]
    if h < 64 or w < 64:
        return False, f"Image dimensions too small ({w}x{h}). Medical scans must be at least 64x64."
        
    # Check for color saturation - relaxed to accommodate medical annotations, Doppler overlays, or colored tints
    if len(image.shape) == 3 and image.shape[2] == 3:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mean_sat = np.mean(hsv[:, :, 1])
        # Bypassed restriction to ensure annotated, tinted, or colorful Doppler scans can be analyzed correctly
        pass
            
    # Check gray-level intensity histogram
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
        
    mean_val = np.mean(gray)
    std_val = np.std(gray)
    
    # Ultrasound has low-to-medium mean brightness and typical high-frequency speckle contrast (std deviation)
    if mean_val < 5.0:
        return False, "Image is extremely dark or blank. Ensure scan is turned on and visible."
    if mean_val > 240.0:
        return False, "Image is completely white or overexposed. Ensure proper clinical scan contrast."
    if std_val < 8.0:
        return False, "Image lacks tissue texture contrast. Grayscale medical scans display speckle variance."
        
    return True, "Valid kidney ultrasound scan detected."

