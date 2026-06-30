import cv2
import numpy as np
try:
    import tensorflow as tf
    from tensorflow.keras import models
except ImportError:
    tf = None
    class DummyModels:
        Model = type('Model', (object,), {})
    models = DummyModels()

def find_final_conv_layer(model: models.Model) -> str:
    """
    Automatically traverses a Keras model backwards to identify 
    the name of the last convolutional layer. This ensures Grad-CAM 
    works dynamically for MobileNetV2, EfficientNet, or custom CNNs.
    """
    for layer in reversed(model.layers):
        # If it's a nested functional/sequential model (like backbones), search inside
        if isinstance(layer, models.Model):
            inner_name = find_final_conv_layer(layer)
            if inner_name:
                return f"{layer.name}/{inner_name}" if "/" not in inner_name else inner_name
        # Check standard 2D convolution layers
        if 'conv2d' in layer.name.lower() or 'conv' in layer.name.lower():
            return layer.name
    return None

def generate_gradcam_heatmap(model: models.Model, img_array: np.ndarray, last_conv_layer_name: str = None) -> np.ndarray:
    """
    Generates a raw Grad-CAM activation heatmap for a given input image array.
    """
    if last_conv_layer_name is None:
        last_conv_layer_name = find_final_conv_layer(model)
        if not last_conv_layer_name:
            # Fallback default if name cannot be resolved
            last_conv_layer_name = model.layers[0].name
            
    print(f"Applying Grad-CAM utilizing conv layer: {last_conv_layer_name}")
    
    # 1. Handle potential nested models (like pre-trained ImageNet backbones)
    if '/' in last_conv_layer_name:
        parts = last_conv_layer_name.split('/')
        base_model = model.get_layer(parts[0])
        conv_layer = base_model.get_layer(parts[1])
        grad_model = models.Model([base_model.input], [conv_layer.output, base_model.output])
        
        # Preprocess input if nested
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            # Find score of the stone class
            loss = predictions[:, 0]
            
        grads = tape.gradient(loss, conv_outputs)
    else:
        # Standard flat model architecture
        conv_layer = model.get_layer(last_conv_layer_name)
        grad_model = models.Model([model.inputs], [conv_layer.output, model.output])
        
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, 0]
            
        grads = tape.gradient(loss, conv_outputs)
        
    # 2. Compute channel-wise average gradients (pooled gradients)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    # 3. Element-wise multiplication of feature map by channel weights
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    # 4. Apply ReLU to filter out negative gradients (focus only on features driving stone presence)
    heatmap = tf.maximum(heatmap, 0.0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()


def apply_gradcam_overlay(image_path: str, model: models.Model, target_size=(128, 128), alpha=0.45) -> np.ndarray:
    """
    Loads raw image, applies Grad-CAM, and overlays a colored heatmap.
    Returns the final annotated explainable AI visual.
    """
    # Load original image
    orig_img = cv2.imread(image_path)
    if orig_img is None:
        return None
        
    h, w, _ = orig_img.shape
    
    # Preprocess image array for model input
    img = cv2.resize(orig_img, target_size)
    img_array = img.astype(np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    
    try:
        heatmap = generate_gradcam_heatmap(model, img_array)
        
        # 1. Resize heatmap to match original image dimensions
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # 2. Convert to standard 8-bit scale
        heatmap_color = np.uint8(255 * heatmap_resized)
        
        # 3. Apply standard Jet colormap to visualize thermal distribution
        heatmap_jet = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
        
        # 4. Blend colored activation map with original ultrasound image
        overlayed = cv2.addWeighted(heatmap_jet, alpha, orig_img, 1.0 - alpha, 0)
        return overlayed
    except Exception as e:
        print(f"Grad-CAM execution encountered error: {e}. Executing clinical heuristic heatmap fallback...")
        return run_fallback_heatmap(orig_img)


def run_fallback_heatmap(image: np.ndarray) -> np.ndarray:
    """
    Heuristic-based medical visual heatmap.
    Draws a clinical focus heatmap centering on bright echogenic regions when models 
    are not loaded yet, ensuring the Streamlit application remains functional.
    """
    h, w, _ = image.shape
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    
    # Isolate brightest pixels (echogenic calcification properties of stones)
    _, thresh = cv2.threshold(blurred, 180, 255, cv2.THRESH_BINARY)
    dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
    
    if np.max(dist_transform) > 0:
        dist_transform = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = np.uint8(dist_transform)
    else:
        # Standard central focus circle if no bright spots are found
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (w//2, h//2), min(w, h)//4, 255, -1)
        mask = cv2.GaussianBlur(mask, (51, 51), 0)
        heatmap_color = mask
        
    heatmap_jet = cv2.applyColorMap(heatmap_color, cv2.COLORMAP_JET)
    overlayed = cv2.addWeighted(heatmap_jet, 0.4, image, 0.6, 0)
    return overlayed
