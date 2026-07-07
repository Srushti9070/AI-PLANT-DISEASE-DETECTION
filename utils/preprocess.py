import cv2
import numpy as np
from PIL import Image
import os

def preprocess_image(image_path, target_size=(224, 224)):
    """
    Preprocess an image for model prediction
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target size for resizing (width, height)
    
    Returns:
        np.array: Preprocessed image array
    """
    # Read image using OpenCV
    img = cv2.imread(image_path)
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize image
    img = cv2.resize(img, target_size)
    
    # Normalize pixel values to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Expand dimensions to match model input
    img = np.expand_dims(img, axis=0)
    
    return img

def augment_image(image_path, target_size=(224, 224)):
    """
    Apply basic augmentation to an image
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target size for resizing (width, height)
    
    Returns:
        np.array: Augmented image array
    """
    # Read image using PIL
    img = Image.open(image_path)
    
    # Convert to RGB if needed
    if img.mode != 'RGB':
        img = img.convert('RGB')
    
    # Resize
    img = img.resize(target_size)
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Apply basic augmentation (random flip and rotation)
    if np.random.rand() > 0.5:
        img_array = np.fliplr(img_array)
    
    # Normalize
    img_array = img_array.astype(np.float32) / 255.0
    
    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def load_and_preprocess_image(image_path, target_size=(224, 224)):
    """
    Load and preprocess an image for prediction
    
    Args:
        image_path (str): Path to the image file
        target_size (tuple): Target size for resizing (width, height)
    
    Returns:
        np.array: Preprocessed image array
    """
    try:
        # Use OpenCV for preprocessing
        processed_img = preprocess_image(image_path, target_size)
        return processed_img
    except Exception as e:
        print(f"Error preprocessing image: {e}")
        return None