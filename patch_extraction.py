import cv2
import numpy as np

# ----------------------------
# 1. Tissue Mask
# ----------------------------
def get_tissue_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # Use saturation channel
    mask = hsv[:, :, 1] > 20
    
    mask = mask.astype(np.uint8)

    # Clean mask
    kernel = np.ones((7,7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


# ----------------------------
# 2. Patch Extraction
# ----------------------------
def extract_patches(image, mask, patch_size=256, threshold=0.5):
    
    patches = []
    coords = []

    H, W, _ = image.shape

    for y in range(0, H - patch_size + 1, patch_size):
        for x in range(0, W - patch_size + 1, patch_size):

            patch = image[y:y+patch_size, x:x+patch_size]
            patch_mask = mask[y:y+patch_size, x:x+patch_size]

            # Keep only if enough tissue
            if np.mean(patch_mask) >= threshold:
                patches.append(patch)
                coords.append((x, y))

    return patches, coords