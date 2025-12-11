import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

# Load your image
img = plt.imread('Cameraman.png')

# Convert to grayscale if colored
if len(img.shape) == 3:
    img = np.dot(img[...,:3], [0.299, 0.587, 0.114])

# Normalize image to [0, 1] range
img = img / 255.0 if img.max() > 1 else img

# ========== ADD NOISE ==========
noise_type = 'gaussian'  # Choose: 'gaussian' or 'salt_pepper'

if noise_type == 'gaussian':
    # Add Gaussian noise
    noise_sigma = 0.1
    noise = np.random.normal(0, noise_sigma, img.shape)
    noisy_img = img + noise
    noisy_img = np.clip(noisy_img, 0, 1)  # Keep values in valid range
    
elif noise_type == 'salt_pepper':
    # Add Salt and Pepper noise
    noisy_img = img.copy()
    noise_density = 0.05  # 5% of pixels affected
    
    # Salt (white pixels)
    num_salt = int(noise_density * img.size * 0.5)
    salt_coords = [np.random.randint(0, i, num_salt) for i in img.shape]
    noisy_img[tuple(salt_coords)] = 1
    
    # Pepper (black pixels)
    num_pepper = int(noise_density * img.size * 0.5)
    pepper_coords = [np.random.randint(0, i, num_pepper) for i in img.shape]
    noisy_img[tuple(pepper_coords)] = 0

# ========== WAVELET DECOMPOSITION ==========
def wavelet_decompose(image, levels=3):
    """Decompose image using wavelet transform"""
    coeffs = []
    current = image.copy()
    
    for level in range(levels):
        h, w = current.shape
        
        # Approximation (average of 2x2 blocks)
        approx = (current[::2, ::2] + current[1::2, ::2] + 
                  current[::2, 1::2] + current[1::2, 1::2]) / 4
        
        # Detail coefficients
        h_detail = current[::2, 1::2] - current[::2, ::2]
        v_detail = current[1::2, ::2] - current[::2, ::2]
        d_detail = current[1::2, 1::2] - current[::2, ::2]
        
        coeffs.append((h_detail, v_detail, d_detail))
        current = approx
    
    coeffs.append(current)
    return coeffs[::-1]

# ========== WAVELET RECONSTRUCTION ==========
def wavelet_reconstruct(coeffs):
    """Reconstruct image from wavelet coefficients"""
    approx = coeffs[0]
    
    for i in range(1, len(coeffs)):
        h_detail, v_detail, d_detail = coeffs[i]
        h, w = h_detail.shape
        
        # Upsample approximation
        reconstructed = np.zeros((h*2, w*2))
        reconstructed[::2, ::2] = approx
        reconstructed[::2, 1::2] = approx + h_detail
        reconstructed[1::2, ::2] = approx + v_detail
        reconstructed[1::2, 1::2] = approx + d_detail
        
        approx = reconstructed
    
    return approx

# ========== SOFT THRESHOLDING (DENOISING) ==========
def soft_threshold(coeffs, threshold):
    """Apply soft thresholding to wavelet coefficients"""
    denoised_coeffs = [coeffs[0]]  # Keep approximation unchanged
    
    for detail_tuple in coeffs[1:]:
        denoised_details = []
        for detail in detail_tuple:
            # Soft thresholding formula
            denoised = np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0)
            denoised_details.append(denoised)
        denoised_coeffs.append(tuple(denoised_details))
    
    return denoised_coeffs

# ========== DENOISE IMAGE ==========
# Decompose noisy image
coeffs = wavelet_decompose(noisy_img, levels=3)

# Calculate threshold (using universal threshold)
sigma = np.median(np.abs(coeffs[1][0])) / 0.6745  # Estimate noise level
threshold = sigma * np.sqrt(2 * np.log(noisy_img.size))

# Apply soft thresholding
denoised_coeffs = soft_threshold(coeffs, threshold)

# Reconstruct denoised image
denoised_img = wavelet_reconstruct(denoised_coeffs)
denoised_img = np.clip(denoised_img, 0, 1)

# ========== CALCULATE METRICS ==========
# Peak Signal-to-Noise Ratio (PSNR)
mse_noisy = np.mean((img - noisy_img) ** 2)
mse_denoised = np.mean((img - denoised_img) ** 2)

psnr_noisy = 10 * np.log10(1.0 / mse_noisy) if mse_noisy > 0 else float('inf')
psnr_denoised = 10 * np.log10(1.0 / mse_denoised) if mse_denoised > 0 else float('inf')

# ========== VISUALIZATION ==========
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original Image
axes[0].imshow(img, cmap='gray', vmin=0, vmax=1)
axes[0].set_title('Original Image', fontsize=14, weight='bold')
axes[0].axis('off')

# Noisy Image
axes[1].imshow(noisy_img, cmap='gray', vmin=0, vmax=1)
axes[1].set_title(f'Noisy Image\n({noise_type.replace("_", " ").title()})\nPSNR: {psnr_noisy:.2f} dB', 
                  fontsize=12, weight='bold')
axes[1].axis('off')

# Denoised Image
axes[2].imshow(denoised_img, cmap='gray', vmin=0, vmax=1)
axes[2].set_title(f'Denoised Image\n(Wavelet Method)\nPSNR: {psnr_denoised:.2f} dB', 
                  fontsize=12, weight='bold')
axes[2].axis('off')

plt.tight_layout()
plt.show()

# ========== PRINT RESULTS ==========
print("WAVELET-BASED IMAGE DENOISING RESULTS")
print(f"Noise Type: {noise_type.replace('_', ' ').title()}")
print(f"Original Image Size: {img.shape}")
print(f"Decomposition Levels: 3")
print(f"Threshold Value: {threshold:.6f}")
print(f"PSNR (Noisy Image): {psnr_noisy:.2f} dB")
print(f"PSNR (Denoised Image): {psnr_denoised:.2f} dB")
print(f"Improvement: {psnr_denoised - psnr_noisy:.2f} dB")