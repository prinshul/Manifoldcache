#!/usr/bin/env python3
"""
Script to calculate FID between real BraTS images and generated samples using RadImageNet features
"""

import os
import glob
import numpy as np
import torch
import nibabel as nib
from monai import transforms
import json
import warnings
import sys

# Prevent any torchaudio imports
sys.modules['torchaudio'] = None
os.environ['TORCH_DISABLE_AUDIO'] = '1'
warnings.filterwarnings("ignore")

def subtract_mean(x: torch.Tensor) -> torch.Tensor:
    mean = [0.406, 0.456, 0.485]
    x[:, 0, :, :] -= mean[0]
    x[:, 1, :, :] -= mean[1]
    x[:, 2, :, :] -= mean[2]
    return x

def spatial_average(x: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    return x.mean([2, 3], keepdim=keepdim)

def get_features(radnet, image):
    # If input has just 1 channel, repeat channel to have 3 channels
    if image.shape[1] == 1:
        image = image.repeat(1, 3, 1, 1)

    # Change order from 'RGB' to 'BGR'
    image = image[:, [2, 1, 0], ...]

    # Subtract mean used during training
    image = subtract_mean(image)

    # Get model outputs
    with torch.no_grad():
        feature_image = radnet.forward(image)
        # flattens the image spatially
        feature_image = spatial_average(feature_image, keepdim=False)

    return feature_image

def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    from scipy import linalg
    
    mu1 = mu1.cpu()
    mu2 = mu2.cpu()
    sigma1 = sigma1.cpu()
    sigma2 = sigma2.cpu()
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, \
        'Training and test mean vectors have different lengths'
    assert sigma1.shape == sigma2.shape, \
        'Training and test covariances have different dimensions'

    diff = mu1 - mu2

    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = ('fid calculation produces singular product; '
               'adding %s to diagonal of cov estimates') % eps
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return (diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)

def fid_from_feats(feats1, feats2):
    mu1, sig1 = feats1.mean(0), feats1.cov()
    mu2, sig2 = feats2.mean(0), feats2.cov()
    return frechet_distance(mu1, sig1, mu2, sig2)

def load_real_brats_images(real_data_path, num_images=20):
    """
    Load real BraTS images from the training directory
    """
    
    # Find all BraTS directories
    pattern = os.path.join(real_data_path, "BraTS2021_*")
    brats_dirs = glob.glob(pattern)
    
    if len(brats_dirs) == 0:
        raise ValueError(f"No BraTS directories found in {real_data_path} with pattern {pattern}")
    
    # Sort directories for reproducibility and take first num_images
    brats_dirs.sort()
    selected_dirs = brats_dirs[:num_images]
    
    print(f"Loading {len(selected_dirs)} real images from {real_data_path}")
    
    # Find flair images in each directory
    flair_files = []
    for brats_dir in selected_dirs:
        dir_name = os.path.basename(brats_dir)
        flair_pattern = os.path.join(brats_dir, f"{dir_name}_flair.nii.gz")
        if os.path.exists(flair_pattern):
            flair_files.append(flair_pattern)
            print(f"  - {os.path.basename(flair_pattern)}")
        else:
            print(f"  - WARNING: {flair_pattern} not found")
    
    if len(flair_files) == 0:
        raise ValueError(f"No flair images found")
    
    # Define preprocessing transforms (matching your training pipeline)
    transforms_list = transforms.Compose([
        transforms.LoadImage(image_only=True),
        transforms.EnsureChannelFirst(),
        transforms.Lambda(func=lambda x: x[0, :, :, :]),  # Select channel 0 (Flair)
        transforms.EnsureChannelFirst(channel_dim="no_channel"),
        transforms.EnsureType(dtype=torch.float32),
        transforms.Orientation(axcodes="RAS"),
        transforms.Spacing(pixdim=(2.4, 2.4, 2.2), mode="bilinear"),
        transforms.CenterSpatialCrop(roi_size=(96, 96, 64)),
        transforms.ScaleIntensityRangePercentiles(lower=0, upper=99.5, b_min=0, b_max=1),
    ])
    
    real_images = []
    for file_path in flair_files:
        print(f"Processing: {os.path.basename(file_path)}")
        image = transforms_list(file_path)
        
        # Ensure correct shape [1, H, W, D]
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        real_images.append(image)
    
    # Stack all images [N, 1, H, W, D]
    real_images = torch.stack(real_images, dim=0)
    print(f"Real images shape: {real_images.shape}")
    
    return real_images, flair_files

def load_generated_samples(generated_path):
    """
    Load generated samples from the outputs directory
    """
    
    # Try to load the raw tensor first
    tensor_path = os.path.join(generated_path, "synthetic_samples_tensor.pt")
    if os.path.exists(tensor_path):
        print(f"Loading generated samples from tensor: {tensor_path}")
        generated_images = torch.load(tensor_path, map_location='cpu')
        print(f"Generated images shape: {generated_images.shape}")
        return generated_images
    
    # Otherwise, load individual NIfTI files
    nifti_files = glob.glob(os.path.join(generated_path, "*.nii.gz"))
    if len(nifti_files) == 0:
        raise ValueError(f"No generated samples found in {generated_path}")
    
    # Sort files to ensure consistent ordering
    nifti_files.sort()
    print(f"Loading {len(nifti_files)} generated samples from NIfTI files:")
    for file in nifti_files:
        print(f"  - {os.path.basename(file)}")
    
    # Use same preprocessing as real images for fair comparison
    transforms_list = transforms.Compose([
        transforms.LoadImage(image_only=True),
        transforms.EnsureChannelFirst(),
        transforms.Lambda(func=lambda x: x[0, :, :, :]),  # Select channel 0
        transforms.EnsureChannelFirst(channel_dim="no_channel"),
        transforms.EnsureType(dtype=torch.float32),
        transforms.Orientation(axcodes="RAS"),
        transforms.Spacing(pixdim=(2.4, 2.4, 2.2), mode="bilinear"),
        transforms.CenterSpatialCrop(roi_size=(96, 96, 64)),
        transforms.ScaleIntensityRangePercentiles(lower=0, upper=99.5, b_min=0, b_max=1),
    ])
    
    generated_images = []
    for file_path in nifti_files:
        print(f"Processing: {os.path.basename(file_path)}")
        image = transforms_list(file_path)
        
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        generated_images.append(image)
    
    # Stack all images [N, 1, H, W, D]
    generated_images = torch.stack(generated_images, dim=0)
    print(f"Generated images shape: {generated_images.shape}")
    
    return generated_images

def extract_features_from_3d_volume(radnet, volume_3d, device='cuda'):
    """
    Extract features from a 3D volume by processing it slice by slice
    """
    # volume_3d shape: [1, H, W, D]
    volume_3d = volume_3d.squeeze(0)  # [H, W, D]
    depth = volume_3d.shape[2]
    
    features_list = []
    
    for slice_idx in range(depth):
        # Get 2D slice
        slice_2d = volume_3d[:, :, slice_idx]  # [H, W]
        
        # Add batch and channel dimensions for RadImageNet
        slice_tensor = slice_2d.unsqueeze(0).unsqueeze(0).to(device)  # [1, 1, H, W]
        
        # Extract features using RadImageNet
        slice_features = get_features(radnet, slice_tensor)  # [1, feature_dim]
        features_list.append(slice_features)
    
    # Average features across all slices
    volume_features = torch.stack(features_list, dim=0).mean(dim=0)  # [1, feature_dim]
    
    return volume_features

def main():
    # Paths
    real_data_path = "<PATH_TO_BRATS_DATA>/brats_21"
    generated_path = "<PATH_TO_GENERATED_OUTPUTS>/flair" 
    
    print("=" * 60)
    print("FID Calculation using RadImageNet features")
    print("=" * 60)
    
    # Load RadImageNet model
    print("Loading RadImageNet model...")
    try:
        radnet = torch.hub.load("Warvito/radimagenet-models", 
                               model="radimagenet_resnet50", 
                               verbose=False,
                               trust_repo=True)
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        radnet.to(device)
        radnet.eval()
        print(f"Model loaded on {device}")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None
    
    # Load real images (20 samples)
    print("\n1. Loading Real Images...")
    real_images, real_files = load_real_brats_images(real_data_path, num_images=20)
    
    # Load generated images (all available)
    print("\n2. Loading Generated Images...")
    generated_images = load_generated_samples(generated_path)
    
    # Extract features using RadImageNet
    print("\n3. Extracting features from real images...")
    real_features = []
    for i, real_vol in enumerate(real_images):
        print(f"  Processing real image {i+1}/{len(real_images)}")
        features = extract_features_from_3d_volume(radnet, real_vol, device)
        real_features.append(features)
    
    print("\n4. Extracting features from generated images...")
    generated_features = []
    for i, gen_vol in enumerate(generated_images):
        print(f"  Processing generated image {i+1}/{len(generated_images)}")
        features = extract_features_from_3d_volume(radnet, gen_vol, device)
        generated_features.append(features)
    
    # Stack features
    real_features = torch.vstack(real_features)
    generated_features = torch.vstack(generated_features)
    
    print(f"\nReal features shape: {real_features.shape}")
    print(f"Generated features shape: {generated_features.shape}")
    
    # Compute FID
    print("\n5. Computing FID...")
    fid_score = fid_from_feats(real_features, generated_features) 
    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Number of real samples: {real_images.shape[0]}")
    print(f"Number of generated samples: {generated_images.shape[0]}")
    print(f"Image dimensions: {real_images.shape[1:]}")
    print(f"Feature dimensions: {real_features.shape[1]}")
    print(f"FID Score: {fid_score.item():.4f}")
    
    # Save results
    results = {
        "fid_score": fid_score.item(),
        "num_real_samples": real_images.shape[0],
        "num_generated_samples": generated_images.shape[0],
        "image_shape": list(real_images.shape[1:]),
        "feature_dim": real_features.shape[1],
        "real_files_used": [os.path.basename(f) for f in real_files],
        "real_data_path": real_data_path,
        "generated_data_path": generated_path,
        "method": "RadImageNet_slice_average"
    }
    
    # # Save to JSON
    # output_file = os.path.join(generated_path, "fid_results_radimagenet.json")
    # with open(output_file, 'w') as f:
    #     json.dump(results, f, indent=2)
    
    # print(f"\nResults saved to: {output_file}")
    # print("=" * 60)
    
    return fid_score.item()

if __name__ == "__main__":
    fid_score = main()

