import os
import shutil
import random
import numpy as np
import tensorflow as tf
from src.classification_efficientnet import train_classifier, evaluate_medical_model, plot_clinical_evaluations

# Set random seeds for reproducible splitting
random.seed(42)
np.random.seed(42)

def prepare_and_split_dataset_2(src_dir="dataset_2", dest_dir="dataset_2_split", split_ratios=(0.7, 0.15, 0.15)):
    """
    Splits the dataset_2 (containing 'stone' and 'normal') into a structured
    ImageDataGenerator folder:
      - dest_dir/train/stone
      - dest_dir/train/no_stone
      - dest_dir/val/stone
      - dest_dir/val/no_stone
      - dest_dir/test/stone
      - dest_dir/test/no_stone
    """
    print("==================================================")
    print(f"[*] DATASET SPLITTING: {src_dir} -> {dest_dir} (Ratios: {split_ratios})")
    print("==================================================")
    
    if not os.path.exists(src_dir):
        print(f"[-] Error: Source directory '{src_dir}' not found.")
        return False
        
    # Categories mapping ('normal' maps to 'no_stone' for pipeline alignment)
    categories = {
        'stone': 'stone',
        'normal': 'no_stone'
    }
    
    # Clean previous split directory if exists to start fresh
    if os.path.exists(dest_dir):
        print(f"[*] Cleaning existing split directory '{dest_dir}'...")
        shutil.rmtree(dest_dir)
        
    # Create new directories
    splits = ['train', 'val', 'test']
    for split in splits:
        for target_cat in categories.values():
            os.makedirs(os.path.join(dest_dir, split, target_cat), exist_ok=True)
            
    # Process each category
    for src_cat, target_cat in categories.items():
        src_path = os.path.join(src_dir, src_cat)
        if not os.path.exists(src_path):
            print(f"[-] Warning: Category folder '{src_path}' missing.")
            continue
            
        # Get list of images
        files = [f for f in os.listdir(src_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        random.shuffle(files)
        
        # Calculate split indices
        total_files = len(files)
        idx_train = int(total_files * split_ratios[0])
        idx_val = int(total_files * (split_ratios[0] + split_ratios[1]))
        
        train_files = files[:idx_train]
        val_files = files[idx_train:idx_val]
        test_files = files[idx_val:]
        
        print(f"[+] Category '{src_cat}': Total={total_files} | Train={len(train_files)} | Val={len(val_files)} | Test={len(test_files)}")
        
        # Copy Train Files
        for f in train_files:
            shutil.copy(
                os.path.join(src_path, f),
                os.path.join(dest_dir, 'train', target_cat, f)
            )
            
        # Copy Val Files
        for f in val_files:
            shutil.copy(
                os.path.join(src_path, f),
                os.path.join(dest_dir, 'val', target_cat, f)
            )
            
        # Copy Test Files
        for f in test_files:
            shutil.copy(
                os.path.join(src_path, f),
                os.path.join(dest_dir, 'test', target_cat, f)
            )
            
    print(f"[SUCCESS] Dataset split successfully in '{dest_dir}'!")
    print("==================================================\n")
    return True

def run_retraining_pipeline():
    # 1. Split the dataset_2
    dest_split_dir = "dataset_2_split"
    success = prepare_and_split_dataset_2(src_dir="dataset_2", dest_dir=dest_split_dir, split_ratios=(0.7, 0.15, 0.15))
    if not success:
        print("[-] Retraining pipeline terminated due to split errors.")
        return
        
    # 2. Start CPU-optimized training with ResNet152 backbone
    print("==================================================")
    # Use ResNet152 backbone and 512x512 input size as requested
    model_name = "ResNet152"
    epochs = 3
    batch_size = 16
    img_size = (512, 512)
    
    print(f"[*] TRAINING CONFIG: Backbone={model_name} | Epochs={epochs} | BatchSize={batch_size}")
    print("==================================================")
    
    model, history = train_classifier(
        dataset_dir=dest_split_dir,
        model_name=model_name,
        batch_size=batch_size,
        epochs=epochs,
        img_size=img_size
    )
    
    # 3. Save the newly trained model directly to active dashboard weights file
    best_weights_source = f"kidney_stone_{model_name.lower()}_best.h5"
    target_weights = "kidney_stone_model.h5"
    
    if os.path.exists(best_weights_source):
        # Overwrite the old weights
        shutil.copy(best_weights_source, target_weights)
        print(f"[SUCCESS] Overwrote active classifier weights '{target_weights}' with newly trained model!")
    else:
        # Fallback save direct weights if callback didn't trigger
        model.save(target_weights)
        print(f"[SUCCESS] Saved direct model weights to '{target_weights}'!")
        
    # 4. Generate new clinical evaluation graphs and charts
    print("\n==================================================")
    print("[*] GENERATING CLINICAL METRICS & CURVES")
    print("==================================================")
    metrics = evaluate_medical_model(model, dataset_dir=dest_split_dir, img_size=img_size)
    plot_clinical_evaluations(metrics, save_dir=".")
    
    print("\n==================================================")
    print("[SUCCESS] PIPELINE COMPLETELY RETRAINED AND UPDATED!")
    print("  The Streamlit dashboard has been successfully synchronized.")
    print("==================================================")

if __name__ == "__main__":
    run_retraining_pipeline()
