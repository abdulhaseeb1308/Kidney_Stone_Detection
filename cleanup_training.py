import os
import shutil

def main():
    # Directories to delete
    dirs_to_delete = ["dataset_2_split", "yolo_dataset", "runs", "temp_assets"]
    # Files to delete
    files_to_delete = [
        "confusion_matrix.png", 
        "roc_curve.png",
        "kidney_stone_model.h5",
        "kidney_stone_resnet152_best.h5",
        "kidney_stone_mobilenetv2_best.h5"
    ]
    
    print("=== Clean-up Script for Retraining ===")
    
    # Delete directories
    for d in dirs_to_delete:
        if os.path.exists(d):
            try:
                shutil.rmtree(d)
                print(f"[+] Deleted directory: {d}")
            except Exception as e:
                print(f"[-] Error deleting directory {d}: {e}")
        else:
            print(f"[-] Directory does not exist: {d}")
            
    # Delete files
    for f in files_to_delete:
        if os.path.exists(f):
            try:
                os.remove(f)
                print(f"[+] Deleted file: {f}")
            except Exception as e:
                print(f"[-] Error deleting file {f}: {e}")
        else:
            print(f"[-] File does not exist: {f}")
            
    print("======================================")
    print("[SUCCESS] All training outputs and model weights cleared!")

if __name__ == "__main__":
    main()
