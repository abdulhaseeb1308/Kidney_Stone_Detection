import os
from src.yolo26m_detector import prepare_yolo_dataset_structure, train_yolo_detector

def main():
    print("==================================================")
    print("[*] STARTING YOLO26m TRAINING PIPELINE")
    print("==================================================")
    
    # 1. Format YOLO dataset structure
    yaml_path = prepare_yolo_dataset_structure(src_dir="dataset_2_split", yolo_dir="yolo_dataset")
    
    # 2. Train detector
    print("\n[*] Starting YOLO training...")
    model, results = train_yolo_detector(yaml_path=yaml_path, epochs=3, imgsz=512)
    
    print("\n==================================================")
    print("[SUCCESS] YOLO26m DETECTOR TRAINING COMPLETED!")
    print("==================================================")

if __name__ == "__main__":
    main()
