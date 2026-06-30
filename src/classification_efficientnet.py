import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB3, DenseNet121, MobileNetV2, ResNet152
from tensorflow.keras import layers, models, regularizers, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import seaborn as sns

# ----------------------------------------------------
# 1. MODEL BUILDER
# ----------------------------------------------------

def build_medical_classifier(model_name="EfficientNetB3", input_shape=(512, 512, 3), lr=1e-4) -> models.Sequential:
    """
    Builds a deep learning medical image classifier using pre-trained backbones
    with regularized top layers optimized to reduce false negatives.
    """
    print(f"Building classification model with backbone: {model_name}...")
    
    if model_name == "EfficientNetB3":
        base_model = EfficientNetB3(input_shape=input_shape, include_top=False, weights="imagenet")
    elif model_name == "DenseNet121":
        base_model = DenseNet121(input_shape=input_shape, include_top=False, weights="imagenet")
    elif model_name == "ResNet152":
        base_model = ResNet152(input_shape=input_shape, include_top=False, weights="imagenet")
    else:
        # High speed / lower GPU memory fallback
        base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights="imagenet")
        
    # Transfer learning: freeze the base feature extractor initially
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.4),
        layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(1e-4)),
        layers.Dropout(0.3),
        layers.Dense(1, activation='sigmoid')  # Binary classification: Stone vs No-Stone
    ])
    
    # Custom Adam optimizer with warm-up scale learning rate
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Recall(name='recall'), tf.keras.metrics.Precision(name='precision')]
    )
    
    return model


# ----------------------------------------------------
# 2. TRAINING PIPELINE & GENERATORS
# ----------------------------------------------------

def grayscale_to_rgb_preprocessor(img):
    """
    Converts input image to grayscale and replicates it to 3 channels.
    This ensures that color information is completely eliminated during training,
    forcing the model to learn exclusively from tissue textures and anatomical architecture.
    """
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    return np.stack([gray, gray, gray], axis=-1)

def train_classifier(dataset_dir="dataset_2_split", model_name="EfficientNetB3", batch_size=32, epochs=20, img_size=(512, 512)) -> tuple:
    """
    Trains the medical classifier on the ultrasound dataset, incorporating:
    - Absolute Grayscale enforcement to prevent color/chromatic bias
    - Ultrasound-specific data augmentation (rotation, zoom, horizontal flips)
    - Dynamic class weights (penalizing missed stones by 3x weight)
    - Learning rate reduction on plateau
    - Early stopping to prevent overfitting
    """
    train_dir = os.path.join(dataset_dir, 'train')
    val_dir = os.path.join(dataset_dir, 'val')
    
    # Ultrasound Data Augmentation with strict grayscale preprocessor
    train_datagen = ImageDataGenerator(
        preprocessing_function=grayscale_to_rgb_preprocessor,
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode='nearest'
    )
    
    val_datagen = ImageDataGenerator(
        preprocessing_function=grayscale_to_rgb_preprocessor,
        rescale=1./255
    )
    
    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True
    )
    
    val_gen = val_datagen.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False
    )
    
    # CALCULATE CLASS WEIGHTS TO PRIORITIZE RECALL (Reduce False Negatives)
    # Give the positive class (stone = 1) 3 times more weight to force model to learn high sensitivity
    class_weights = {0: 1.0, 1: 3.0}
    
    model = build_medical_classifier(model_name=model_name, input_shape=(img_size[0], img_size[1], 3))
    
    # Medical callbacks
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    lr_decay = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    checkpoint = ModelCheckpoint(
        filepath=f"kidney_stone_{model_name.lower()}_best.h5", 
        monitor='val_recall', 
        save_best_only=True, 
        mode='max'
    )
    
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=[early_stop, lr_decay, checkpoint]
    )
    
    return model, history


# ----------------------------------------------------
# 3. CLINICAL EVALUATION METRICS
# ----------------------------------------------------

def evaluate_medical_model(model, dataset_dir="dataset_2_split", img_size=(512, 512)) -> dict:
    """
    Computes comprehensive clinical metrics of the classifier including:
    Accuracy, Sensitivity/Recall, Specificity, F1-Score, ROC-AUC, and Confusion Matrix.
    """
    test_dir = os.path.join(dataset_dir, 'test')
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    val_gen = val_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=32,
        class_mode='binary',
        shuffle=False
    )
    
    # Get ground truth and predictions
    y_true = val_gen.classes
    y_probs = model.predict(val_gen).flatten()
    
    # Medical decision threshold tuning: set threshold at 0.35 instead of 0.5 to maximize recall
    tuned_threshold = 0.35
    y_pred = (y_probs >= tuned_threshold).astype(int)
    
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Clinical Metrics
    sensitivity = tp / (tp + fn)  # Recall
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp)
    f1 = 2 * (precision * sensitivity) / (precision + sensitivity)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    roc_auc = roc_auc_score(y_true, y_probs)
    
    print("\n--- CLINICAL MODEL DIAGNOSTICS REPORT ---")
    print(f"Accuracy:        {accuracy:.4f}")
    print(f"Recall (Sens):   {sensitivity:.4f}  <-- CRITICAL MEDICAL METRIC")
    print(f"Specificity:     {specificity:.4f}")
    print(f"Precision:       {precision:.4f}")
    print(f"F1-Score:        {f1:.4f}")
    print(f"ROC-AUC:         {roc_auc:.4f}")
    print(f"False Negatives: {fn} (Target: Extremely Low)")
    print(f"False Positives: {fp}")
    print("-----------------------------------------\n")
    
    metrics = {
        'accuracy': accuracy,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision': precision,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'y_true': y_true,
        'y_probs': y_probs,
        'y_pred': y_pred
    }
    
    return metrics

def plot_clinical_evaluations(metrics: dict, save_dir="."):
    """
    Plots and saves clinical confusion matrix and ROC curves for the research paper.
    """
    # 1. Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        metrics['confusion_matrix'], 
        annot=True, 
        fmt='d', 
        cmap='Blues', 
        xticklabels=['No Stone', 'Stone'], 
        yticklabels=['No Stone', 'Stone']
    )
    plt.title('Clinical Confusion Matrix (Tuned for Recall)')
    plt.xlabel('Model Prediction')
    plt.ylabel('Actual Clinical Diagnosis')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()
    
    # 2. Plot ROC-AUC Curve
    fpr, tpr, _ = roc_curve(metrics['y_true'], metrics['y_probs'])
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {metrics["roc_auc"]:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Recall / Sensitivity)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'roc_curve.png'))
    plt.close()
    print("Clinical ROC and Confusion Matrix plots saved successfully!")
