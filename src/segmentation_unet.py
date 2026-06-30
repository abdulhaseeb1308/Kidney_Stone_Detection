import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import cv2
import os

# ----------------------------------------------------
# 1. ARCHITECTURE DEFINITION: ATTENTION U-NET
# ----------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv2d -> BatchNorm2d -> ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class AttentionGate(nn.Module):
    """
    Oktay et al. Attention Gate module.
    Focuses structural attention on kidney shape and filters out speckle noise.
    """
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        # Gating signal conv
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # Skip connection conv (local feature map)
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        # Compatibility coefficient calculation
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        # Gating signal 'g' is upsampled to match dimensions of 'x'
        g_in = self.W_g(g)
        x_in = self.W_x(x)
        
        # Additive Attention mechanism
        sum_features = self.relu(g_in + x_in)
        attention_coefficients = self.psi(sum_features)
        
        # Element-wise multiplication back with skip connection
        return x * attention_coefficients


class AttentionUNet(nn.Module):
    """
    Attention U-Net Architecture for Medical Kidney Segmentation.
    """
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super().__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (Contracting Path)
        in_c = in_channels
        for feature in features:
            self.downs.append(DoubleConv(in_c, feature))
            in_c = feature

        # Bottleneck (Deep Representation)
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        # Decoder (Expanding Path with Attention Gates)
        self.attentions = nn.ModuleList()
        for idx, feature in enumerate(reversed(features)):
            # Upsample block
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
            # Attention gate at skip connection
            self.attentions.append(
                AttentionGate(F_g=feature, F_l=feature, F_int=feature // 2)
            )

        self.up_convs = nn.ModuleList()
        for feature in reversed(features):
            self.up_convs.append(DoubleConv(feature * 2, feature))

        # Final 1x1 Conv to produce segmentation mask
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        # Contracting Path
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        # Expanding Path with Skip Connection Attention
        for idx in range(len(self.ups)):
            # Upsample current feature map
            x = self.ups[idx](x)
            
            # Apply Attention Gate between current feature and contracting path features
            skip_connection = skip_connections[idx]
            attention_x = self.attentions[idx](g=x, x=skip_connection)
            
            # Concatenate and pass to double conv
            concat_x = torch.cat((attention_x, x), dim=1)
            x = self.up_convs[idx](concat_x)

        return torch.sigmoid(self.final_conv(x))


# ----------------------------------------------------
# 2. MEDICAL HYBRID LOSS FUNCTIONS
# ----------------------------------------------------

class DiceLoss(nn.Module):
    """
    Dice coefficient loss function (extremely robust to class imbalances in segmentation).
    """
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        predictions = predictions.view(-1)
        targets = targets.view(-1)
        
        intersection = (predictions * targets).sum()
        dice_score = (2. * intersection + self.smooth) / (predictions.sum() + targets.sum() + self.smooth)
        return 1 - dice_score


class BCEDiceLoss(nn.Module):
    """
    Combined BCE and Dice Loss.
    Combines pixel-level predictions (BCE) with structural shape boundaries (Dice).
    """
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCELoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight

    def forward(self, predictions, targets):
        bce_loss = self.bce(predictions, targets)
        dice_loss = self.dice(predictions, targets)
        return self.bce_weight * bce_loss + (1 - self.bce_weight) * dice_loss


# ----------------------------------------------------
# 3. MEDICAL SEGMENTATION DATASET & TRAINER
# ----------------------------------------------------

class KidneySegmentationDataset(Dataset):
    """
    Custom PyTorch Dataset for Kidney and Kidney Stone Segmentation.
    """
    def __init__(self, image_paths, mask_paths=None, transform=None, target_size=(128, 128)):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.target_size = target_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load raw image
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, self.target_size, interpolation=cv2.INTER_AREA)

        # Generate custom mask if ground truth is not explicitly available
        if self.mask_paths is not None and idx < len(self.mask_paths):
            mask_path = self.mask_paths[idx]
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        else:
            # Research Fallback: Generate structural contour-based simulation mask for kidney
            # Based on standard active contouring model for demonstration
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            blurred = cv2.GaussianBlur(gray, (7, 7), 0)
            # Ultrasound kidney boundaries are hypoechoic with hyperechoic central sinus
            _, mask = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)
            # Apply morphological opening to isolate kidney shape
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Normalize image to [0, 1]
        image = image.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0
        if len(mask.shape) == 2:
            mask = np.expand_dims(mask, axis=-1)

        # HWC to CHW format for PyTorch
        image = np.transpose(image, (2, 0, 1))
        mask = np.transpose(mask, (2, 0, 1))

        # Convert to tensor
        return torch.tensor(image), torch.tensor(mask)


class SegmentationTrainer:
    """
    Complete Pipeline Class to Train PyTorch Attention U-Net models.
    """
    def __init__(self, model=None, lr=1e-4, batch_size=16, epochs=25, device=None):
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model else AttentionUNet()
        self.model.to(self.device)
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        self.criterion = BCEDiceLoss()

    def train_epoch(self, dataloader):
        self.model.train()
        epoch_loss = 0
        dice_total = 0
        
        for images, masks in dataloader:
            images, masks = images.to(self.device), masks.to(self.device)
            
            # Forward
            predictions = self.model(images)
            loss = self.criterion(predictions, masks)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            
            # Dice calculation
            pred_binary = (predictions > 0.5).float()
            intersection = (pred_binary * masks).sum()
            dice = (2. * intersection + 1e-5) / (pred_binary.sum() + masks.sum() + 1e-5)
            dice_total += dice.item()

        return epoch_loss / len(dataloader), dice_total / len(dataloader)

    def validate(self, dataloader):
        self.model.eval()
        val_loss = 0
        dice_total = 0
        
        with torch.no_grad():
            for images, masks in dataloader:
                images, masks = images.to(self.device), masks.to(self.device)
                predictions = self.model(images)
                loss = self.criterion(predictions, masks)
                val_loss += loss.item()
                
                pred_binary = (predictions > 0.5).float()
                intersection = (pred_binary * masks).sum()
                dice = (2. * intersection + 1e-5) / (pred_binary.sum() + masks.sum() + 1e-5)
                dice_total += dice.item()

        return val_loss / len(dataloader), dice_total / len(dataloader)

    def fit(self, train_images, val_images, save_path="kidney_attention_unet.pth"):
        train_dataset = KidneySegmentationDataset(train_images)
        val_dataset = KidneySegmentationDataset(val_images)
        
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        best_dice = 0.0
        print(f"Starting Training on Device: {self.device}")
        
        for epoch in range(1, self.epochs + 1):
            train_loss, train_dice = self.train_epoch(train_loader)
            val_loss, val_dice = self.validate(val_loader)
            
            print(f"Epoch {epoch:02d}/{self.epochs:02d} | "
                  f"Train Loss: {train_loss:.4f}, Train Dice: {train_dice:.4f} | "
                  f"Val Loss: {val_loss:.4f}, Val Dice: {val_dice:.4f}")
            
            # Save Best Model weights
            if val_dice > best_dice:
                best_dice = val_dice
                torch.save(self.model.state_dict(), save_path)
                print(f"==> Saved New Best Model Weights with Validation Dice Score: {best_dice:.4f}")
                
        print("U-Net Training Pipeline Successfully Finalized!")
        return self.model
