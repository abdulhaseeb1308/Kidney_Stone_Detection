import numpy as np

def estimate_stone_size(bbox_coords: list, pixel_spacing: float = 0.15) -> dict:
    """
    Estimates the physical size of a kidney stone (in mm) based on bounding box 
    coordinates [x1, y1, x2, y2] and pixel calibration spacing.
    
    Calibration spacing (mm/pixel) is derived from ultrasound depth markers.
    Default: 0.15 mm/pixel is standard for 5-10MHz abdominal convex transducers.
    """
    if not bbox_coords:
        return {
            'major_axis_mm': 0.0,
            'minor_axis_mm': 0.0,
            'area_mm2': 0.0,
            'severity': 'No Stone Detected',
            'recommendation': 'No action required. Annual preventative screening recommended.'
        }
        
    x1, y1, x2, y2 = bbox_coords
    
    # Calculate pixel dimensions
    width_pixels = abs(x2 - x1)
    height_pixels = abs(y2 - y1)
    
    # Major and minor axes in pixels
    major_axis_pixels = max(width_pixels, height_pixels)
    minor_axis_pixels = min(width_pixels, height_pixels)
    
    # Convert to physical mm units using spacing coefficient
    major_axis_mm = major_axis_pixels * pixel_spacing
    minor_axis_mm = minor_axis_pixels * pixel_spacing
    
    # Approximate elliptical surface area of the calcification
    area_mm2 = np.pi * (major_axis_mm / 2.0) * (minor_axis_mm / 2.0)
    
    # Determine Clinical Severity Risk Level and Medical Guidelines
    severity, recommendation = get_urological_recommendations(major_axis_mm)
    
    return {
        'major_axis_mm': round(major_axis_mm, 2),
        'minor_axis_mm': round(minor_axis_mm, 2),
        'area_mm2': round(area_mm2, 2),
        'severity': severity,
        'recommendation': recommendation
    }

def get_urological_recommendations(size_mm: float) -> tuple:
    """
    Classifies stone severity based on AUA (American Urological Association) 
    and EAU (European Association of Urology) clinical guidelines.
    """
    if size_mm < 4.0:
        severity = "Mild (Small Calcification)"
        recommendation = (
            "High probability (>90%) of spontaneous passage. "
            "Advise patient to increase daily oral hydration (3 liters/day of water). "
            "Strain urine to capture stone for chemical analysis. "
            "Provide oral analgesics (e.g., NSAIDs) for symptom control if needed. "
            "Routine outpatient follow-up in 4 weeks."
        )
    elif 4.0 <= size_mm <= 7.0:
        severity = "Moderate (Medium Obstructing Risk)"
        recommendation = (
            "Moderate probability of spontaneous passage. "
            "Recommend Medical Expulsive Therapy (MET) utilizing alpha-blockers "
            "(e.g., Tamsulosin 0.4mg daily) for up to 4 weeks to facilitate passage. "
            "Ensure close monitoring. Repeat ultrasound or low-dose CT if pain persists "
            "or to evaluate for secondary hydronephrosis (kidney swelling). "
            "Urologist referral recommended."
        )
    else:  # size_mm > 7.0
        severity = "Severe (High Obstructing / Large Stone)"
        recommendation = (
            "Very low probability of spontaneous passage (<20%). "
            "Urgent urological consultation required for active removal options: "
            "Extracorporeal Shock Wave Lithotripsy (ESWL), Ureteroscopy (URS), "
            "or Retrograde Intrarenal Surgery (RIRS). "
            "Monitor closely for signs of complete ureteral obstruction. "
            "RED FLAG WARNING: Patient should seek immediate emergency care if "
            "uncontrolled pain, fever, chills, hematuria (blood in urine), or "
            "nausea/vomiting occur (indicates septic obstructive pyelonephritis)."
        )
        
    return severity, recommendation


def estimate_all_stones(bboxes: list, img_height: int, img_width: int, pixel_spacing: float = 0.15) -> list:
    """
    Analyzes all detected bounding boxes to estimate size, location, severity,
    and urological recommendations for each stone separately.
    """
    stones_info = []
    if not bboxes:
        return stones_info
        
    for idx, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = bbox
        
        # Estimate size
        size_data = estimate_stone_size(bbox, pixel_spacing)
        
        # Estimate center coordinates
        y_center = (y1 + y2) / 2.0
        x_center = (x1 + x2) / 2.0
        
        # Determine clinical pole location based on vertical coordinates
        # Divide the height of the kidney scan into three zones: Upper Pole, Mid-Kidney, Lower Pole
        if y_center < 0.35 * img_height:
            location = "Upper Pole (Superior Cortex)"
        elif y_center > 0.65 * img_height:
            location = "Lower Pole (Inferior Cortex)"
        else:
            location = "Mid-Kidney / Hilar Region"
            
        # Determine lateral segments (Lateral, Medial, or Central segment)
        if x_center < 0.35 * img_width:
            lateral = "Lateral Segment"
        elif x_center > 0.65 * img_width:
            lateral = "Medial Segment"
        else:
            lateral = "Central Segment"
            
        full_location = f"{location} [{lateral}]"
        
        stones_info.append({
            'id': idx + 1,
            'bbox': bbox,
            'major_axis_mm': size_data['major_axis_mm'],
            'minor_axis_mm': size_data['minor_axis_mm'],
            'area_mm2': size_data['area_mm2'],
            'severity': size_data['severity'],
            'location': full_location,
            'recommendation': size_data['recommendation']
        })
        
    return stones_info

