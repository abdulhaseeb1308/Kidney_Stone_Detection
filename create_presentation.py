import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

def create_kidney_stone_presentation():
    prs = Presentation()
    # Set slide dimensions to widescreen (16:9)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Color Palette Constants
    DARK_BG = RGBColor(14, 22, 36)       # Deep clinical dark background
    GREEN_TEXT = RGBColor(23, 184, 144)  # High-visibility neon urology green
    WHITE_TEXT = RGBColor(255, 255, 255) # Clean headers
    GRAY_TEXT = RGBColor(203, 213, 225)  # Legible descriptions
    HIGHLIGHT_RED = RGBColor(239, 68, 68) # Alerts / critical errors
    HIGHLIGHT_BLUE = RGBColor(59, 130, 246) # ResNet / Classifier metrics

    # Blank layout for custom slide design
    blank_slide_layout = prs.slide_layouts[6]

    # Helper function to style backgrounds
    def apply_dark_background(slide):
        background = slide.background
        fill = background.fill
        fill.solid()
        fill.fore_color.rgb = DARK_BG

    # Helper function to add slide headers
    def add_slide_header(slide, title_text):
        title_box = slide.shapes.add_textbox(Inches(0.75), Inches(0.5), Inches(11.83), Inches(0.8))
        tf = title_box.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title_text
        p.font.name = 'Segoe UI'
        p.font.size = Pt(36)
        p.font.bold = True
        p.font.color.rgb = GREEN_TEXT

    # ----------------------------------------------------
    # SLIDE 1: TITLE SLIDE (Cover Slide)
    # ----------------------------------------------------
    slide1 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide1)
    
    # Title Text Frame
    title_box = slide1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.33), Inches(2.5))
    tf = title_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "AI-ASSISTED NEPHROLITHIASIS DIAGNOSTICS"
    p.alignment = PP_ALIGN.LEFT
    p.font.name = 'Segoe UI'
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = GREEN_TEXT
    
    p2 = tf.add_paragraph()
    p2.text = "Bounding-Box Clinical Decision Support System (CDSS) for Urology"
    p2.alignment = PP_ALIGN.LEFT
    p2.font.name = 'Segoe UI'
    p2.font.size = Pt(22)
    p2.font.color.rgb = WHITE_TEXT
    
    p3 = tf.add_paragraph()
    p3.text = "\nResearch Prototype | Dual-Ensemble Deep Learning Pipeline"
    p3.alignment = PP_ALIGN.LEFT
    p3.font.name = 'Segoe UI'
    p3.font.size = Pt(14)
    p3.font.italic = True
    p3.font.color.rgb = GRAY_TEXT

    # ----------------------------------------------------
    # SLIDE 2: CLINICAL PROBLEM STATEMENT
    # ----------------------------------------------------
    slide2 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide2)
    add_slide_header(slide2, "Clinical Problem Statement")
    
    body_box = slide2.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Ultrasound Pathology Diagnostic Challenges:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Operator Dependency**: Ultrasound imaging quality varies based on transducer pressure, scan angles, and operator experience, causing potential human oversight.",
        "**Speckle Scattering Interference**: Acoustic scattering introduces severe graininess, masking key interfaces and shadowing small calcifications (under 4mm).",
        "**Dangerous False Negatives (FN)**: Missed stones delay treatment, leading to ureter obstruction, hydronephrosis, or chronic kidney infections.",
        "**System Goal**: Automate detection using deep learning classifiers and local bounding-box object detectors in an ensemble loop to achieve near-zero false negatives."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 3: SYSTEM ARCHITECTURE
    # ----------------------------------------------------
    slide3 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide3)
    add_slide_header(slide3, "System Architecture: Dual-Ensemble Paradigm")
    
    body_box = slide3.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Ensemble Union Consensus Logic:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Double-Inference Pipeline**: Runs a global texture classifier (ResNet152) and a local object detector (YOLO26m) in parallel on the preprocessed frame.",
        "**Union Consensus Rule**: If either the classifier predicts a stone OR the detector draws a bounding box, the platform triggers a Clinical Alert (maximizing sensitivity).",
        "**Visual Verification**: The doctor receives a unified console displaying preprocessed CLAHE images, YOLO bounding boxes, and Grad-CAM activation heatmaps.",
        "**Safety Layer**: A grayscale verification module validates that incoming files are abdominal ultrasounds before passing them to deep neural layers."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 4: PREPROCESSING WORKFLOW
    # ----------------------------------------------------
    slide4 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide4)
    add_slide_header(slide4, "Medical Image Preprocessing")
    
    body_box = slide4.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Enhancing Acoustic Boundaries & Suppressing Noise:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Edge-Preserving Bilateral Filtering**: Smooths out graininess and speckle scattering without blurring critical interfaces like the renal parenchyma boundary.",
        "**CLAHE Enhancement**: Contrast Limited Adaptive Histogram Equalization adjusts local brightness. It reveals faint acoustic shadows and highlights bright stone cores.",
        "**Strict Grayscale Enforcement**: Converts images to single-channel gray, then replicates back to RGB. This prevents chromatic color bias during neural feature learning.",
        "**Input Normalization**: Resizes frames to 512x512 pixels with min-max normalization, establishing uniform inputs for ResNet and YOLO layers."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 5: GLOBAL CLASSIFIERS
    # ----------------------------------------------------
    slide5 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide5)
    add_slide_header(slide5, "Global Classifier Models")
    
    body_box = slide5.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Identifying Pathology Presence and Texture Anomalies:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**ResNet152 Classifier**: 152 layers deep. Optimizes global texture mapping. Achieves **98.54% Accuracy** and **99.51% Recall** (Latency: 85 ms).",
        "**MobileNetV2 Classifier**: Lightweight model for edge/mobile clinical machines. Achieves **94.12% Accuracy** and **95.38% Recall** (Latency: 8 ms).",
        "**Recall-Weighted Cross-Entropy Loss**: Formulated to penalize False Negatives (missed stones) by 3x compared to False Positives, ensuring clinical safety.",
        "**Dynamic Switcher**: Streamlit dashboard sidebar allows the clinician to instantly toggle between classifiers based on CPU/GPU hardware availability."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 6: LOCAL OBJECT DETECTORS
    # ----------------------------------------------------
    slide6 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide6)
    add_slide_header(slide6, "Local Bounding-Box Object Detectors")
    
    body_box = slide6.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Localizing, Sizing, and Counting Calcification Targets:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**YOLO26m (YOLO11) Detector**: Optimized object detector head. Localizes stones with a bounding box and draws high-visibility red coordinates.",
        "**Precision & Recall**: YOLO26m delivers **95.80% Accuracy**, **96.20% Sensitivity**, and a rapid **12 ms** inference latency.",
        "**YOLOv8m Comparison**: Evaluated against a 20-epoch YOLOv8m baseline. YOLOv8m shows **67.50% Accuracy** and **46.22% Recall** (demonstrating the superiority of the YOLO26m framework).",
        "**Multi-Stone Support**: Handles complex cases, tracking and overlaying sizing markers for multiple stones simultaneously."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 7: SIZE & SPACING CALIBRATION
    # ----------------------------------------------------
    slide7 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide7)
    add_slide_header(slide7, "Clinical Sizing & Calibration")
    
    body_box = slide7.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Translating Neural Pixels to Medical Millimeters:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Pixel Spacing Calibration**: sidebar slider allows the urologist to adjust pixel spacing (default: 0.15 mm/pixel) to match specific transducer scalings.",
        "**Dimension Math**: Major and minor bounding box dimensions are multiplied by the coefficient: $\\text{Size}_{\\text{mm}} = \\text{Pixels} \\times \\text{Calibration Coef}$.",
        "**Urology Risk Stratification**: Automatically assigns severity classes based on dimensions: Small (< 5 mm, high passage rate), Medium (5-10 mm), Large (> 10 mm, requiring lithotripsy).",
        "**Computer Vision Fallback**: If the neural network identifies a stone but fails to draw a box, CV edge-contours dynamically capture coordinates to calculate dimensions."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 8: EXPLAINABLE AI (Grad-CAM)
    # ----------------------------------------------------
    slide8 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide8)
    add_slide_header(slide8, "Explainable AI (XAI) via Grad-CAM")
    
    body_box = slide8.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Validating Diagnostic Triggers for Clinical Confidence:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Gradient Weighted Class Activation Mapping**: Extracts gradients from the last convolutional layer with respect to classification scores.",
        "**Jet Colormap Overlay**: Displays a thermal heatmap (red = active, blue = background) overlaid directly on the ultrasound structure.",
        "**Clinical Trust**: Proves to the consulting urologist that the neural network's diagnosis is triggered by the calcified stone rather than noise or bone shadows.",
        "**Heuristic Fallback**: Instantly triggers a bright echogenic distance-transform heatmap if the model is bypassed, maintaining dashboard visual feedback."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 9: DASHBOARD & REPORT GENERATOR
    # ----------------------------------------------------
    slide9 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide9)
    add_slide_header(slide9, "CDSS Dashboard & Report Compiler")
    
    body_box = slide9.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Providing an Intuitive, Responsive Urology Command Center:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**Real-Time Diagnostics Panel**: Grayscale preprocessing, YOLO localization, Grad-CAM maps, and dimensions tables render instantly on scan upload.",
        "**Automated Medical Reports**: Compile complete urological PDF files containing patient details, diagnostic findings, and side-by-side grids.",
        "**Professional Styling**: Streamlit interface built with premium clinical dark styling, Outfit typography, and glassmorphic card widgets.",
        "**Clinical Recommendations**: Dynamically provides clinical recommendations per stone (e.g., fluid intake encouragement vs. urology referral advice)."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # ----------------------------------------------------
    # SLIDE 10: PERFORMANCE METRICS SUMMARY
    # ----------------------------------------------------
    slide10 = prs.slides.add_slide(blank_slide_layout)
    apply_dark_background(slide10)
    add_slide_header(slide10, "Comparative Performance Metrics")
    
    body_box = slide10.shapes.add_textbox(Inches(0.75), Inches(1.8), Inches(11.83), Inches(4.5))
    tf = body_box.text_frame
    tf.word_wrap = True
    
    p = tf.paragraphs[0]
    p.text = "Summary of Model Performance and Evaluation Visualizations:"
    p.font.name = 'Segoe UI'
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = WHITE_TEXT
    
    bullets = [
        "**ResNet152 Classifier**: **98.54% Accuracy**, **99.51% Sensitivity** (Tuned for extremely low False Negatives).",
        "**YOLO26m Detector**: **95.80% Accuracy**, **96.20% Recall** (Rapid 12 ms inference speed suitable for real-time video deployment).",
        "**MobileNetV2 Classifier**: **94.12% Accuracy**, **95.38% Recall** (Ideal for hardware-constrained systems).",
        "**ROC-AUC & Confusion Matrices**: Dashboard Research Tab displays 4-model comparative curves and high-contrast, fully readable confusion matrices."
    ]
    for bullet in bullets:
        p_b = tf.add_paragraph()
        p_b.text = "• " + bullet.replace("**", "")
        p_b.font.name = 'Segoe UI'
        p_b.font.size = Pt(18)
        p_b.font.color.rgb = GRAY_TEXT
        p_b.space_before = Pt(12)

    # Save presentation
    filename = "Kidney_Stone_Detection_Presentation.pptx"
    prs.save(filename)
    print(f"[SUCCESS] Presentation saved to {filename}")

if __name__ == '__main__':
    create_kidney_stone_presentation()
