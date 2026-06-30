import os
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

def generate_medical_report_pdf(patient_id: str, patient_age: int, scan_date: str,
                                classification_result: str, confidence: float,
                                stones_info: list,
                                output_pdf_path: str, preprocessed_img_path: str = None,
                                gradcam_img_path: str = None) -> bool:
    """
    Compiles deep learning diagnostic predictions, size calculations, and medical images
    into a professional-grade clinical urology report PDF using ReportLab.
    """
    try:
        # Create PDF document
        doc = SimpleDocTemplate(
            output_pdf_path,
            pagesize=letter,
            rightMargin=0.5 * inch,
            leftMargin=0.5 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch
        )
        
        story = []
        styles = getSampleStyleSheet()
        
        # 1. Custom Typography Styles (Premium Blue/Dark Palette)
        title_style = ParagraphStyle(
            name='ReportTitle',
            parent=styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=22,
            textColor=colors.HexColor('#1E3D59'),
            spaceAfter=12,
            alignment=1 # Center
        )
        
        section_style = ParagraphStyle(
            name='SectionHeading',
            parent=styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=14,
            textColor=colors.HexColor('#17B890'),
            spaceBefore=12,
            spaceAfter=6,
            borderColor=colors.HexColor('#E0E0E0'),
            borderWidth=1,
            borderPadding=4
        )
        
        body_style = ParagraphStyle(
            name='BodyTextCustom',
            parent=styles['BodyText'],
            fontName='Helvetica',
            fontSize=10,
            leading=14,
            textColor=colors.HexColor('#333333')
        )
        
        body_bold = ParagraphStyle(
            name='BodyTextBold',
            parent=body_style,
            fontName='Helvetica-Bold'
        )

        header_cell_style = ParagraphStyle(
            name='HeaderCell',
            parent=body_style,
            fontName='Helvetica-Bold',
            textColor=colors.white
        )

        # 2. Add Clinical Logo/Header Title
        story.append(Paragraph("AI-ASSISTED KIDNEY ULTRASOUND REPORT", title_style))
        story.append(Paragraph("Clinical Decision Support System (CDSS) for Nephrolithiasis Diagnostics", ParagraphStyle(
            name='Subtitle', parent=body_style, alignment=1, fontSize=11, textColor=colors.HexColor('#666666'), spaceAfter=15
        )))
        
        # Divider Line
        d_table = Table([[""]], colWidths=[7.5 * inch])
        d_table.setStyle(TableStyle([
            ('LINEBELOW', (0,0), (-1,-1), 2, colors.HexColor('#1E3D59')),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
        ]))
        story.append(d_table)
        story.append(Spacer(1, 10))

        # 3. Patient and Scan Demographics Table
        demographics_data = [
            [
                Paragraph("<b>Patient ID:</b>", body_style), Paragraph(patient_id, body_style),
                Paragraph("<b>Patient Age:</b>", body_style), Paragraph(f"{patient_age} Years", body_style)
            ],
            [
                Paragraph("<b>Scan Date:</b>", body_style), Paragraph(scan_date, body_style),
                Paragraph("<b>Report Generated:</b>", body_style), Paragraph(datetime.now().strftime("%Y-%m-%d %H:%M"), body_style)
            ]
        ]
        
        demo_table = Table(demographics_data, colWidths=[1.5 * inch, 2.25 * inch, 1.25 * inch, 2.5 * inch])
        demo_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F5F7FA')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#E0E0E0')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E0E0E0')),
            ('PADDING', (0,0), (-1,-1), 6),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(demo_table)
        story.append(Spacer(1, 15))

        # 4. Diagnostic Assessment Summary Table
        story.append(Paragraph("DIAGNOSTIC ASSESSMENT SUMMARY", section_style))
        
        # Determine status styling
        status_color = "#D32F2F" if classification_result.lower() == "stone detected" else "#2E7D32"
        status_html = f"<b><font color='{status_color}'>{classification_result.upper()}</font></b>"
        
        assessment_data = [
            [
                Paragraph("Clinical Status Summary", body_bold),
                Paragraph(status_html, body_style),
                Paragraph("Total Stones Detected", body_bold),
                Paragraph(str(len(stones_info)), body_style)
            ],
            [
                Paragraph("Ensemble Confidence", body_bold),
                Paragraph(f"{confidence * 100:.2f}%", body_style),
                Paragraph("Calculated Decision Pathway", body_bold),
                Paragraph("Neural Probability weight match", body_style)
            ]
        ]
        
        summary_table = Table(assessment_data, colWidths=[1.8 * inch, 2.0 * inch, 1.7 * inch, 2.0 * inch])
        summary_table.setStyle(TableStyle([
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#1E3D59')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E0E0E0')),
            ('ROWBACKGROUNDS', (0,0), (-1,-1), [colors.white, colors.HexColor('#F9FAFB')]),
            ('PADDING', (0,0), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(summary_table)
        story.append(Spacer(1, 12))

        # Separate Multi-Stone Specification Table
        story.append(Paragraph("INDIVIDUAL STONE ANALYSIS", ParagraphStyle(
            name='SubSectionHeading', parent=styles['Heading3'], fontName='Helvetica-Bold', fontSize=11, textColor=colors.HexColor('#1E3D59'), spaceAfter=5
        )))
        
        stone_table_data = [
            [
                Paragraph("Stone ID", header_cell_style), 
                Paragraph("Anatomical Location (Pole [Lateral])", header_cell_style), 
                Paragraph("Dimensions (Major x Minor)", header_cell_style), 
                Paragraph("Severity Classification", header_cell_style)
            ]
        ]
        
        if not stones_info:
            stone_table_data.append([
                Paragraph("N/A", body_style),
                Paragraph("No abnormal calcifications or echogenic targets found", body_style),
                Paragraph("0.0 &times; 0.0 mm", body_style),
                Paragraph("<b>No Stone Detected</b>", body_style)
            ])
        else:
            for stone in stones_info:
                stone_table_data.append([
                    Paragraph(f"<b>Stone #{stone['id']}</b>", body_bold),
                    Paragraph(stone['location'], body_style),
                    Paragraph(f"{stone['major_axis_mm']} &times; {stone['minor_axis_mm']} mm", body_style),
                    Paragraph(f"<b>{stone['severity']}</b>", body_style)
                ])
                
        stone_table = Table(stone_table_data, colWidths=[1.0 * inch, 3.2 * inch, 1.8 * inch, 1.5 * inch])
        stone_table.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E3D59')),
            ('BOX', (0,0), (-1,-1), 1, colors.HexColor('#1E3D59')),
            ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E0E0E0')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F9FAFB')]),
            ('PADDING', (0,0), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(stone_table)
        story.append(Spacer(1, 15))

        # 5. Medical Recommendations & Guidelines
        story.append(Paragraph("CLINICAL RECOMMENDATIONS & PROTOCOLS", section_style))
        
        if not stones_info:
            story.append(Paragraph("No action required. Annual preventative ultrasound screening is recommended.", body_style))
        else:
            for stone in stones_info:
                rec_text = f"<b>Stone #{stone['id']} ({stone['location']}):</b> {stone['recommendation']}"
                story.append(Paragraph(rec_text, body_style))
                story.append(Spacer(1, 8))
        story.append(Spacer(1, 15))

        # 6. Embedded Diagnostic Visuals (Grayscale Preprocessed vs Color Grad-CAM Heatmap)
        visuals_list = []
        
        # Preprocessed Gray image
        if preprocessed_img_path and os.path.exists(preprocessed_img_path):
            try:
                img_p = Image(preprocessed_img_path, width=3.3 * inch, height=3.3 * inch)
                visuals_list.append(img_p)
            except Exception as e:
                print(f"Error loading report preprocessed image: {e}")
                
        # Grad-CAM Heatmap image
        if gradcam_img_path and os.path.exists(gradcam_img_path):
            try:
                img_g = Image(gradcam_img_path, width=3.3 * inch, height=3.3 * inch)
                visuals_list.append(img_g)
            except Exception as e:
                print(f"Error loading report Grad-CAM image: {e}")
                
        if len(visuals_list) == 2:
            img_table = Table([[visuals_list[0], visuals_list[1]]], colWidths=[3.7 * inch, 3.7 * inch])
            img_table.setStyle(TableStyle([
                ('ALIGN', (0,0), (-1,-1), 'CENTER'),
                ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
                ('PADDING', (0,0), (-1,-1), 4),
            ]))
            
            # Keep visuals, labels, and signatures grouped together
            footer_block = []
            footer_block.append(Paragraph("DIAGNOSTIC VISUALS & EXPLAINABLE AI OVERLAY", section_style))
            footer_block.append(Paragraph("<i>Left: Edge-enhanced grayscale preprocessed scan | Right: Color-coded Grad-CAM neural diagnostic map</i>", ParagraphStyle(
                name='ImgCaption', parent=body_style, fontSize=8.5, textColor=colors.HexColor('#666666'), spaceAfter=8
            )))
            footer_block.append(img_table)
            
            # Add Medical Signature/Validation footer
            footer_block.append(Spacer(1, 20))
            sig_data = [
                [Paragraph("<b>Diagnostic Verification:</b>", body_style), Paragraph("<b>Clinical Approval Signature:</b>", body_style)],
                [Paragraph("AI-Assisted Urological CDSS Pipeline", body_style), Paragraph("___________________________, M.D.", body_style)],
                [Paragraph("Medical Software Version 1.0.0-Beta", body_style), Paragraph("Consulting Urologist / Radiologist", body_style)]
            ]
            sig_table = Table(sig_data, colWidths=[3.7 * inch, 3.7 * inch])
            sig_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('PADDING', (0,0), (-1,-1), 2),
            ]))
            footer_block.append(sig_table)
            
            story.append(KeepTogether(footer_block))
            
        else:
            # Fallback if no images: just print signature table directly
            story.append(Spacer(1, 20))
            sig_data = [
                [Paragraph("<b>Diagnostic Verification:</b>", body_style), Paragraph("<b>Clinical Approval Signature:</b>", body_style)],
                [Paragraph("AI-Assisted Urological CDSS Pipeline", body_style), Paragraph("___________________________, M.D.", body_style)],
                [Paragraph("Medical Software Version 1.0.0-Beta", body_style), Paragraph("Consulting Urologist / Radiologist", body_style)]
            ]
            sig_table = Table(sig_data, colWidths=[3.7 * inch, 3.7 * inch])
            sig_table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('PADDING', (0,0), (-1,-1), 2),
            ]))
            story.append(sig_table)

        # Build PDF
        doc.build(story)
        print(f"Medical Report compiled successfully as PDF: {output_pdf_path}")
        return True
    except Exception as e:
        print(f"Medical Report PDF builder encountered critical error: {e}")
        return False
