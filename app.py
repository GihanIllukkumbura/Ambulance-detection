import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from ultralytics import YOLO

# Try to import pytesseract for text detection
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

# Load YOLO model
@st.cache_resource
def load_yolo_model():
    """Load YOLO model for vehicle detection"""
    try:
        model = YOLO('yolov8n.pt')  # Download and load YOLOv8 nano model
        return model
    except Exception as e:
        st.error(f"Failed to load YOLO model: {e}")
        return None

def is_ambulance(detection_box, frame, confidence):
    """
    Determine if a detected vehicle is likely an ambulance
    Uses multiple criteria: color, text, and vehicle type
    """
    x1, y1, x2, y2 = map(int, detection_box)
    
    # Extract the vehicle region
    vehicle_roi = frame[y1:y2, x1:x2]
    
    if vehicle_roi.size == 0:
        return False, 0
    
    ambulance_score = 0
    
    # 1. Color Analysis - look for white vehicles with red markings
    hsv_roi = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2HSV)
    
    # White color detection
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv_roi, lower_white, upper_white)
    white_ratio = cv2.countNonZero(white_mask) / (vehicle_roi.shape[0] * vehicle_roi.shape[1])
    
    # Red color detection (ambulance cross/text)
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    red_mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)
    red_mask = red_mask1 + red_mask2
    red_ratio = cv2.countNonZero(red_mask) / (vehicle_roi.shape[0] * vehicle_roi.shape[1])
    
    # Score based on colors
    if white_ratio > 0.3:  # Significant white area
        ambulance_score += 30
    if red_ratio > 0.05:   # Some red markings
        ambulance_score += 40
    
    # 2. Text Detection - look for "AMBULANCE" text
    if TESSERACT_AVAILABLE:
        try:
            gray_roi = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2GRAY)
            text = pytesseract.image_to_string(gray_roi, config='--psm 8')
            if any(word in text.upper() for word in ['AMBULANCE', 'EMERGENCY', 'MEDICAL']):
                ambulance_score += 50
        except:
            pass
    
    # 3. Vehicle shape analysis (ambulances are typically tall and boxy)
    height = y2 - y1
    width = x2 - x1
    aspect_ratio = height / width if width > 0 else 0
    
    if 0.8 <= aspect_ratio <= 1.5:  # Typical ambulance proportions
        ambulance_score += 20
    
    # 4. Size analysis (ambulances are usually medium to large vehicles)
    vehicle_area = (x2 - x1) * (y2 - y1)
    frame_area = frame.shape[0] * frame.shape[1]
    size_ratio = vehicle_area / frame_area
    
    if 0.02 <= size_ratio <= 0.3:  # Reasonable size for ambulance in frame
        ambulance_score += 10
    
    # Return True if score is above threshold
    is_ambulance_detected = ambulance_score >= 60
    
    return is_ambulance_detected, ambulance_score

def detect_ambulance(frame, model):
    """Detect ambulances in the frame using YOLO + custom analysis"""
    if model is None:
        return frame
    
    try:
        # Run YOLO detection
        results = model(frame, verbose=False)
        
        ambulance_detections = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Get class and confidence
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    
                    # Check if it's a vehicle (car, truck, bus, etc.)
                    # YOLO classes: car=2, truck=7, bus=5
                    if cls in [2, 5, 7] and conf > 0.3:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        # Check if this vehicle is likely an ambulance
                        is_amb, score = is_ambulance([x1, y1, x2, y2], frame, conf)
                        
                        if is_amb:
                            ambulance_detections.append({
                                'bbox': [x1, y1, x2, y2],
                                'confidence': conf,
                                'score': score
                            })
        
        # Draw green boxes around detected ambulances
        for detection in ambulance_detections:
            x1, y1, x2, y2 = map(int, detection['bbox'])
            conf = detection['confidence']
            score = detection['score']
            
            # Draw green bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            
            # Add label
            label = f'AMBULANCE {conf:.2f} (Score: {score})'
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return frame
        
    except Exception as e:
        st.error(f"YOLO detection error: {e}")
        # Fallback to simple color detection
        return fallback_color_detection(frame)

def fallback_color_detection(frame):
    """Simple fallback ambulance detection using color analysis"""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # White detection
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv, lower_white, upper_white)
    
    # Red detection
    lower_red1 = np.array([0, 50, 50])
    upper_red1 = np.array([10, 255, 255])
    lower_red2 = np.array([170, 50, 50])
    upper_red2 = np.array([180, 255, 255])
    red_mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    red_mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = red_mask1 + red_mask2
    
    # Check for ambulance-like colors
    white_pixels = cv2.countNonZero(white_mask)
    red_pixels = cv2.countNonZero(red_mask)
    
    if white_pixels > 8000 and red_pixels > 2000:
        # Find contours
        contours, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Get largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 1000:
                x, y, w, h = cv2.boundingRect(largest_contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)
                cv2.putText(frame, 'POSSIBLE AMBULANCE', (x, y - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    return frame

def main():
    st.title('🚑 Advanced Ambulance Detection in Traffic Video')
    st.markdown("### Powered by YOLO AI + Multi-criteria Analysis")
    
    # Load YOLO model
    with st.spinner('Loading AI detection model...'):
        model = load_yolo_model()
    
    if model is None:
        st.error("❌ Failed to load detection model. Please check your internet connection.")
        return
    
    st.success("✅ AI Model loaded successfully!")
    
    # Show detection capabilities
    st.info("""
    � **Detection Features:**
    - YOLO AI vehicle detection
    - Color analysis (white body + red markings)
    - Text recognition (AMBULANCE, EMERGENCY, MEDICAL)
    - Vehicle shape and size analysis
    - Multi-criteria scoring system
    """)
    
    uploaded_file = st.file_uploader('Upload a traffic video', type=['mp4', 'avi', 'mov', 'mkv'])
    
    if uploaded_file:
        st.success(f"✅ Uploaded: {uploaded_file.name} ({uploaded_file.size / 1024 / 1024:.1f} MB)")
        
        # Processing options
        col1, col2 = st.columns(2)
        with col1:
            process_every = st.selectbox("Process every N frames:", [1, 2, 3, 5], index=2)
        with col2:
            show_all_vehicles = st.checkbox("Show all detected vehicles", value=False)
        
        # Save uploaded file temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(uploaded_file.read())
        tfile.close()
        
        # Process video
        cap = cv2.VideoCapture(tfile.name)
        
        # Get video info
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        
        st.info(f"📹 Video: {total_frames} frames, {fps:.1f} FPS, {duration:.1f} seconds")
        
        # Create containers for display
        stframe = st.empty()
        progress_bar = st.progress(0)
        stats_container = st.container()
        
        frame_count = 0
        ambulance_detections = 0
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every nth frame for better performance
                if frame_count % process_every == 0:
                    # Detect ambulances
                    processed_frame = detect_ambulance(frame, model)
                    
                    # Count detections (simple check for green rectangles)
                    if not np.array_equal(frame, processed_frame):
                        ambulance_detections += 1
                    
                    # Convert to RGB for display
                    frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                    stframe.image(frame_rgb, channels='RGB', use_column_width=True)
                    
                    # Update progress
                    progress = frame_count / total_frames
                    progress_bar.progress(progress)
                
                frame_count += 1
                
                # Show stats
                if frame_count % (30 * process_every) == 0:  # Update every ~1 second
                    with stats_container:
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Frames Processed", f"{frame_count}/{total_frames}")
                        col2.metric("Ambulances Detected", ambulance_detections)
                        col3.metric("Progress", f"{progress*100:.1f}%")
                
        except Exception as e:
            st.error(f"Error processing video: {str(e)}")
        
        finally:
            cap.release()
            os.unlink(tfile.name)
            
            # Final statistics
            st.success("✅ Video processing completed!")
            with st.expander("📊 Final Results"):
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Frames", total_frames)
                col2.metric("Ambulance Detections", ambulance_detections)
                col3.metric("Detection Rate", f"{ambulance_detections/max(total_frames//process_every, 1)*100:.1f}%")

if __name__ == '__main__':
    main()
