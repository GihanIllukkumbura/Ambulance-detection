# Ambulance Detection from Traffic Video

This project detects ambulances in uploaded vehicle traffic video clips. It uses OpenCV for video processing and a simple web interface for uploading and displaying the video with ambulance identification.

## Features

- Upload a video clip of vehicle traffic
- Display the video in a frame
- Identify and highlight ambulances in the video

## Setup

1. Create and activate a Python virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the app:
   ```powershell
   streamlit run app.py
   ```

## References

- [OpenCV](https://opencv.org/)
- [Streamlit](https://streamlit.io/)
- [Ambulance Detection Example (GitHub)](https://github.com/Aravindlivewire/Vehicle-Detection-and-Counting)

## Note

- The ambulance detection is based on color and text detection ("AMBULANCE") for simplicity. For more accurate results, consider using a pre-trained object detection model.
