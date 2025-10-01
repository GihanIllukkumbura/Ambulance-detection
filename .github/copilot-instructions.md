# Ambulance Detection Project

This project uses OpenCV and Streamlit to detect ambulances in uploaded traffic videos. It highlights frames where an ambulance is detected using simple OCR for the word 'AMBULANCE'.

## How to Run

1. Create and activate a virtual environment:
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

## Notes

- The detection is based on text recognition. For more robust detection, consider integrating a pre-trained object detection model.
- You may need to install Tesseract OCR separately and ensure it's in your system PATH.

## References

- https://github.com/Aravindlivewire/Vehicle-Detection-and-Counting
- https://docs.opencv.org/
- https://docs.streamlit.io/
