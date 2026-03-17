# Car Crash Rescue Tool Recommender AI

This project is a complete AI-powered system designed to analyze images of crashed cars, detect the types of damage, and recommend the appropriate rescue tools (e.g., Cutter, Spreader) needed for passenger extrication.

It includes a full machine learning pipeline from data splitting to model training, as well as a FastAPI backend with a sleek, responsive web interface for easy demonstration.

## Features
- **YOLOv8 Damage Detection**: Custom-trained object detection model to identify specific car damages (e.g., Front Damage, Glass Break, Door Damage).
- **Intelligent Tool Recommendation**: A rule-based recommender system that maps detected damage to necessary rescue tools.
- **FastAPI Backend**: A high-performance API that processes image uploads, runs inference, and returns recommendations with annotated images.
- **Beautiful Web Interface**: A modern, glassmorphism-styled UI demonstrating the AI model capabilities in real-time.
- **Complete Training Pipeline**: Scripts included for dataset splitting and 2-stage transfer learning using YOLOv8.

## Project Structure
- `api.py`: FastAPI application serving the web interface and the `/analyze` endpoint.
- `detector.py`: Logic for loading the YOLOv8 model (`best.pt`) and running inference on uploaded images.
- `recommender.py`: Business logic that determines which rescue tool is required based on YOLOv8 detections.
- `train_yolo.py`: Training script for fine-tuning the YOLOv8 model using a 2-stage transfer learning approach.
- `data_spliting.py`: Utility script to split raw images and labels into `train`, `valid`, and `test` directories.
- `requirements.txt`: Python package dependencies.
- `modal/`: Directory containing the trained model weights (`best.pt`) and `data.yaml`.

## Installation

1. **Clone the repository** (or navigate to the project directory):
   ```bash
   git clone https://github.com/Roshandabhere1/CAR-AI-Tool-Recommended-System.git
   cd "Machine Test "
   ```

2. **Install the dependencies**:
   Ensure you have Python installed, then install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Running the Web App

To start the API and the web interface:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```
Then, open your browser and navigate to `http://localhost:8000`. You can upload a car crash image, and the system will display the damaged areas, the recommended tool, and the reasoning.

### 2. Training the Model (Optional)

If you wish to train the model on your own data:
1. Make sure your data is formatted for YOLO and paths are correctly set. You can use `data_spliting.py` to organize your dataset.
2. Run the training script:
   ```bash
   python train_yolo.py
   ```
   *Note: This script requires a CUDA-enabled GPU for reasonable training times.*

## How the Recommendation Engine Works

1. **Inference**: The YOLOv8 model identifies damage classes (e.g., `Front Damage`, `Glass Brack`, `Right Door Damage`).
2. **Analysis**:
   - If severe structural damage or broken glass is detected, a **Cutter** is recommended.
   - If side damage (doors) is detected, a **Spreader** is recommended.
   - If only minor dents are detected or no major damage, **None** is recommended.

## License
Provided for demonstration and testing purposes.
