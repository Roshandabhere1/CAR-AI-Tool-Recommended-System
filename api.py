from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from detector import analyze_image
from recommender import recommend_tool
import logging

app = FastAPI(title="Car Crash Rescue Tool Recommender AI Demo")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logging.basicConfig(level=logging.INFO)

@app.get("/", response_class=HTMLResponse)
async def home():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Car Crash Rescue AI</title>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
            body {
                font-family: 'Inter', sans-serif;
                background: linear-gradient(135deg, #1f1c2c, #928DAB);
                color: #fff;
                margin: 0;
                padding: 0;
                min-height: 100vh;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: flex-start;
            }
            .header {
                text-align: center;
                padding: 40px 20px 20px;
            }
            .header h1 {
                font-size: 2.5rem;
                margin: 0;
                background: -webkit-linear-gradient(#ff7eb3, #ff758c);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .header p {
                color: #e2e8f0;
                font-size: 1.1rem;
                margin-top: 10px;
            }
            .container {
                display: flex;
                flex-direction: row;
                gap: 40px;
                width: 90%;
                max-width: 1200px;
                background: rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(10px);
                border-radius: 20px;
                padding: 30px;
                box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
                border: 1px solid rgba(255, 255, 255, 0.18);
            }
            .left-panel, .right-panel {
                flex: 1;
                display: flex;
                flex-direction: column;
                justify-content: center;
            }
            .upload-box {
                border: 2px dashed rgba(255, 255, 255, 0.5);
                border-radius: 15px;
                padding: 40px 20px;
                text-align: center;
                cursor: pointer;
                transition: all 0.3s ease;
            }
            .upload-box:hover {
                border-color: #ff758c;
                background: rgba(255, 117, 140, 0.1);
            }
            input[type="file"] {
                display: none;
            }
            .btn {
                background: linear-gradient(45deg, #ff758c, #ff7eb3);
                border: none;
                padding: 12px 30px;
                border-radius: 25px;
                color: white;
                font-weight: 600;
                font-size: 1rem;
                cursor: pointer;
                margin-top: 20px;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 15px rgba(255, 117, 140, 0.4);
            }
            .btn:disabled {
                background: #6c757d;
                cursor: not-allowed;
                transform: none;
                box-shadow: none;
            }
            #input-preview {
                max-width: 100%;
                border-radius: 10px;
                margin-top: 20px;
                display: none;
            }
            .result-card {
                background: rgba(0, 0, 0, 0.2);
                border-radius: 15px;
                padding: 20px;
                margin-top: 20px;
            }
            .result-card h3 {
                color: #ff7eb3;
                margin-top: 0;
            }
            #output-image {
                max-width: 100%;
                border-radius: 10px;
                display: none;
                margin-top: 15px;
            }
            .loader {
                border: 4px solid rgba(255, 255, 255, 0.3);
                border-top: 4px solid #ff7eb3;
                border-radius: 50%;
                width: 30px;
                height: 30px;
                animation: spin 1s linear infinite;
                margin: 20px auto;
                display: none;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            @media (max-width: 768px) {
                .container {
                    flex-direction: column;
                }
            }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Car Crash Rescue AI</h1>
            <p>Upload a photo of a crashed car to analyze damage and recommend rescue tools.</p>
        </div>

        <div class="container">
            <div class="left-panel">
                <div class="upload-box" onclick="document.getElementById('file-upload').click()">
                    <svg width="50" height="50" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-bottom: 10px; color: #ff7eb3;"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
                    <h3>Click or Drag Image Here</h3>
                    <p style="color: #ccc; font-size: 0.9rem;">Supports JPG, PNG, JPEG</p>
                </div>
                <input type="file" id="file-upload" accept="image/*" onchange="previewImage(event)">
                <img id="input-preview" alt="Input Preview">
                <button class="btn" id="analyze-btn" onclick="analyzeImage()" disabled>Analyze Image</button>
                <div class="loader" id="loader"></div>
            </div>

            <div class="right-panel">
                <div class="result-card" id="result-box" style="display: none;">
                    <h3>Analysis Result</h3>
                    <p><strong>Recommended Tool:</strong> <span id="rec-tool" style="color: #ffd700; font-size: 1.2rem; font-weight: bold;"></span></p>
                    <p><strong>Reason:</strong> <span id="rec-reason"></span></p>
                    <p><strong>Detected Damages:</strong> <span id="det-classes"></span></p>
                    <img id="output-image" alt="Annotated Output">
                </div>
            </div>
        </div>

        <script>
            let selectedFile = null;

            function previewImage(event) {
                selectedFile = event.target.files[0];
                if (selectedFile) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const img = document.getElementById('input-preview');
                        img.src = e.target.result;
                        img.style.display = 'block';
                        document.getElementById('analyze-btn').disabled = false;
                        document.getElementById('result-box').style.display = 'none';
                    };
                    reader.readAsDataURL(selectedFile);
                }
            }

            async function analyzeImage() {
                if (!selectedFile) return;

                const formData = new FormData();
                formData.append('file', selectedFile);

                document.getElementById('analyze-btn').disabled = true;
                document.getElementById('loader').style.display = 'block';
                document.getElementById('result-box').style.display = 'none';

                try {
                    const response = await fetch('/analyze', {
                        method: 'POST',
                        body: formData
                    });

                    if (!response.ok) {
                        throw new Error("Network response was not ok");
                    }

                    const data = await response.json();
                    
                    document.getElementById('rec-tool').innerText = data.recommendation.tool;
                    document.getElementById('rec-reason').innerText = data.recommendation.reason;
                    
                    // Display classes
                    let classesStr = data.detections.length > 0 ? [...new Set(data.detections)].join(", ") : "None";
                    document.getElementById('det-classes').innerText = classesStr;

                    const outImg = document.getElementById('output-image');
                    outImg.src = "data:image/jpeg;base64," + data.annotated_image;
                    outImg.style.display = 'block';

                    document.getElementById('result-box').style.display = 'block';

                } catch (error) {
                    console.error('Error:', error);
                    alert("Analysis failed. Check console for details.");
                } finally {
                    document.getElementById('analyze-btn').disabled = false;
                    document.getElementById('loader').style.display = 'none';
                }
            }
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

@app.post("/analyze")
async def analyze_endpoint(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        detections, annotated_b64 = analyze_image(image_bytes)
        recommendation = recommend_tool(detections)

        return JSONResponse({
            "detections": detections,
            "recommendation": recommendation,
            "annotated_image": annotated_b64
        })
    except Exception as e:
        logging.error(f"Error processing image: {str(e)}")
        return JSONResponse({"error": str(e)}, status_code=500)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
