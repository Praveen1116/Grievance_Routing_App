from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import uvicorn

# Load model
MODEL_PATH = "model"
device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = T5Tokenizer.from_pretrained(MODEL_PATH)
model = T5ForConditionalGeneration.from_pretrained(MODEL_PATH).to(device)

app = FastAPI(title="Public Grievance Routing System")

def predict_department(text: str):
    input_text = "complaint: " + text.lower()
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    with torch.no_grad():
        output = model.generate(**inputs, max_length=8)

    return tokenizer.decode(output[0], skip_special_tokens=True)

# HOME PAGE
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Public Grievance Portal</title>
        <style>
            body {
                margin: 0;
                min-height: 100vh;
                font-family: "Segoe UI", sans-serif;
                background: linear-gradient(135deg, #e6e6e6, #f2f2f2);
                display: flex;
                justify-content: center;
                align-items: center;
            }

            .container {
                width: 700px;
                padding: 30px;
                border-radius: 16px;
                background: rgba(255, 255, 255, 0.35);
                backdrop-filter: blur(14px);
                -webkit-backdrop-filter: blur(14px);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
            }

            h1 {
                text-align: center;
                margin-bottom: 10px;
                color: #2f4f2f;
            }

            p {
                text-align: center;
                color: #444;
                font-size: 14px;
            }

            .instructions {
                margin: 20px 0;
                padding: 15px;
                border-radius: 12px;
                background: rgba(255, 255, 255, 0.45);
                font-size: 14px;
            }

            textarea {
                width: 100%;
                height: 120px;
                padding: 15px;
                border-radius: 12px;
                border: none;
                resize: none;
                font-size: 15px;
                outline: none;
                background: rgba(255, 255, 255, 0.6);
                box-shadow: inset 0 2px 6px rgba(0, 0, 0, 0.1);
            }

            button {
                width: 100%;
                margin-top: 20px;
                padding: 12px;
                font-size: 16px;
                border: none;
                border-radius: 12px;
                background-color: #4f6f52;
                color: white;
                cursor: pointer;
            }

            button:hover {
                background-color: #3f5f42;
            }

            .examples {
                margin-top: 20px;
                font-size: 13px;
                color: #333;
            }

            .examples ul {
                padding-left: 18px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Public Grievance Routing Portal</h1>
            <p>Automatically routes citizen complaints to the correct department</p>

            <div class="instructions">
                <b>Instructions:</b>
                <ul>
                    <li>Write only <b>one main complaint</b> at a time</li>
                    <li>Use simple English or Hinglish</li>
                    <li>Avoid writing multiple problems in one message</li>
                </ul>
            </div>

            <form method="post" action="/predict">
                <textarea name="complaint" placeholder="Enter your complaint here..."></textarea>
                <button type="submit">Submit Grievance</button>
            </form>

            <div class="examples">
                <b>Example complaints:</b>
                <ul>
                    <li>No water supply since two days</li>
                    <li>Street light not working near my house</li>
                    <li>Kooda nahi uthaya gaya aaj</li>
                    <li>Illegal construction going on in my area</li>
                </ul>
            </div>
        </div>
    </body>
    </html>
    """


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

# PREDICTION PAGE
@app.post("/predict", response_class=HTMLResponse)
def predict(complaint: str = Form(...)):
    department = predict_department(complaint)

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Grievance Result</title>
        <style>
            body {{
                margin: 0;
                min-height: 100vh;
                font-family: "Segoe UI", sans-serif;
                background: linear-gradient(135deg, #e6e6e6, #f2f2f2);
                display: flex;
                justify-content: center;
                align-items: center;
            }}

            .container {{
                width: 600px;
                padding: 30px;
                border-radius: 16px;
                background: rgba(255, 255, 255, 0.35);
                backdrop-filter: blur(14px);
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.12);
            }}

            h2 {{
                color: #2f4f2f;
            }}

            .box {{
                margin-top: 15px;
                padding: 15px;
                border-radius: 12px;
                background: rgba(255, 255, 255, 0.6);
            }}

            .dept {{
                font-size: 22px;
                font-weight: bold;
                color: #3f5f42;
            }}

            a {{
                display: inline-block;
                margin-top: 20px;
                text-decoration: none;
                color: #3f5f42;
                font-weight: bold;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h2>Grievance Submitted</h2>

            <div class="box">
                <b>Your Complaint:</b>
                <p>{complaint}</p>
            </div>

            <div class="box">
                <b>Routed Department:</b>
                <div class="dept">{department}</div>
            </div>

            <a href="/">← Submit another grievance</a>
        </div>
    </body>
    </html>
    """
