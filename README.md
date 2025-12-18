# Grievance Routing App

A web-based application that automatically routes public grievances to the appropriate government department using a fine-tuned T5 transformer model. Built with FastAPI, this project streamlines the process of handling citizen complaints by leveraging Natural Language Processing (NLP).

---

## Features

- **Automated Department Prediction:** Uses a trained T5 model to classify and route complaints.
- **User-Friendly Web Interface:** Simple, modern UI for submitting grievances.
- **Supports English & Hinglish:** Accepts complaints in both languages.
- **FastAPI Backend:** High-performance, easy-to-deploy Python backend.

---

## Demo

<img width="1898" height="964" alt="image" src="https://github.com/user-attachments/assets/0416fdf6-aa16-4b7e-bb18-7176c3505849" />


---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/Grievance_Routing_App.git
cd Grievance_Routing_App
```

### 2. Install Dependencies

It is recommended to use a virtual environment.

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Download/Place Model Files

Ensure the `model/` directory contains all necessary model files:
- `added_tokens.json`
- `config.json`
- `generation_config.json`
- `model.safetensors`
- `special_tokens_map.json`
- `spiece.model`
- `tokenizer_config.json`

> **Note:** The model files are not included in the repository due to size constraints. Place your fine-tuned T5 model files in the `model/` directory.

### 4. Run the Application

```bash
uvicorn app:app --reload
```

The app will be available at [http://127.0.0.1:8000](http://127.0.0.1:8000).

---

## Usage

1. Open the app in your browser.
2. Enter your complaint in the text area.
3. Submit to see the predicted department.

---

## Example Complaints

- No water supply since two days
- Street light not working near my house
- Kooda nahi uthaya gaya aaj
- Illegal construction going on in my area

---

## Project Structure

```
.
├── app.py
├── requirements.txt
├── model/
│   ├── added_tokens.json
│   ├── config.json
│   ├── generation_config.json
│   ├── model.safetensors
│   ├── special_tokens_map.json
│   ├── spiece.model
│   └── tokenizer_config.json
└── ...
```

---

## Requirements

- Python 3.8+
- torch
- transformers
- fastapi
- uvicorn

Install all dependencies using:

```bash
pip install -r requirements.txt
```

## NOT uploaded the model in repo because it becomes a very LARGE folder and created issue while uploading via both GUI and GIT

---

## License

This project is licensed under the MIT License.

---

## Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [PyTorch](https://pytorch.org/)

---

## Contact

For queries or contributions, please open an issue or contact [kpraveen1116@gmail.com](mailto:kpraveen1116@gmail.com).
