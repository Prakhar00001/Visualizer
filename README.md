# Neural Network Gradient Flow Visualizer

An interactive educational app for exploring forward propagation, backward propagation, gradients, and optimization behavior across several neural network architectures.

## What this project includes
- Interactive Streamlit dashboard
- Five architecture modes: MLP, CNN, LSTM, Transformer, and ResNet
- Hook-based activation and gradient inspection
- Heatmaps and histograms for gradient and activation distributions
- A 3D loss-landscape renderer to study optimizer behavior

## Tech stack
- Python
- PyTorch
- Plotly
- Streamlit
- NumPy

## 1. Clone the repository
```bash
git clone <your-repo-url>
cd Visualizer
```

## 2. Create a virtual environment
On Windows:
```bash
py -3 -m venv .venv
.venv\Scripts\activate
```

On macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Launch the app
```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, typically:
```text
http://localhost:8501
```

## 5. Explore the dashboard
Use the sidebar to select:
- Architecture type
- Hidden size and depth
- Dropout and learning rate
- Batch size and number of steps

The dashboard will show:
- A forward/backward propagation flow diagram
- Gradient magnitude heatmaps
- Activation distribution plots
- A 3D loss landscape for parameter perturbation

## Deployment notes
This project is ready for cloud deployment on platforms such as Render, Railway, or Streamlit Community Cloud.

### Render example
1. Create a new Web Service
2. Connect this repository
3. Set the build command to:
```bash
pip install -r requirements.txt
```
4. Set the start command to:
```bash
streamlit run app.py --server.port=$PORT --server.headless=true
```

### Docker
```bash
docker build -t gradient-visualizer .
docker run -p 8501:8501 gradient-visualizer
```

## Project structure
```text
Visualizer/
├── app.py
├── requirements.txt
├── README.md
├── Dockerfile
├── Procfile
├── .streamlit/
└── src/
    └── visualizer/
        ├── __init__.py
        ├── models.py
        ├── training.py
        └── visualizations.py
```
