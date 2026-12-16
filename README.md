# Kidney Stone Detection using MobileNetV2

Deep learning project for detecting kidney stones from CT scan images using TensorFlow and MobileNetV2.

## Features
- CT scan image classification
- Stone / Normal prediction
- Transfer Learning with MobileNetV2
- ROC, Confusion Matrix evaluation
- Grad-CAM visualization
- GUI support

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow

## Project Structure
- `src/config.py`
- `src/download_dataset.py`
- `src/reset_data.py`
- `src/check_data.py`
- `src/preprocess.py`
- `src/model.py`
- `src/train.py`
- `src/evaluate.py`
- `src/predict.py`
- `src/gui.py`

## Installation
```bash
pip install -r requirements.txt
```

## Download Dataset
```bash
python src/download_dataset.py
```

## Run Training
```bash
python src/train.py
```

## Run Evaluation
```bash
python src/evaluate.py
```

## Run Prediction / GUI
```bash
python src/predict.py path/to/ct_scan.jpg
python src/gui.py
```

## Results
- ROC-AUC: 0.916

## Author
Betha Venkata Gyaneswar
