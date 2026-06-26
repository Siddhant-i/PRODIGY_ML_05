# Food Calorie Recognition System

## Project Description
This project uses Deep Learning to recognize food items from images and estimate their calorie content. It is built using Python and TensorFlow.

## Features
- Recognizes food from an image
- Estimates calorie value
- Uses MobileNetV2 for classification
- Displays prediction confidence
- Saves the trained model
- Generates training graphs automatically

## Project Structure
Food_Calorie_Project/

│
├── dataset/
├── model/
│   └── food_model.keras
├── train_model.py
├── predict_food.py
├── make_dataset.py
├── graphs.py
├── calorie_data.csv
├── requirements.txt
├── README.md
└── test.jpg

Select or provide an image, and the program will display:
- Predicted Food Name
- Estimated Calories
- Prediction Confidence

## Technologies Used
- Python
- TensorFlow
- MobileNetV2
- NumPy
- Pandas
- Matplotlib
- Pillow
