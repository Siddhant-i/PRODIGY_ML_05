
import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

model_data  = "model/food_model.keras"
calorie_food = "calorie_data.csv"

images_sec = "test.jpg"

food_class = ["pizza","hamburger","sushi","fried_rice","ice_cream","chicken_wings","pancakes","waffles","samosa","bibimbap","pasta","donuts"]

img_size = (224, 224)

def loadModel():
    if not os.path.exists(model_data):
        print("Model file not found at:", model_data)
        print("Please train the model first by running: python train_model.py")
        return None
    print("Loading model...")
    model = tf.keras.models.load_model(model_data)
    print("Model loaded!\n")
    return model

def loadCalorieData():
    if not os.path.exists(calorie_food):
        print("WARNING: calorie_data.csv not found, calorie info wont show")
        return None

    df = pd.read_csv(calorie_food)
    calorie_dict = {}
    for _, row in df.iterrows():
        calorie_dict[row["food_name"]] = {
            "cal_per_100g"  : row["calories_per_100g"],
            "serving_size_g": row["avg_serving_size_g"],
            "cal_per_serving": row["calories_per_serving"]
        }
    return calorie_dict

def preprocessImage(image_path):
    img = Image.open(image_path).convert("RGB")
    img = img.resize(img_size)
    img_array = np.array(img) / 255.0             # normalize to 0-1
    img_array = np.expand_dims(img_array, axis=0)  # add batch dimension
    return img_array


def predictFood(model, image_path, calorie_dict=None):
    print(f"Predicting food in image: {image_path}\n")

    img_array  = preprocessImage(image_path)
    predictions = model.predict(img_array, verbose=0)

    top3_indices = np.argsort(predictions[0])[::-1][:3]

    print("Results:")
    print("-"*40)
    best_food       = None
    best_confidence = 0

    for i, idx in enumerate(top3_indices):
        food_name  = food_class[idx]
        confidence = predictions[0][idx] * 100
        tag = "<-- Best Match" if i == 0 else ""
    print(f"  #{i+1}  {food_name:20s}  {confidence:.1f}%  {tag}")
    if i == 0:
            best_food       = food_name
            best_confidence = confidence
    print("-"*40)
    print()

    if calorie_dict and best_food in calorie_dict:
        info = calorie_dict[best_food]
        print(f"Calorie Information for{best_food.upper()}:")
        print(f"Calories per 100g: {info['cal_per_100g']} kcal")
        print(f"Avg Serving Size : {info['serving_size_g']}g")
        print(f"Calories per serving : {info['cal_per_serving']} kcal")
    else:
        print("(Calorie data not available for this food)")
    showResultImage(image_path, best_food, best_confidence)
    return best_food, best_confidence
def showResultImage(image_path, food_name, confidence):
    img = mpimg.imread(image_path)

    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.axis("off")
    plt.title(
        f"Predicted: {food_name.upper()}\nConfidence: {confidence:.1f}%",
        fontsize=14,
        color="green",
        fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig("prediction_result.png", dpi=100)
    plt.show()
    print("\nResult image saved as prediction_result.png")

def Main():
    import sys
    print("="*50)
    print("   FOOD IDENTIFIER + CALORIE ESTIMATOR")
    print("="*50)
    print()

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = images_sec
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        print(f"Please put a food image named 'test.jpg' in the project folder")
        print(f"OR run: python predict_food.py path/to/your/image.jpg")
        return
    model = loadModel()
    if model is None:
        return
    calorie_dict = loadCalorieData()
    predictFood(model, image_path, calorie_dict)
    
if __name__ == "__main__":
    Main()