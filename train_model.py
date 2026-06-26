import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

datafold ="dataset"
model_Save ="model/food_model.keras"
size_of_image= (224, 224)       # mobilenetv2 needs 224x224
batch_size = 32
Epochs = 20
learn_rate = 0.001

food_range = ["pizza","hamburger","sushi","fried_rice","ice_cream","chicken_wings","pancakes","waffles","samosa","bibimbap","pasta","donuts"]
num_classes = len(food_range)

def load_data():
    print("Loading training data...")
    train_datagen = ImageDataGenerator(
        rescale           = 1.0/255,
        rotation_range    = 20,
        width_shift_range = 0.2,
        height_shift_range= 0.2,
        shear_range       = 0.15,
        zoom_range        = 0.2,
        horizontal_flip   = True,
        fill_mode         = "nearest"
    )
    val_datagen = ImageDataGenerator(rescale=1.0/255)
    train_gen = train_datagen.flow_from_directory(
        os.path.join(datafold, "train"),
        target_size = size_of_image,
        batch_size  = batch_size,
        classes     = food_range,
        class_mode  = "categorical"
    )
    val_gen = val_datagen.flow_from_directory(
        os.path.join(datafold,"val"),
        target_size = size_of_image,
        batch_size = batch_size,
        classes = food_range,
        class_mode= "categorical"
    )
    print(f"Training images:{train_gen.samples}")
    print(f"Validation images: {val_gen.samples}")
    print(f"Classes found: {list(train_gen.class_indices.keys())}\n")
    
    return train_gen, val_gen

def build_model():
    print("Building model using MobileNetV2 (Transfer Learning)...")
    base_model = MobileNetV2(
        input_shape = (224, 224, 3),
        include_top = False,
        weights = "imagenet"  
    )
    
    base_model.trainable = False
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax")  # 12 food classes
    ])

    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=learn_rate),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"]
    )
    model.summary()
    return model, base_model

def train(model, base_model, train_gen, val_gen):
    print("\nPhase 1: Training only the new top layers...")
    
    checkpoint = ModelCheckpoint(
        model_Save,
        monitor = "val_accuracy",
        save_best_only= True,
        verbose = 1
    )
    early_stop = EarlyStopping(
        monitor = "val_accuracy",
        patienc = 5,
        restore_best_weights = True,
        verbose = 1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor = "val_loss",
        factor = 0.5,
        patience = 3,
        verbose  = 1
    )
    history1 = model.fit(
        train_gen,
        epochs          = 10,
        validation_data = val_gen,
        callbacks       = [checkpoint, early_stop, reduce_lr]
    )
    print("\nPhase 2: Fine-tuning last 30 layers of MobileNetV2...")
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss      = "categorical_crossentropy",
        metrics   = ["accuracy"]
    )

    history2 = model.fit(
        train_gen,
        epochs = Epochs,
        initial_epoch = len(history1.history["loss"]),
        validation_data = val_gen,
        callbacks = [checkpoint, early_stop, reduce_lr]
    )
    combined_history = {}
    for key in history1.history:
        combined_history[key] = history1.history[key] + history2.history[key]
    return combined_history

def save_history(history):
    import json
    with open("model/training_history.json", "w") as f:
        json.dump(history, f)
    print("\nTraining history saved to model/training_history.json")

def Main():
    print("="*55)
    print("   FOOD CALORIE CLASSIFIER - TRAINING")
    print("="*55)
    print()
    if not os.path.exists(os.path.join(datafold, "train")):
        print("ERROR: dataset/train folder not found!")
        print("Please run download_dataset.py first\n")
        return

    os.makedirs("model", exist_ok=True)

    train_gen, val_gen = load_data()
    model, base_model  = build_model()
    history            = train(model, base_model, train_gen, val_gen)
    save_history(history)
    print(f"\nModel saved to: {model_Save}")
    print("Training complete!")
    
if __name__ == "__main__":
    Main()