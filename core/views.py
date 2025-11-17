# core/views.py

import os
import io
import numpy as np
import tensorflow as tf
from django.shortcuts import render
from django.conf import settings
from PIL import Image

# 1. LOAD THE AI MODEL AND CLASS NAMES
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]


model_path = os.path.join(settings.BASE_DIR, 'plant_classifier.h5')
model = tf.keras.models.load_model(model_path)

def preprocess_image(image):
    img = image.resize((160, 160))
    img_array = tf.keras.utils.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    #img_array = (img_array / 127.5) - 1.0
    return img_array

def index(request):
    context = {'prediction':None, 'image':None}
    if request.method == 'POST':
        try:
            image_file = request.FILES['image']
            image = Image.open(io.BytesIO(image_file.read()))
            processed_image = preprocess_image(image)
            prediction_scores = model.predict(processed_image)
            predicted_index = np.argmax(prediction_scores[0])
            predicted_class_name = CLASS_NAMES[predicted_index]
            formatted_name = predicted_class_name.replace("___","-").replace("_"," ")
            context['prediction'] = formatted_name

        except Exception as e:
            context['prediction'] = f"Error processing image:{e}"
    return render(request, 'index.html' , context)
