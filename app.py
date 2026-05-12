from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import time
from disease_solutions import disease_solutions

app = Flask(__name__)

# Load model
model = load_model("../models/model.keras")
train_dir = "../data/train"
class_names = sorted(os.listdir(train_dir))

# Helper function to map predicted class to solution
def get_disease_solution(disease_class):
    formatted_name = disease_class.replace("___", " ").replace("_", " ").title().strip()
    for key in disease_solutions.keys():
        if key.lower() == formatted_name.lower():
            return disease_solutions[key]
    return None

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    solution = None
    confidence = None
    img_path = None
    detected_symptoms = []
    selected_language = "en"

    if request.method == "POST":
        file = request.files["file"]
        selected_language = request.form.get("language", "en")

        if file and file.filename != "":
            filename = str(int(time.time())) + "_" + file.filename
            img_path = os.path.join("static", filename)
            file.save(img_path)

            # Preprocess image
            img = image.load_img(img_path, target_size=(224,224))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Predict
            pred = model.predict(img_array)
            class_index = np.argmax(pred)
            disease_class = class_names[class_index]

            # Get solution and symptoms in selected language
            disease_info = get_disease_solution(disease_class)
            if disease_info:
                if selected_language in disease_info:
                    prediction = disease_info[selected_language]["name"]
                    solution = disease_info[selected_language]["solution"]
                    detected_symptoms = disease_info[selected_language].get("symptoms", [])
                else:
                    # Fallback to English if selected language not available
                    prediction = disease_info["en"]["name"]
                    solution = disease_info["en"]["solution"]
                    detected_symptoms = disease_info["en"].get("symptoms", [])
            else:
                prediction = disease_class.replace("_"," ").title()
                solution = "Solution not available in selected language."
                detected_symptoms = []

            confidence = round(np.max(pred) * 100, 2)

    return render_template("index.html",
                           prediction=prediction,
                           solution=solution,
                           confidence=confidence,
                           img_path=img_path,
                           detected_symptoms=detected_symptoms,
                           selected_language=selected_language)

if __name__ == "__main__":
    app.run(debug=True)


