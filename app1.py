from flask import Flask, render_template, request
import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

app = Flask(__name__)

# load trained model
model = load_model("leaf_model.h5")

# Disease names (same order as training folders)
classes = [
"tomato early blight leaf",
"tomato late blight leaf",
"tomato healthy leaf",

"apple black rot leaf",
"apple cedar apple rust leaf",
"apple healthy leaf",

"potato early blight leaf",
"potato late blight leaf",
"potato healthy leaf",

"grape black rot leaf",
"grape leaf blight disease",
"grape healthy leaf",

"corn rust leaf",
"corn leaf blight disease",
"corn healthy leaf",

"groundnut leaf spot disease",
"groundnut healthy leaf",

"Cotton_Leaf_Spot",
"Cotton_Healthy",

"Sorghum_Leaf_Spot",
"Sorghum_Healthy"
]

# Solutions and pesticides
disease_info = {

"tomato early blight leaf":
("Remove infected leaves and rotate crops.",
"Use Mancozeb fungicide"),

"tomato late blight leaf":
("Remove infected plants immediately.",
"Use Copper fungicide"),

"tomato healthy leaf":
("Plant is healthy.",
"No pesticide required"),

"apple black rot leaf":
("Remove infected fruits and leaves.",
"Use Captan fungicide"),

"apple cedar apple rust leaf":
("Prune infected branches.",
"Use Myclobutanil"),

"apple healthy leaf":
("Plant is healthy.",
"No pesticide required"),

"potato early blight leaf":
("Remove infected leaves.",
"Use Chlorothalonil"),

"potato late blight leaf":
("Destroy infected plants.",
"Use Copper fungicide"),

"potato healthy leaf":
("Plant is healthy.",
"No pesticide required")
}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["file"]

    filepath = os.path.join("static", file.filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224,224))
    img = image.img_to_array(img)/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    index = np.argmax(prediction)

    disease_name = classes[index]

    if disease_name in disease_info:
        solution, pesticide = disease_info[disease_name]
    else:
        solution = "No solution available"
        pesticide = "Consult agriculture expert"

    return render_template(
        "index.html",
        prediction=disease_name,
        solution=solution,
        pesticide=pesticide
    )

if __name__ == "__main__":
    app.run(debug=True)
