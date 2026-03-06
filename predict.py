Here's the full code:
```
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the model
model = load_model("leaf_model.h5")

# Classes list
classes = [ 
    "tomato early blight leaf", "tomato late blight leaf", "tomato healthy leaf", 
    "apple black rot leaf", "apple cedar apple rust leaf", "apple healthy leaf", 
    "potato early blight leaf", "potato late blight leaf", "potato healthy leaf", 
    "grape black rot leaf", "grape leaf blight disease", "grape healthy leaf", 
    "corn rust leaf", "corn leaf blight disease", "corn healthy leaf", 
    "groundnut leaf spot disease", "groundnut healthy leaf", 
    "Cotton_Leaf_Spot", "Cotton_Healthy", "Sorghum_Leaf_Spot", "Sorghum_Healthy"
]

# Load and preprocess image
img = image.load_img("test.jpg", target_size=(224,224))
img_array = image.img_to_array(img)/255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
index = np.argmax(prediction)
confidence = prediction[0][index]

print(f"Predicted Disease: {classes[index]} (Confidence: {confidence:.2f})")
```
Paste this in your script and run. If issues persist, we'll dig deeper 😊.
