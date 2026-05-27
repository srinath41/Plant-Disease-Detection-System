from flask import Flask, render_template, request, send_from_directory
import cv2
import pickle
import joblib
import numpy as np
import json
from sklearn.svm import SVC
from keras.models import load_model

#load model
model_corn =load_model("AG_Corn.h5")
model_cotton =load_model("AG_COTTON.h5")
model_grape= load_model("AI_Grape.h5")
model_potato= load_model("AI_Potato.h5")
model_tomato= load_model("AI_Tomato.h5")

with open("treatment_suggestions.json", "r") as file:
    treatment_suggestions = json.load(file)

COUNT = 0
app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 1

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/leaf_detection')
def leaf_detection():
    return render_template('leaf_detection.html')

@app.route('/inputcotton')
def inputcotton():
    return render_template('prediction_cotton.html')


@app.route('/inputcorn')
def inputcorn():
    return render_template('prediction_Corn.html')

@app.route('/inputgrape')
def inputgrape():
    return render_template('prediction_Grape.html')

@app.route('/inputpotato')
def inputpotato():
    return render_template('prediction_potato.html')

@app.route('/inputtomato')
def inputtomato():
    return render_template('prediction_tomato.html')

@app.route('/input_crop_recommendation')
def input_crop_recommendation():
    return render_template('crop_recomdation.html')



@app.route('/data' , methods = ['POST','GET'])
def submit():
    if request.method == 'POST':
        name = request.form['name']
        phone = int(request.form['phone'])
        email = request.form['email']
        subject =request.form['subject']
        message =request.form['message']

        print("Name Of User:",name)
        print("Phone no:",phone)
        print("Email:",email)
        print("subject:",subject)
        print("message:",message)

        return render_template('index.html')
    
    else :
        return render_template('index.html')


@app.route('/predictioncotton',methods = ['POST'])
def predictioncotton():
    global COUNT
    img = request.files['image']

    img.save('static/img/{}.jpg'.format(COUNT))
    img_arr = cv2.imread('static/img/{}.jpg'.format(COUNT))

    img_arr = cv2.resize(img_arr, (224, 224))
    img_arr = img_arr / 255.0
    img_arr = img_arr.reshape(1, 224, 224, 3)
    predictions = model_cotton.predict(img_arr)
    prediction=np.argmax(predictions, axis=1)
    print(prediction[0])

    COUNT += 1
    classes = ['diseased cotton leaf', 'diseased cotton plant', 'fresh cotton leaf', 'fresh cotton plant']
    predicted_class = classes[prediction[0]]
    treatment = treatment_suggestions[predicted_class]

    return render_template('Output.html', data=[predicted_class, treatment])

@app.route('/predictioncorn', methods=['POST'])
def predictioncorn():
    global COUNT
    img = request.files['image']

    img.save('static/img/{}.jpg'.format(COUNT))
    img_arr = cv2.imread('static/img/{}.jpg'.format(COUNT))

    img_arr = cv2.resize(img_arr, (224, 224))
    img_arr = img_arr / 255.0
    img_arr = img_arr.reshape(1, 224, 224, 3)
    predictions = model_corn.predict(img_arr)
    prediction = np.argmax(predictions, axis=1)
    print(prediction[0])

    COUNT += 1
    classes = ['Blight', 'Common_Rust', 'Gray_Leaf_Spot', 'Healthy']
    predicted_class = classes[prediction[0]]
    treatment = treatment_suggestions[predicted_class]

    return render_template('Output.html', data=[predicted_class, treatment])

@app.route('/predictiongrape',methods = ['POST'])
def predictiongrape():
    global COUNT
    img = request.files['image']

    img.save('static/img/{}.jpg'.format(COUNT))
    img_arr = cv2.imread('static/img/{}.jpg'.format(COUNT))

    img_arr = cv2.resize(img_arr, (224, 224))
    img_arr = img_arr / 255.0
    img_arr = img_arr.reshape(1, 224, 224, 3)
    predictions = model_grape.predict(img_arr)
    prediction=np.argmax(predictions, axis=1)
    print(prediction[0])

    COUNT += 1
    classes = ['Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 'Grape___healthy']
    predicted_class = classes[prediction[0]]
    treatment = treatment_suggestions[predicted_class]

    return render_template('Output.html', data=[predicted_class, treatment])

@app.route('/predictionpotato',methods = ['POST'])
def predictionpotato():
    global COUNT
    img = request.files['image']

    img.save('static/img/{}.jpg'.format(COUNT))
    img_arr = cv2.imread('static/img/{}.jpg'.format(COUNT))

    img_arr = cv2.resize(img_arr, (224, 224))
    img_arr = img_arr / 255.0
    img_arr = img_arr.reshape(1, 224, 224, 3)
    predictions = model_potato.predict(img_arr)
    prediction=np.argmax(predictions, axis=1)
    print(prediction[0])

    COUNT += 1
    classes = ['Potato_Early_blight', 'Potato_Late_blight', 'Potato_healthy']
    predicted_class = classes[prediction[0]]
    treatment = treatment_suggestions[predicted_class]

    return render_template('Output.html', data=[predicted_class, treatment])

@app.route('/predictiontomato', methods=['POST'])
def predictiontomato():
    global COUNT
    img = request.files['image']

    img.save('static/img/{}.jpg'.format(COUNT))
    img_arr = cv2.imread('static/img/{}.jpg'.format(COUNT))

    img_arr = cv2.resize(img_arr, (224, 224))
    img_arr = img_arr / 255.0
    img_arr = img_arr.reshape(1, 224, 224, 3)
    predictions = model_tomato.predict(img_arr)
    prediction = np.argmax(predictions, axis=1)
    print(prediction[0])

    COUNT += 1
    classes = ['Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold', 'Septoria_leaf_spot', 'Spider_mites Two-spotted_spider_mite', 'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_mosaic_virus', 'Healthy']
    predicted_class = classes[prediction[0]]
    treatment = treatment_suggestions[predicted_class]

    return render_template('Output.html', data=[predicted_class, treatment])



@app.route('/load_img')
def load_img():
    global COUNT
    return send_from_directory('static/img', "{}.jpg".format(COUNT-1))


if __name__ == '__main__':
    app.run(debug=True)

