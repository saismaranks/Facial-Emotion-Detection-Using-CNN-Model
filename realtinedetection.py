import cv2
from keras.models import model_from_json
import numpy as np
import csv
import time

# Load the pre-trained model
json_file = open("emotiondetector.json", "r")
model_json = json_file.read()
json_file.close()
model = model_from_json(model_json)
model.load_weights("emotiondetector.h5")

# Load the face cascade
haar_file = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
face_cascade = cv2.CascadeClassifier(haar_file)

# Define function to extract features
def extract_features(image):
    feature = np.array(image)
    feature = feature.reshape(1, 48, 48, 1)
    return feature / 255.0

# Open webcam
webcam = cv2.VideoCapture(0)

# Define emotion labels
labels = {0: 'angry', 1: 'disgust', 2: 'fear', 3: 'happy', 4: 'neutral', 5: 'sad', 6: 'surprise'}

# Open CSV file for writing
with open('emotions.csv', mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Timestamp', 'Emotion'])

    while True:
        # Read frame from webcam
        ret, frame = webcam.read()
        if not ret:
            break

        # Convert frame to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        try:
            # Iterate through detected faces
            for (x, y, w, h) in faces:
                # Extract face region
                face = gray[y:y+h, x:x+w]
                face = cv2.resize(face, (48, 48))

                # Extract features
                features = extract_features(face)

                # Make prediction
                pred = model.predict(features)
                emotion_label = labels[pred.argmax()]

                # Draw rectangle around face and display emotion label
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
                cv2.putText(frame, emotion_label, (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # Write to CSV
                writer.writerow([time.time(), emotion_label])

            # Display frame
            cv2.imshow("Output", frame)

            # Check for exit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        except cv2.error:
            pass

# Release webcam and close CSV file
webcam.release()
cv2.destroyAllWindows()