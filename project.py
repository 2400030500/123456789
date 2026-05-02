test_img = data.astronaut()

gray = color.rgb2gray(test_img)
test_features = hog(gray).reshape(1, -1)

prediction = model.predict(test_features)
probabilities = model.predict_proba(test_features)

print("Predicted class:", prediction)
print("Probabilities:", probabilities)