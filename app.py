
import streamlit as st
import numpy as np
import pickle


model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Iris Flower Prediction App (ML + Streamlit)")

st.write("Enter the flower measurements to predict the species.")


sepal_length = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2)


input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])


scaled_data = scaler.transform(input_data)


if st.button("Predict"):
    pred = model.predict(scaled_data)[0]
    species = ["Setosa", "Versicolor", "Virginica"][pred]
    st.success(f"Predicted Species: **{species}**")

    st.balloons()

