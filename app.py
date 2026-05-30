import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="Stacking Regressor App",
    layout="wide"
)

st.title("Stacking Regressor - Diabetes Prediction")

st.markdown("---")

data = load_diabetes()

X = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

y = pd.Series(
    data.target,
    name="Target"
)

df = pd.concat(
    [X, y],
    axis=1
)

st.sidebar.header("Navigation")

option = st.sidebar.selectbox(
    "Select Section",
    [
        "Dataset",
        "Visualization",
        "Model Training",
        "Prediction"
    ]
)

if option == "Dataset":
    st.subheader("Diabetes Dataset")
    st.dataframe(df.head())
    st.write("Shape of Dataset:", df.shape)
    st.write("Missing Values")
    st.write(df.isnull().sum())
    st.write("Statistical Summary")
    st.dataframe(df.describe())

elif option == "Visualization":
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )
    st.pyplot(fig)
    st.subheader("Feature Distribution")
    st.bar_chart(
        df.drop("Target", axis=1).mean()
    )

elif option == "Model Training":
    st.subheader("Stacking Regressor Training")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    estimators = [
        ("lr", LinearRegression()),
        ("dt", DecisionTreeRegressor(max_depth=5, random_state=42)),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42))
    ]

    stack_model = StackingRegressor(
        estimators=estimators,
        final_estimator=LinearRegression()
    )

    stack_model.fit(
        X_train_scaled,
        y_train
    )

    y_pred = stack_model.predict(
        X_test_scaled
    )

    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    mse = mean_squared_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        y_pred
    )

    st.write("MAE :", mae)
    st.write("MSE :", mse)
    st.write("RMSE :", rmse)
    st.write("R2 Score :", r2)

    fig2, ax2 = plt.subplots(figsize=(8, 5))

    ax2.scatter(
        y_test,
        y_pred
    )

    ax2.set_xlabel(
        "Actual Values"
    )

    ax2.set_ylabel(
        "Predicted Values"
    )

    ax2.set_title(
        "Actual vs Predicted"
    )

    st.pyplot(fig2)

elif option == "Prediction":

    st.subheader(
        "Predict Diabetes Progression"
    )

    age = st.number_input(
        "Age",
        value=0.05
    )

    sex = st.number_input(
        "Sex",
        value=0.05
    )

    bmi = st.number_input(
        "BMI",
        value=0.05
    )

    bp = st.number_input(
        "Blood Pressure",
        value=0.05
    )

    s1 = st.number_input(
        "S1",
        value=0.05
    )

    s2 = st.number_input(
        "S2",
        value=0.05
    )

    s3 = st.number_input(
        "S3",
        value=0.05
    )

    s4 = st.number_input(
        "S4",
        value=0.05
    )

    s5 = st.number_input(
        "S5",
        value=0.05
    )

    s6 = st.number_input(
        "S6",
        value=0.05
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    estimators = [
        ("lr", LinearRegression()),
        ("dt", DecisionTreeRegressor(max_depth=5, random_state=42)),
        ("rf", RandomForestRegressor(n_estimators=100, random_state=42))
    ]

    stack_model = StackingRegressor(
        estimators=estimators,
        final_estimator=LinearRegression()
    )

    stack_model.fit(
        X_train_scaled,
        y_train
    )

    if st.button("Predict"):

        input_data = np.array([[
            age,
            sex,
            bmi,
            bp,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6
        ]])

        input_scaled = scaler.transform(
            input_data
        )

        prediction = stack_model.predict(
            input_scaled
        )

        st.success(
            f"Predicted Value: {prediction[0]:.2f}"
        )