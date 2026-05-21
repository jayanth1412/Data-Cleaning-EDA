import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

# Page Title
st.title("Titanic Data Cleaning & EDA Dashboard")

# Load Dataset
df = pd.read_csv("data/titanic.csv")


# DATA CLEANING


st.header("Data Cleaning")

# Missing Values Before
st.subheader("Missing Values Before Cleaning")
st.write(df.isnull().sum())

# Fill Missing Values
df["Age"] = df["Age"].fillna(df["Age"].median())

df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Drop Cabin Column
if "Cabin" in df.columns:
    df.drop("Cabin", axis=1, inplace=True)

# Missing Values After
st.subheader("Missing Values After Cleaning")
st.write(df.isnull().sum())

# Dataset Preview
st.subheader("Dataset Preview")
st.write(df.head())


# EDA SECTION


st.header("Exploratory Data Analysis")

# Survival Count
fig1 = px.histogram(
    df,
    x="Survived",
    color="Survived",
    title="Survival Count"
)

st.plotly_chart(fig1)

# Gender vs Survival
fig2 = px.histogram(
    df,
    x="Sex",
    color="Survived",
    barmode="group",
    title="Gender vs Survival"
)

st.plotly_chart(fig2)

# Passenger Class vs Survival
fig3 = px.histogram(
    df,
    x="Pclass",
    color="Survived",
    barmode="group",
    title="Passenger Class vs Survival"
)

st.plotly_chart(fig3)

# Age Distribution
fig4 = px.box(
    df,
    x="Survived",
    y="Age",
    color="Survived",
    title="Age Distribution by Survival"
)

st.plotly_chart(fig4)

# Fare Distribution
fig5 = px.scatter(
    df,
    x="Age",
    y="Fare",
    color="Survived",
    title="Age vs Fare"
)

st.plotly_chart(fig5)


# RELATIONSHIPS & TRENDS

st.header("Relationships & Trends")

# Correlation Heatmap
numeric_df = df.select_dtypes(include=['number'])

corr = numeric_df.corr()

fig, ax = plt.subplots(figsize=(10,6))

sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)

st.pyplot(fig)


# INSIGHTS

st.header("Key Insights")

st.write("""
1. Females had higher survival rates.
2. First class passengers survived more.
3. Higher fare passengers had better survival chances.
4. Younger passengers had slightly higher survival probability.
5. Strong relation exists between Fare and Passenger Class.
""")