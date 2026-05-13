import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pycountry_convert as pc
import plotly.express as px

df = pd.read_csv("WHR2023.csv")
#print(df.info())

missing_health_df = df[df["Healthy life expectancy"].isnull()]
#print(missing_health_df.to_string())

df=df.dropna()
#print(df.isnull().sum())
