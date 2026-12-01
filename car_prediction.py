#!/usr/bin/env python
# coding: utf-8

# In[30]:


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report


# In[24]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\car details v4.csv")
print("Data Set Loaded Successfully")
df.head()


# In[16]:


df.describe()


# In[17]:


df.shape


# In[18]:


df.isnull().sum()


# In[22]:


df.info()


# In[23]:


display(df.columns)


# In[27]:


sns.histplot(df["Make"])


# In[28]:


sns.boxplot(x="Price",y="Fuel Tank Capacity",data=df,color='navy')


# In[31]:


plt.figure(figsize=(8,5))

sns.boxplot(data=df,x="Price",y="Year",color='black')
plt.title("Car Price Details")
plt.xlabel("Car Model")
plt.ylabel("Price of the Car")
plt.show()


# In[32]:


sns.heatmap(df.corr(numeric_only=True))


# In[41]:


best_car=df.iloc[df['Price'].idxmax()]
print(best_car)


# In[47]:


top_cars=df.sort_values(
    by="Price",
    ascending=False
).head(20)

print(top_cars[['Make',"Year","Price","Fuel Tank Capacity"]])


# In[51]:


plt.figure(figsize=(12,6))
sns.barplot(
data=top_cars,
x="Price",
y="Make"
)
plt.title("Top 10 Most Expensive Used Cars")
plt.xlabel("selling Price")
plt.ylabel("Car Name")
plt.show()


# In[ ]:





# In[ ]:




