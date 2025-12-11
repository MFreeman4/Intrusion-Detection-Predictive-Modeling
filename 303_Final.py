import numpy as np

from keras.utils import to_categorical
from keras.models import Sequential
from keras import Input
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D
from sklearn.metrics import accuracy_score, recall_score, precision_score
import pandas as pd
import matplotlib.pyplot as plt
from  scipy.stats import zscore
from scipy.spatial import KDTree
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout


df=pd.read_csv('intrusion_data.csv')


protocol_map = {"TCP": 0, "UDP": 1, "ICMP": 2}
encryption_map = {"AES": 0, "DES": 1}
browser_map = {"Chrome": 0, "Firefox": 1, "Edge": 2, "Safari": 3}

df['protocol_type_num'] = df['protocol_type'].map(protocol_map)
df['encryption_num'] = df['encryption_used'].map(encryption_map)
df['browser_num'] = df['browser_type'].map(browser_map)


df = df.dropna()
X = df.drop(columns=['attack_detected','session_id','protocol_type','encryption_used','browser_type'])
y = df['attack_detected']






groups = [df[df['attack_detected'] == status]['network_packet_size'] 
          for status in df['attack_detected'].unique()]
plt.figure(figsize=(6, 4))
plt.boxplot(groups, labels=df['attack_detected'].unique())
plt.title('Boxplot of network_packet_size by attack detected')
plt.xlabel("Attack Detected status")
plt.ylabel("Packet Size")
plt.tight_layout()
plt.show()


groups = [df[df['attack_detected'] == status]['login_attempts'] 
          for status in df['attack_detected'].unique()]
plt.figure(figsize=(6, 4))
plt.boxplot(groups, labels=df['attack_detected'].unique())
plt.title('Boxplot of login_attempt by attack detected')
plt.xlabel("Attack Detected status")
plt.ylabel("Login Attempts")
plt.tight_layout()
plt.show()


groups = [df[df['attack_detected'] == status]['session_duration'] 
          for status in df['attack_detected'].unique()]
plt.figure(figsize=(6, 4))
plt.boxplot(groups, labels=df['attack_detected'].unique())
plt.title('Boxplot of session_duration by attack detected')
plt.xlabel("Attack Detected status")
plt.ylabel("session_duration")
plt.tight_layout()
plt.show()


groups = [df[df['attack_detected'] == status]['ip_reputation_score'] 
          for status in df['attack_detected'].unique()]
plt.figure(figsize=(6, 4))
plt.boxplot(groups, labels=df['attack_detected'].unique())
plt.title('Boxplot of ip_reputation_score by attack detected')
plt.xlabel("Attack Detected status")
plt.ylabel("ip_reputation_score")
plt.tight_layout()
plt.show()


groups = [df[df['attack_detected'] == status]['failed_logins'] 
          for status in df['attack_detected'].unique()]
plt.figure(figsize=(6, 4))
plt.boxplot(groups, labels=df['attack_detected'].unique())
plt.title('Boxplot of failed_logins by attack detected')
plt.xlabel("Attack Detected status")
plt.ylabel("failed_logins")
plt.tight_layout()
plt.show()


means = df.groupby('attack_detected')['unusual_time_access'].mean()
plt.figure(figsize=(6, 4))
means.plot(kind='bar', color='salmon')
plt.title('Average unusual_time_access by Attack Detected')
plt.xlabel('Attack Detected status')
plt.ylabel('Average unusual_time_access')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()




means = df.groupby('attack_detected')['protocol_type_num'].mean()
plt.figure(figsize=(6, 4))
means.plot(kind='bar', color='salmon')
plt.title('Average protocol_type_num by Attack Detected')
plt.xlabel('Attack Detected status')
plt.ylabel('Average protocol_type_num')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

means = df.groupby('attack_detected')['browser_num'].mean()
plt.figure(figsize=(6, 4))
means.plot(kind='bar', color='salmon')
plt.title('Average browser_num by Attack Detected')
plt.xlabel('Attack Detected status')
plt.ylabel('Average browser_num')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


browsers = ["Chrome", "Safari", "Firefox", "Edge"]
counts = df["browser_type"].value_counts().reindex(browsers, fill_value=0)
plt.figure(figsize=(8, 5))
counts.plot(kind="bar", color=["blue", "orange", "red", "green"])
plt.title("Browser Occurrences")
plt.xlabel("Browser")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


encryp = ["DES", "AES"]
counts = df["encryption_used"].value_counts().reindex(encryp, fill_value=0)
plt.figure(figsize=(8, 5))
counts.plot(kind="bar", color=["blue", "orange"])
plt.title("Browser Occurrences")
plt.xlabel("Browser")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


proto = ["TCP", "UDP", "ICMP"]
counts = df["protocol_type"].value_counts().reindex(proto, fill_value=0)
plt.figure(figsize=(8, 5))
counts.plot(kind="bar", color=["blue", "orange", "red"])
plt.title("protocol_type Occurrences")
plt.xlabel("protocol_type")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


target_col ='attack_detected'

for col in df.select_dtypes(include='number').columns:
    if col != target_col:
        grouped_data = [df[df[target_col] == group][col] for group in df[target_col].unique()]
        
        plt.figure(figsize=(6, 4))
        plt.boxplot(grouped_data, labels=df[target_col].unique())
        plt.title(f'Boxplot of {col} by {target_col}')
        plt.xlabel(target_col)
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()
        
        
corr = df["attack_detected"].corr(df["browser_num"])
print("Browser correlation:", corr)

corr = df["attack_detected"].corr(df["network_packet_size"])
print("Packet Size correlation:", corr)

corr = df["attack_detected"].corr(df["protocol_type_num"])
print("Protocol Type correlation", corr)

corr = df["attack_detected"].corr(df["login_attempts"])
print("Login Attempts correlation:", corr)

corr = df["attack_detected"].corr(df["session_duration"])
print("Session Duration correlation:", corr)

corr = df["attack_detected"].corr(df["encryption_num"])
print("Encryption Type correlation:", corr)

corr = df["attack_detected"].corr(df["ip_reputation_score"])
print("Ip reputation correlation:", corr)

corr = df["attack_detected"].corr(df["failed_logins"])
print("Failed Logins correlation:", corr)
                
corr = df["attack_detected"].corr(df["unusual_time_access"])
print("Time accessed correlation:", corr)

corr = df["attack_detected"].corr(df["attack_detected"])
print("Time accessed correlation:", corr)






stratify=y

                
                                
X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
Model = RandomForestClassifier()
Model.fit(X_train,y_train)
y_pred = Model.predict(X_test)  
accuracy = accuracy_score(y_test,y_pred)
print(f"""The Accuracy : {accuracy * 100:.2f}%""")
print(classification_report(y_test,y_pred))


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
preds = model.predict(X_test)
y_pred = Model.predict(X_test) 
accuracy = accuracy_score(y_test,y_pred)
print(f"""The Accuracy : {accuracy * 100:.2f}%""")
print(classification_report(y_test,y_pred))









                                
X_train , X_test , y_train , y_test = train_test_split(X,y,test_size=0.3,random_state=42,stratify=y)
Model = RandomForestClassifier()
Model.fit(X_train,y_train)
y_pred = Model.predict(X_test)  
accuracy = accuracy_score(y_test,y_pred)
print(f"""The Accuracy : {accuracy * 100:.2f}%""")
print(classification_report(y_test,y_pred))
        
                
        
        

knn = KNeighborsClassifier(n_neighbors=5, metric="cosine", p=2)
knn.fit(X, y)
preds = knn.predict(X)
print("Training accuracy:", accuracy_score(y, preds))
print("Training recall:" , recall_score(y, preds))
print("Training precision:" , precision_score(y, preds))
acc= accuracy_score(y, preds)
prec= precision_score(y,preds)
rec= recall_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Kneighbors with Cosine Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()


knn = KNeighborsClassifier(n_neighbors=5, metric="manhattan", p=2)
knn.fit(X, y)
preds = knn.predict(X)
print("Training accuracy:", accuracy_score(y, preds))
print("Training recall:" , recall_score(y, preds))
print("Training precision:" , precision_score(y, preds))
acc= accuracy_score(y, preds)
prec= precision_score(y,preds)
rec= recall_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Kneighbors with Manhattan Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()



knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", p=2)
knn.fit(X, y)
preds = knn.predict(X)
print("Training accuracy:", accuracy_score(y, preds))
print("Training recall:" , recall_score(y, preds))
print("Training precision:" , precision_score(y, preds))
acc= accuracy_score(y, preds)
prec= precision_score(y,preds)
rec= recall_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Kneighbors with Euclidean Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()


X = df.drop(columns=['attack_detected','session_id','protocol_type','encryption_used','browser_type','browser_num', 'session_duration','encryption_num'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("Random Forests")
print(f"Accuracy : {accuracy_score(y_test, preds)}")
print(f"Precision: {precision_score(y_test, preds)}")
print(f"Recall   : {recall_score(y_test, preds)}")
acc= accuracy_score(y_test, preds)
prec= precision_score(y_test,preds)
rec= recall_score(y_test, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Random Forest Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()

corr = df["attack_detected"].corr(df["browser_num"])

print("Correlation:", corr)




X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("Decision Tree")
print(f"Accuracy : {accuracy_score(y_test, preds)}")
print(f"Precision: {precision_score(y_test, preds)}")
print(f"Recall   : {recall_score(y_test, preds)}")
acc= accuracy_score(y_test, preds)
prec= precision_score(y_test,preds)
rec= recall_score(y_test, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Decision Tree Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model= DecisionTreeClassifier(criterion='gini', ccp_alpha=0.0)
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("Decision Tree with criterion gini")
print(f"Accuracy : {accuracy_score(y_test, preds)}")
print(f"Precision: {precision_score(y_test, preds)}")
print(f"Recall   : {recall_score(y_test, preds)}")
acc= accuracy_score(y_test, preds)
prec= precision_score(y_test,preds)
rec= recall_score(y_test, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Decision Tree Performance with criterion gini")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()



X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model= DecisionTreeClassifier(criterion='entropy', ccp_alpha=0.0)
model.fit(X_train, y_train)
preds = model.predict(X_test)
print("Decision Tree with criterion entropy")
print(f"Accuracy : {accuracy_score(y_test, preds)}")
print(f"Precision: {precision_score(y_test, preds)}")
print(f"Recall   : {recall_score(y_test, preds)}")
acc= accuracy_score(y_test, preds)
prec= precision_score(y_test,preds)
rec= recall_score(y_test, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Decision Tree Performance with cirterion entropy")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()






model = SVC()
model.fit(X, y)
preds = model.predict(X)
print("SVM")
print("Accuracy :", accuracy_score(y, preds))
print("Precision:", precision_score(y, preds))
print("Recall   :", recall_score(y, preds))
prec= precision_score(y,preds)
rec= recall_score(y, preds)
acc= accuracy_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Kneighbors with Cosine Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()



model = GaussianNB()
model.fit(X, y)
preds = model.predict(X)
print("Naive Bayes")
print("Accuracy :", accuracy_score(y, preds))
print("Precision:", precision_score(y, preds))
print("Recall   :", recall_score(y, preds))
prec= precision_score(y,preds)
rec= recall_score(y, preds)
acc= accuracy_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Naive Bayes Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()

model = CategoricalNB()
model.fit(X, y)
preds = model.predict(X)
print("Naive Bayes")
print("Accuracy :", accuracy_score(y, preds))
print("Precision:", precision_score(y, preds))
print("Recall   :", recall_score(y, preds))
prec= precision_score(y,preds)
rec= recall_score(y, preds)
acc= accuracy_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("Naive Bayes Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()




model = MLPClassifier(max_iter=1000)
model.fit(X, y)
preds = model.predict(X)
print("MLP Neural Network")
print("Accuracy :", accuracy_score(y, preds))
print("Precision:", precision_score(y, preds))
print("Recall   :", recall_score(y, preds))
prec= precision_score(y,preds)
rec= recall_score(y, preds)
acc= accuracy_score(y, preds)
metrics=['Accuracy', 'Precision', 'Recall']
values= [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("MLP Neural Network Performance")
plt.ylabel('score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()




X_cnn = np.array(X).reshape(-1, X.shape[1], 1)  
y_cnn = np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X_cnn, y_cnn, test_size=0.3, random_state=0)
model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=64, kernel_size=3, activation='relu'),
    Flatten(),
    Dense(64, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)
y_pred = (model.predict(X_test) > 0.5).astype(int)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
print("CNN Relu Performance")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
metrics = ['Accuracy', 'Precision', 'Recall']
values = [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("CNN Relu Performance")
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()




X_cnn = np.array(X).reshape(-1, X.shape[1], 1)  
y_cnn = np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X_cnn, y_cnn, test_size=0.3, random_state=42)
model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='tanh', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=64, kernel_size=3, activation='tanh'),
    Flatten(),
    Dense(64, activation='tanh'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)
y_pred = (model.predict(X_test) > 0.5).astype(int)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
print("CNN Tanh Performance")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
metrics = ['Accuracy', 'Precision', 'Recall']
values = [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("CNN Tanh Performance")
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()



X_cnn = np.array(X).reshape(-1, X.shape[1], 1)  
y_cnn = np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X_cnn, y_cnn, test_size=0.3, random_state=42)
model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='sigmoid', input_shape=(X_train.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=64, kernel_size=3, activation='sigmoid'),
    Flatten(),
    Dense(64, activation='sigmoid'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')  
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=20, batch_size=32, validation_split=0.2)
y_pred = (model.predict(X_test) > 0.5).astype(int)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
print("CNN Sigmoid Performance")
print("Accuracy :", acc)
print("Precision:", prec)
print("Recall   :", rec)
metrics = ['Accuracy', 'Precision', 'Recall']
values = [acc, prec, rec]
plt.figure(figsize=(6,4))
plt.bar(metrics, values, color=['salmon', 'teal', 'gold'])
plt.title("CNN Sigmoid Performance")
plt.ylabel('Score')
plt.ylim(0,1)
plt.tight_layout()
plt.show()






        