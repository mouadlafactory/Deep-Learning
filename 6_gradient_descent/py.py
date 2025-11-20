import numpy as np
import tensorflow as tf
from tensorflow import keras
import pandas as pd
from matplotlib import pyplot as plt
#%matplotlib inline


df = pd.read_csv("insurance_data.csv")
df.head()

# age,affordibility,bought_insurance
# 22,1,0
# 25,0,0
# 47,1,1
# 52,0,0
# 46,1,1


# Split train and test set
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df[['age','affordibility']],df.bought_insurance,test_size=0.2, random_state=25)

# Preprocessing: Scale the data so that both age and affordibility are in same scaling range
X_train_scaled = X_train.copy()
X_train_scaled['age'] = X_train_scaled['age'] / 100

X_test_scaled = X_test.copy()
X_test_scaled['age'] = X_test_scaled['age'] / 100

# model with one in the output layer and sigmoid activation function
model = keras.Sequential([
    keras.layers.Dense(1, input_shape=(2,), activation='sigmoid', kernel_initializer='ones', bias_initializer='zeros')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X_train_scaled, y_train, epochs=5000)

# Epoch 1/5000
# 1/1 [==============================] - 0s 1ms/step - loss: 0.7113 - accuracy: 0.5000
# Epoch 2/5000
# 1/1 [==============================] - 0s 999us/step - loss: 0.7110 - accuracy: 0.5000
# ......
# ......
# Epoch 4965/5000
# 1/1 [==============================] - 0s 1ms/step - loss: 0.4637 - accuracy: 0.9091
# Epoch 4966/5000
# 1/1 [==============================] - 0s 0s/step - loss: 0.4637 - accuracy: 0.9091
# Epoch 4967/5000
# 1/1 [==============================] - 0s 1ms/step - loss: 0.4637 - accuracy: 0.9091
# ...
# Epoch 4999/5000
# 1/1 [==============================] - 0s 0s/step - loss: 0.4631 - accuracy: 0.9091
# Epoch 5000/5000
# 1/1 [==============================] - 0s 0s/step - loss: 0.4631 - accuracy: 0.9091


# Evaluate the model on test set
model.evaluate(X_test_scaled,y_test)
# [0.35497748851776123, 1.0]


model.predict(X_test_scaled)
# array([[0.7054848 ],
#        [0.35569546],
#        [0.16827849],
#        [0.47801173],
#        [0.7260697 ],
#        [0.8294984 ]], dtype=float32)

y_test
# 2     1
# 10    0
# 21    0
# 11    0
# 14    1
# 9     1


# Now get the value of weights and bias from the model
coef, intercept = model.get_weights()

# (array([[5.060867 ],
#         [1.4086502]], dtype=float32),
#  array([-2.9137027], dtype=float32))

# This means w1=5.060867, w2=1.4086502, bias =-2.9137027

def sigmoid(x):
    import math
    return 1 / (1 + math.exp(-x))
sigmoid(18)
# 0.9999999847700205

X_test

# age	affordibility
# 2	    47	    1
# 10	18	    1
# 21	26	    0
# 11	28	    1
# 14	49	    1
# 9   	61	    1

# Instead of model.predict, write our own prediction function that uses w1,w2 and bias
def prediction_function(age, affordibility):
    weighted_sum = coef[0]*age + coef[1]*affordibility + intercept
    return sigmoid(weighted_sum)

prediction_function(.47, 1)
# 0.7054848693136117

prediction_function(25,0)
# 0.3556954562664032

prediction_function(22,1)
# 0.9999999847700205

# Now we start implementing gradient descent in plain python. 
# Again the goal is to come up with same w1, w2 and bias that keras model calculated. 
# We want to show how keras/tensorflow would have computed these values internally 
# using gradient descent


# First write couple of helper routines such as sigmoid and log_loss
def sigmoid_numpy(X):
   return 1/(1+np.exp(-X))

sigmoid_numpy(np.array([12,0,1]))
# array([0.99999386, 0.5       , 0.73105858])

def log_loss(y_true, y_predicted):
    epsilon = 1e-15
    y_predicted_new = [max(i,epsilon) for i in y_predicted]
    y_predicted_new = [min(i,1-epsilon) for i in y_predicted_new]
    y_predicted_new = np.array(y_predicted_new)
    return -np.mean(y_true*np.log(y_predicted_new)+(1-y_true)*np.log(1-y_predicted_new))

# All right now comes the time to implement our final gradient descent function !!

def gradient_descent(age, affordability, y_true, epochs, loss_thresold):
    w1 = w2 = 1
    bias = 0
    rate = 0.5
    n = len(age)
    for i in range(epochs):
        weighted_sum = w1 * age + w2 * affordability + bias
        y_predicted = sigmoid_numpy(weighted_sum)
        loss = log_loss(y_true, y_predicted)

        w1d = (1/n)*np.dot(np.transpose(age),(y_predicted-y_true)) 
        w2d = (1/n)*np.dot(np.transpose(affordability),(y_predicted-y_true)) 

        bias_d = np.mean(y_predicted-y_true)
        w1 = w1 - rate * w1d
        w2 = w2 - rate * w2d
        bias = bias - rate * bias_d

        print (f'Epoch:{i}, w1:{w1}, w2:{w2}, bias:{bias}, loss:{loss}')

        if loss<=loss_thresold:
            break

    return w1, w2, bias


gradient_descent(X_train_scaled['age'],X_train_scaled['affordibility'],y_train,1000, 0.4631)

# Epoch:0, w1:0.974907633470177, w2:0.948348125394529, bias:-0.11341867736368583, loss:0.7113403233723417
# Epoch:1, w1:0.9556229728273669, w2:0.9058873696677865, bias:-0.2122349122718517, loss:0.681264778737757
# ................................................
# ................................................
# Epoch:363, w1:5.026262488012782, w2:1.456149647855258, bias:-2.94881136056773, loss:0.4634291480718573
# Epoch:364, w1:5.0345395499882475, w2:1.456426118261257, bias:-2.952431584207713, loss:0.46326531361545026
# Epoch:365, w1:5.042801249636176, w2:1.4567027197201048, bias:-2.956045609784402, loss:0.46310207876795667
# Epoch:366, w1:5.051047623653049, w2:1.4569794548473887, bias:-2.9596534546250037, loss:0.46293944095888917

# (5.051047623653049, 1.4569794548473887, -2.9596534546250037)

coef, intercept
#  (array([[5.060867 ],
#         [1.4086502]], dtype=float32),
#  array([-2.9137027], dtype=float32))

# This shows that in the end we were able to come up with same value of w1,w2 and bias using
# a plain python implementation of gradient descent function