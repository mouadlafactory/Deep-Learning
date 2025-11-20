model = keras.Sequential([
    keras.layers.Flatten(input_shape=(28, 28)),
    keras.layers.Dense(100, activation='relu'),
    keras.layers.Dense(10, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=10)

# Epoch 1/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.2959 - accuracy: 0.9185
# Epoch 2/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.1368 - accuracy: 0.9603
# Epoch 3/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0995 - accuracy: 0.9703
# Epoch 4/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0771 - accuracy: 0.9772
# Epoch 5/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0628 - accuracy: 0.9806
# Epoch 6/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0519 - accuracy: 0.9841
# Epoch 7/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0442 - accuracy: 0.9865
# Epoch 8/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0369 - accuracy: 0.9886
# Epoch 9/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0300 - accuracy: 0.9910
# Epoch 10/10
# 1875/1875 [==============================] - 3s 2ms/step - loss: 0.0264 - accuracy: 0.9917

model.evaluate(X_test,y_test)
# [0.08133944123983383, 0.9779000282287598]