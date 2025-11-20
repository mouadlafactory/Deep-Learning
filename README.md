# **What is a Neural Network?**

A **Neural Network** is a computational model inspired by the structure and functioning of the human brain.
It consists of interconnected units called **artificial neurons**, which are organized into layers.

Each neuron receives input signals, processes them using a mathematical function, and transmits the result to the next layer.

---

## **Structure of a Neural Network**

1. **Input Layer:**
   Receives raw data (pixel values from an image, words in a sentence).

2. **Hidden Layers:**
   Intermediate layers that perform transformations and extract features.

3. **Output Layer:**
   Produces the final prediction (class label, numerical value).


![Neural Network Illustration](https://media.canva.com/v2/image-resize/format\:PNG/height:503/quality:100/uri\:ifs%3A%2F%2FM%2F108a756c-f8bb-4b3f-9fbb-63acbf95d2d4/watermark\:F/width:800?csig=AAAAAAAAAAAAAAAAAAAAADAtqiiiDD1pAxs0_UcK5IGjb33nUEuoW2OeZg06BtqC\&exp=1763693658\&osig=AAAAAAAAAAAAAAAAAAAAAIYyJr61uW9pKiYIX6xFqhW1Fp0GpmfAlKZ3Ho99_HiF\&signer=media-rpc\&x-canva-quality=screen)

---

## **Weights and Learning**

Connections between neurons are associated with **weights**, which determine the importance of each input.
During training, these weights are adjusted through **optimization algorithms** (commonly **gradient descent**) to minimize prediction errors.

---

## **Key Concepts**

### **• Activation Functions**

Non-linear functions (ReLU, sigmoid, tanh) applied to neuron outputs, enabling the network to learn complex patterns.

### **• Forward Propagation**

The process of passing inputs through the network to generate predictions.

### **• Backpropagation**

The algorithm used to update weights by propagating the error backward through the network.

---

## **Summary**

A neural network is a layered system of artificial neurons that learns to map inputs to outputs by adjusting internal parameters.
It provides the foundational computational framework upon which all modern deep learning architectures are built.
