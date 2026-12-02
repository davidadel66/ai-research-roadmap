import math
import random
from utils import draw_dot

class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self._prev= set(_children)
        self._op = _op
        self._backward = lambda: None
        self.label = label
        self.grad = 0

    def __truediv__(self, other):
        return self * other**-1

    def __rtruediv__(self, other):
        return other * self**-1

    def __sub__(self, other):
        return self + (other * -1)

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value((self.data + other.data), _children=(self, other), _op='+')

        def backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad

        out._backward = backward
        return out

    def __neg__(self): 
        return self * -1

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value((self.data * other.data), _children=(self, other), _op='*')

        def backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = backward
        return out
    

    def __rmul__(self, other):
        return self.__mul__(other)

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self, ), _op="tanh")

        def backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = backward
        return out

    def relu(self):
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def __pow__(self, power):
        out = Value((self.data ** power), _children=(self, ), _op="**")

        def backward():
            self.grad += ((power) * self.data**(power-1)) * out.grad

        out._backward = backward
        return out    


    def exp(self):
        out = Value(math.exp(self.data), _children=(self, ), _op="exp")

        def backward():
            self.grad += out.data * out.grad  # d/dx e^x = e^x, which is out.data

        out._backward = backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                   build_topo(child)
                topo.append(node) 

        build_topo(self)
        self.grad = 1

        for node in reversed(topo):
            node._backward()










if __name__ == "__main__":
    def forward(input_1, input_2, w1, w2, b):
        x1 = Value(data=input_1, label="x1")
        x2 = Value(data=input_2, label="x2")

        x1w1 = x1*w1
        x2w2 = x2*w2

        x1w1x2w2 = x1w1 + x2w2
        n = x1w1x2w2 + b
        e = (2*n).exp()
        o = ((2*n).exp() - 1) / ((2*n).exp() + 1)
        loss = (o - 1)**2
        return loss
    
    epochs = 10
    lr = 0.05
    w1 = Value(data=random.random(), label="w1")
    w2 = Value(data=random.random(), label="w2")
    b = Value(data=random.random(), label="b")


    for _ in range(epochs):
        loss = forward(2, 0, w1, w2, b)
        loss.backward()
        w1.data -= lr * w1.grad
        w2.data -= lr * w2.grad
        b.data -= lr * b.grad
        print(loss.data)

        w1.grad=0; w2.grad=0; b.grad=0

    # print(network["w1"].grad)
    # numerical = (forward(2, 0, -3 + h, 1)[0].data - forward(2, 0, -3 - h, 1)[0].data) / (2 * h)
    # print(numerical)
    # draw_dot(o).render('neuron', view=True)



    


