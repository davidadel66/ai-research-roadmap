import math

class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self._prev= set(_children)
        self._op = _op
        self._backward = lambda: None
        self.label = label
        self.grad = 0


    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value((self.data + other.data), _children=(self, other), _op='+')

        def backward():
            self.grad += 1 * out.grad
            other.grad += 1 * out.grad

        out._backward = backward
        return out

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

    def __pow__(self, power):
        return Value(self.data ** power, _children = (self, ), _op="**")
    
    def exp(self):
        return Value(math.exp(self.data), _children=(self, ), _op="exp")







if __name__ == "__main__":
    x1 = Value(data=1.0, label="x1")
    x2 = Value(data=-3.0, label="x2")

    print((2 * x2).data)


    print(x1.data)
