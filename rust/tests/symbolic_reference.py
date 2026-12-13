"""Generate GPU reference values using the checkout's own compiler."""
import sys
import numpy as np
from tinygrad import Device, Tensor, Variable

def data(*shape):
  array = ((np.arange(np.prod(shape)) * 7 % 23 - 11).astype(np.float32) / 16).reshape(shape)
  return Tensor(array, device=Device.DEFAULT).realize()

def emit(x):
  sys.stdout.buffer.write(x.float().numpy().tobytes())

def main():
  x = data(2, 2, 9, 4)
  for width in (1, 3, 9):
    length = Variable("length", 1, 9).bind(width)
    a = x[:, :, :length]
    emit(a.scaled_dot_product_attention(a, a).realize()[:, :, :width])
    emit(a.mean(axis=2))
    emit(a.var(axis=2, correction=0))
    emit(a.argmax(axis=2))
  x, w = data(1, 2, 100), data(3, 2, 12)
  for width in (11, 79, 100):
    size = Variable("width", 11, 100).bind(width)
    result = x[:, :, :size].conv2d(w, stride=6, padding=(3, 3))
    emit(result[:, :, :(width-6)//6+1])

if __name__ == "__main__": main()
