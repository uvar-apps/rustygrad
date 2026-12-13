"""Write the raw GPU results for the native cast matrix in the runtime tests."""
import sys
from tinygrad import Device, Tensor, dtypes

def main():
  formats = [getattr(dtypes, name) for name in sys.argv[1:]]
  values = Tensor([0., 0.125, 0.25, 0.4, 0.75, 1., 2., 3., 5., 7., 11., 14., 25., 31., 57., 100.], device=Device.DEFAULT)
  for source in formats:
    data = values.cast(source).realize()
    for destination in formats:
      # Materialize before reinterpreting the bytes, including compact floats.
      result = data.cast(destination).realize()
      sys.stdout.buffer.write(result.bitcast(dtypes.uint8).numpy().tobytes())

if __name__ == "__main__": main()
