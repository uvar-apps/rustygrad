"""Numerical reference for parity.rs. Run from the checkout root via cargo test."""
from tinygrad import Context, Tensor, nn

def emit(name, t):
  print(name, ','.join(map(str, t.shape)) or '-', *t.reshape(-1).tolist())

Tensor.manual_seed(42)
emit("random_even", Tensor.rand(2, 3))
emit("random_odd", Tensor.rand(5))

a, b = Tensor.rand(2, 1, 3, 4), Tensor.rand(1, 5, 4, 2)
y = a.matmul(b)
emit("batched_product", y)
da, db = y.sin().mean().gradient(a, b)
emit("da", da)
emit("db", db)

x, w, bias = Tensor.rand(2, 4, 5, 7), Tensor.rand(4, 2, 2, 3), Tensor.rand(4)
conv = x.conv2d(w, bias, groups=2, stride=(2, 1), dilation=(1, 2), padding=(1, 2))
emit("conv", conv)
bn = nn.BatchNorm(4)
with Context(TRAINING=1):
  z = bn(conv)
emit("normalized", z)
emit("inference", bn(conv))
pool = z.relu().max_pool2d((2, 3), stride=(1, 2))
emit("pool", pool)
emit("avg", z.avg_pool2d((2, 3), stride=(1, 2)))
for name, grad in zip(["dx", "dw", "dbias", "dscale", "dshift"], pool.square().mean().gradient(x, w, bias, bn.weight, bn.bias)):
  emit(name, grad)

Tensor.manual_seed(42)
hidden, output = nn.Linear(2, 8), nn.Linear(8, 2)
params = [hidden.weight, hidden.bias, output.weight, output.bias]
opt = nn.optim.Adam(params, lr=0.05)
features = Tensor([[0.,0.], [0.,1.], [1.,0.], [1.,1.]])
with Context(TRAINING=1):
  for i in range(4):
    logits = output(hidden(features).tanh())
    loss = logits.sparse_categorical_crossentropy(Tensor([0, 1, 1, 0]))
    emit(f"loss{i}", loss)
    opt.zero_grad()
    loss.backward()
    emit(f"grad{i}", hidden.weight.grad)
    opt.step()
    emit(f"weight{i}", hidden.weight)
