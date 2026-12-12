"""Numerical reference for parity.rs. Run from the checkout root via cargo test."""
from tinygrad import Context, Tensor, nn

def emit(name, t):
  print(name, ','.join(map(str, t.shape)) or '-', *t.reshape(-1).tolist())

bounds = Tensor([-3., -2.5, 0., 1.5, 2.])
emit("lower_only", bounds.clip(-2.5, None))
emit("upper_only", bounds.clip(None, 1.5))
emit("clip_gradient", bounds.clip(-2.5, 1.5).sum().gradient(bounds)[0])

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

Tensor.manual_seed(11)
t = Tensor.randn(2, 4, 3, 2)
emit("normal", t)
emit("group", nn.GroupNorm(2, 4)(t))
emit("instance", nn.InstanceNorm(4)(t))
emit("layer", nn.LayerNorm((3, 2))(t))
emit("layer2d", nn.LayerNorm2d(4)(t))
emit("rms", nn.RMSNorm(2)(t))
emit("var", t.var((0, 2), keepdim=True))
emit("logsumexp", t.logsumexp(-1))
emit("gelu", t.gelu())
emit("softplus", t.softplus())
emit("mish", t.mish())
emit("erf", t.erf())
emit("silu", t.silu())
emit("normalize", t.normalize())
emit("selu", t.selu())
emit("logcumsumexp", t.logcumsumexp(-1))
emit("cumsum", t.cumsum(1))
emit("topk", t.topk(2, 1)[0])
emit("flip", t.flip((1, 2)))

Tensor.manual_seed(21)
emb = nn.Embedding(7, 5)
inp = emb(Tensor([[2, 3, 2], [0, 4, 2]]))
emit("embedding", inp)
emit("embedding_grad", inp.square().sum().gradient(emb.weight)[0])
cell = nn.LSTMCell(5, 4)
h, c = cell(inp[:, 0])
h, c = cell(inp[:, 1], (h, c))
emit("hidden", h)
emit("cell", c)
emit("lstm_grad", h.sum().gradient(cell.weight_ih)[0])

Tensor.manual_seed(22)
q, k, v = Tensor.rand(2, 4, 3, 5), Tensor.rand(2, 2, 3, 5), Tensor.rand(2, 2, 3, 4)
a = q.scaled_dot_product_attention(k, v, is_causal=True, enable_gqa=True)
emit("attention", a)
emit("dquery", a.square().sum().gradient(q)[0])
logits, labels = Tensor.rand(3, 4), Tensor([0, 3, 1])
emit("sparse", logits.sparse_categorical_crossentropy(labels, ignore_index=1, label_smoothing=0.1))
emit("nll", logits.log_softmax().nll_loss(labels))
emit("bce", logits.binary_crossentropy_logits(logits))

Tensor.manual_seed(19)
x = Tensor.rand(2, 4, 3, 5)
w = Tensor.rand(4, 3, 2, 3)
deconv = x.conv_transpose2d(w, groups=2, stride=(2, 2), padding=(1, 2), dilation=(1, 2), output_padding=(1, 0))
emit("deconv", deconv)
emit("deconv_grad", deconv.sum().gradient(x)[0])
emit("interpolate", x.interpolate((5, 3)))
emit("nearest_exact", x.interpolate((4, 7), mode="nearest-exact"))
pool, ids = x.max_pool2d((2, 2), stride=(1, 2), return_indices=True)
emit("pool_ids", ids)
emit("unpool", pool.max_unpool2d(ids, (2, 2), stride=(1, 2), output_size=(3, 5)))

with Context(TRAINING=1):
  for name, cls, opts in [('momentum',nn.optim.SGD,dict(momentum=0.6, nesterov=True, weight_decay=0.04)),
                          ('lars',nn.optim.LARS,{}), ('muon',nn.optim.Muon,{}),
                          ('adamw',nn.optim.AdamW,{}), ('lamb',nn.optim.LAMB,{})]:
    p = Tensor([[0.7,-0.5],[0.,0.2],[1.,1.1]])
    opt = cls([p],lr=0.03,**opts)
    for i in range(3):
      opt.zero_grad()
      (p.sin() * p).sum().backward()
      opt.step()
      emit(name,p)
