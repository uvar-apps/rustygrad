"""Build local ONNX fixtures and record outputs from independent evaluators."""
import pathlib, sys
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T
from onnxruntime import InferenceSession, SessionOptions
from tinygrad import Tensor, nn
from tinygrad.nn.onnx import OnnxRunner

root = pathlib.Path(sys.argv[1])
rng = np.random.default_rng(17)
def rand(*shape): return rng.normal(size=shape).astype(np.float32)
def info(name, shape, ty=T.FLOAT): return h.make_tensor_value_info(name, ty, shape)

def fixture(name, nodes, x, outputs, weights, tinygrad=False, version=18):
  graph = h.make_graph(nodes, name, [info("x", ["batch", *x.shape[1:]])], outputs,
                       [nh.from_array(np.asarray(v), k) for k,v in weights.items()])
  model = h.make_model(graph, opset_imports=[h.make_opsetid("", version)])
  onnx.checker.check_model(model)
  opts = SessionOptions()
  opts.intra_op_num_threads = 1
  expected = InferenceSession(model.SerializeToString(), sess_options=opts, providers=["CPUExecutionProvider"]).run(None, {"x":x})
  state = {"x":Tensor(x), **{o.name:Tensor(v) for o,v in zip(outputs, expected)}}
  nn.state.safe_save(state, root/f"{name}.safetensors")
  path = root/f"{name}.onnx"
  onnx.save_model(model, path, save_as_external_data=True, all_tensors_to_one_file=True, location=f"{name}.bin", size_threshold=0)
  if tinygrad:
    result = OnnxRunner(path)({"x":Tensor(x)})
    for o,v in zip(outputs, expected): np.testing.assert_allclose(result[o.name].numpy(), v, atol=3e-5, rtol=3e-5)

node = h.make_node
fixture("vision", [
  node("Conv", ["x","w","b"], ["features"], pads=[1,1,1,1], group=2),
  node("Relu", ["features"], ["r"]),
  node("MaxPool", ["r"], ["p"], kernel_shape=[2,2], strides=[2,2]),
  node("AveragePool", ["p"], ["avg"], kernel_shape=[2,2], strides=[1,1], pads=[1,0,0,1]),
  node("Flatten", ["avg"], ["flat"]),
  node("Gemm", ["flat","head","bias"], ["logits"], transB=1, alpha=0.7, beta=0.4),
  node("Softmax", ["logits"], ["probabilities"], axis=-1),
  node("ArgMax", ["probabilities"], ["choice"], axis=1, keepdims=0)],
  rand(2,2,6,6), [info("avg",[2,4,3,3]),info("probabilities",[2,5]),info("choice",[2],T.INT64)],
  {"w":rand(4,1,3,3),"b":rand(4),"head":rand(5,36),"bias":rand(5)}, True)

fixture("layout", [
  node("LayerNormalization", ["x","gamma","beta"], ["h"]),
  node("Gather", ["h","ids"], ["g"], axis=1),
  node("Slice", ["g","start","stop","axis","step"], ["s"]),
  node("Pad", ["s","pads"], ["p"], mode="reflect"),
  node("ReduceSum", ["p","axes"], ["total"], keepdims=0),
  node("Split", ["total","sizes"], ["first","second"], axis=-1),
  node("Concat", ["second","first"], ["joined"], axis=1),
  node("Reshape", ["joined","shape"], ["output"])],
  rand(2,3,4),[info("s",[2,2,2,4]),info("p",[2,2,2,6]),info("output",[2,2,3])],
  {"gamma":rand(4),"beta":rand(4),"ids":[[-1,1],[0,2]],"start":[3],"stop":[-5],"axis":[-1],"step":[-1],
   "pads":[0,0,0,1,0,0,0,1],"axes":[1,2],"sizes":[2,4],"shape":[0,2,-1]})

def branch(op):
  return h.make_graph([node(op, ["x","x"], ["value"])], op, [], [info("value",[2,3])])
body = h.make_graph([
  node("Identity",["go"],["continue"]),node("Add",["state","x"],["next"]),node("Identity",["next"],["history"])],
  "body",[info("i",[],T.INT64),info("go",[],T.BOOL),info("state",[2,3])],
  [info("continue",[],T.BOOL),info("next",[2,3]),info("history",[2,3])])
fixture("control", [
  node("If", ["flag"], ["start"], then_branch=branch("Add"), else_branch=branch("Sub")),
  node("Loop", ["count","flag","start"], ["final","scan"], body=body)],
  rand(2,3), [info("final",[2,3]),info("scan",[3,2,3])], {"flag":True,"count":3})

fixture("quantized", [
  node("QuantizeLinear", ["x","scale","zp"], ["q"], axis=1),
  node("DequantizeLinear", ["q","scale","zp"], ["dq"], axis=1),
  node("DynamicQuantizeLinear", ["x"], ["qd","sd","zd"]),
  node("QLinearMatMul", ["qd","sd","zd","b","sb","zb","so","zo"], ["product"])],
  rand(3,4), [info("q",[3,4],T.INT8), info("dq",[3,4]), info("qd",[3,4],T.UINT8), info("product",[3,2],T.UINT8)],
  {"scale":np.array([0.1,0.05,0.25,0.5], np.float32), "zp":np.array([-1,0,9,2],np.int8),
   "b":np.arange(8,dtype=np.uint8).reshape(4,2),"sb":np.float32(0.04),"zb":np.uint8(3),"so":np.float32(0.02),"zo":np.uint8(85)})

fixture("index", [
  node("ScatterND", ["x","pairs","updates"], ["edited"], reduction="add"),
  node("GatherND", ["edited","rows"], ["output"], batch_dims=1),
  node("CenterCropPad", ["output","shape"], ["crop"], axes=[1,2])],
  rand(2,3,4),[info("edited",[2,3,4]),info("output",[2,2,4]),info("crop",[2,4,3])],
  {"pairs":[[0,1],[1,0],[1,-1]], "updates":rand(3,4), "rows":[[[1],[2]], [[0],[-1]]], "shape":[4,3]})

fixture("attention", [
  node("Attention", ["x","k","v","mask"], ["out","pk","pv","score"], qk_matmul_output_mode=3)],
  rand(2,2,3,4), [info("out",[2,2,3,4]),info("pk",[2,2,3,4]),info("pv",[2,2,3,4]),info("score",[2,2,3,3])],
  {"k":rand(2,2,3,4),"v":rand(2,2,3,4),"mask":np.tri(3,dtype=bool)},version=23)

fixture("grid", [node("AffineGrid",["x","size"],["grid"],align_corners=0)],
  rand(2,2,3),[info("grid",[2,3,5,2])],{"size":[2,1,3,5]},version=20)

fixture("channel", [
  node("LRN",["x"],["norm"],size=3,alpha=0.4),
  node("SpaceToDepth",["norm"],["packed"],blocksize=2),
  node("DepthToSpace",["packed"],["restored"],blocksize=2),
  node("ConvTranspose",["restored","w"],["deconv"],pads=[1,0,0,1],strides=[2,2]),
  node("Resize",["deconv","","","dims"],["resized"],mode="linear")],
  rand(1,2,4,4),[info("packed",[1,8,2,2]),info("restored",[1,2,4,4]),info("deconv",[1,1,8,8]),info("resized",[1,1,4,4])],
  {"w":rand(2,1,3,3),"dims":[1,1,4,4]})

fixture("loss", [node("SoftmaxCrossEntropyLoss",["x","labels","w"],["loss","log"],ignore_index=-1)],
  rand(4,3), [info("loss",[]),info("log",[4,3])],{"labels":[0,2,-1,1],"w":np.array([0.5,1.,2.],np.float32)})

fixture("rotary", [node("RotaryEmbedding",["x","cos","sin","pos"],["out"],num_heads=2,interleaved=1)],
  rand(2,3,8),[info("out",[2,3,8])],{"cos":rand(8,2),"sin":rand(8,2),"pos":[[0,1,2],[1,2,3]]},version=23)

fixture("batch_training", [
  node("BatchNormalization",["x","w","b","mean","var"],["normalized","next_mean","next_var"],training_mode=1,momentum=0.65),
  node("Dropout",["normalized","ratio","training"],["out","mask"],seed=19)],
  rand(2,3,2,4),[info("out",[2,3,2,4]),info("mask",[2,3,2,4],T.BOOL),info("next_mean",[3]),info("next_var",[3])],
  {"w":rand(3),"b":rand(3),"mean":rand(3),"var":np.abs(rand(3)), "ratio":np.float32(0.),"training":True},tinygrad=True)

# A nonzero ratio exercises the same legacy seeded mask as tinygrad.
# ONNX Runtime uses a different random sequence.
data = rand(17,31)
drop = h.make_graph([node("Dropout", ["x","ratio","training"], ["out","mask"],seed=71)], "dropout",
                    [info("x",[17,31])], [info("out",[17,31]),info("mask",[17,31],T.BOOL)],
                    [nh.from_array(np.float32(0.25),"ratio"),nh.from_array(np.array(True),"training")])
drop_model = h.make_model(drop, opset_imports=[h.make_opsetid("",18)])
onnx.checker.check_model(drop_model)
onnx.save_model(drop_model, root/"dropout.onnx", save_as_external_data=True, all_tensors_to_one_file=True, location="dropout.bin", size_threshold=0)
expected_drop = OnnxRunner(root/"dropout.onnx")({"x":Tensor(data)})
nn.state.safe_save({"x":Tensor(data), "out":expected_drop["out"], "mask":expected_drop["mask"]}, root/"dropout.safetensors")
