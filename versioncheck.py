import torch, onnx, onnxruntime as ort

# simple CPU model
dummy = torch.randn(1, 3, 224, 224)
model = torch.nn.Conv2d(3, 16, 3)

# export to ONNX
torch.onnx.export(model, dummy, "test_model.onnx", opset_version=17)

# verify model and run inference
onnx_model = onnx.load("test_model.onnx")
onnx.checker.check_model(onnx_model)

session = ort.InferenceSession("test_model.onnx", providers=["CPUExecutionProvider"])
print("✅ ONNX export & CPU inference session created successfully")