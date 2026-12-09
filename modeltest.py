import torch, onnx, onnxruntime as ort, numpy as np

# Load your model
model = torch.load("model_best.pth", map_location="cpu")  # rename if your file’s different
model.eval()

# Dummy input (match your training image size, e.g., 512x512)
dummy = torch.randn(1, 3, 512, 512)

# Export to ONNX
torch.onnx.export(
    model,
    dummy,
    "model_test.onnx",
    opset_version=18,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}
)
print("✅ Exported to ONNX")

# Load ONNX model and run test inference
onnx_model = onnx.load("model_test.onnx")
onnx.checker.check_model(onnx_model)

session = ort.InferenceSession("model_test.onnx", providers=["CPUExecutionProvider"])
dummy_input = np.random.randn(1, 3, 512, 512).astype(np.float32)
outputs = session.run(None, {"input": dummy_input})
print("✅ ONNX inference done, output shapes:", [o.shape for o in outputs])