"""Unit tests for PyTorch architectures and ONNX CPU inference parity."""

from pathlib import Path
import json
import numpy as np
import pytest

from silentspeak.model import ONNXGestureClassifier, build_model, export_to_onnx


@pytest.mark.requires_torch
def test_pytorch_and_onnx_parity(tmp_path: Path) -> None:
    import torch

    classes = ["Hello", "Hospital", "Bank", "Thank you"]
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(json.dumps(classes), encoding="utf-8")

    x_np = np.random.randn(2, 30, 454).astype(np.float32)

    for arch in ("cnn_bigru", "bilstm", "tcn_1d"):
        model = build_model(arch=arch, input_dim=454, num_classes=len(classes)).eval()
        with torch.no_grad():
            pt_probs = torch.softmax(model(torch.from_numpy(x_np)), dim=-1).numpy()

        onnx_path = tmp_path / f"{arch}.onnx"
        export_to_onnx(model, onnx_path, seq_len=30, input_dim=454)
        clf = ONNXGestureClassifier(onnx_path, classes_path)
        ort_probs = clf.predict_proba(x_np)

        assert ort_probs.shape == (2, len(classes))
        assert np.allclose(pt_probs, ort_probs, atol=1e-4)
        lbl, conf, vec = clf.predict(x_np[0])
        assert lbl in classes
        assert 0.0 <= conf <= 1.0
        assert vec.shape == (len(classes),)


@pytest.mark.requires_torch
def test_onnx_recovers_class_mismatch_from_pt(tmp_path: Path) -> None:
    import torch

    classes_3 = ["Hello", "Hospital", "Bank"]
    stale_classes_4 = ["Bank", "Bye", "Hello", "Hospital"]
    classes_path = tmp_path / "classes.json"
    classes_path.write_text(json.dumps(stale_classes_4), encoding="utf-8")

    model = build_model(arch="tcn_1d", input_dim=454, num_classes=3).eval()
    onnx_path = tmp_path / "silentspeak.onnx"
    export_to_onnx(model, onnx_path, seq_len=30, input_dim=454)
    torch.save({"classes": classes_3, "state_dict": model.state_dict()}, tmp_path / "silentspeak.pt")

    clf = ONNXGestureClassifier(onnx_path, classes_path)
    assert clf.classes == classes_3
    lbl, _, probs = clf.predict(np.random.randn(30, 454).astype(np.float32))
    assert lbl in classes_3
    assert probs.shape == (3,)
