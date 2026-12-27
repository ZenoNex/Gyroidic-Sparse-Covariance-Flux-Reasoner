"""
Verification suite for Batch A (Visual & Color Transport) and
Batch B (MGDAS <-> GyroidicCodec) public APIs.
"""

import numpy as np
import torch


def test_batch_a_visual_and_color_transport():
    from src.codec.image_extension import (
        ImageProcessor,
        TailSlayerImageGenerator,
        ConjugateColorTransport,
    )

    proc = ImageProcessor(device="cpu")
    img_np = np.random.randint(0, 255, (32, 32, 3), dtype=np.uint8)
    img_t = torch.rand(3, 32, 32)

    streamlines = proc.extract_chromata_streamlines(img_np, num_agents=4, max_steps=12)
    assert isinstance(streamlines, dict) and len(streamlines) > 0

    primitives = proc.extract_geometrize_primitives(img_np, num_primitives=4)
    assert isinstance(primitives, dict) and len(primitives) > 0

    cct = ConjugateColorTransport()
    oklab_w, _, _ = cct.whiten_oklab(img_t.permute(1, 2, 0).reshape(-1, 3))
    assert oklab_w.shape[-1] == 3 and torch.isfinite(oklab_w).all()

    vort_rgb, _, _ = cct.evaluate_valley_vorticity_and_sweep(img_t)
    assert vort_rgb.shape == img_t.shape

    gen = TailSlayerImageGenerator(size=16) if hasattr(TailSlayerImageGenerator.__init__, "__code__") and "size" in TailSlayerImageGenerator.__init__.__code__.co_varnames else TailSlayerImageGenerator()
    out_img = gen.generate_sovereign_image("gyroid", "soliton", alpha=0.5)
    assert out_img is not None


def test_batch_b_mgdas_codec_verification():
    from src.codec.gyroidic_codec import GyroidicCodec, CodecConfig
    from src.core.polynomial_coprime import PolynomialCoprimeConfig

    poly_cfg = PolynomialCoprimeConfig(k=3, degree=4)
    codec_cfg = CodecConfig(n=4, degree=4)
    codec = GyroidicCodec(codec_cfg)

    enc = codec.encode_batch(["hello gyroid", "soliton test"])
    assert enc is not None

    mi = codec.compute_mutual_information_proxy(enc[0])
    assert isinstance(mi, (float, int, torch.Tensor))
