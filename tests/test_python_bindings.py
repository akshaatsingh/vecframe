import numpy as np
import pytest

import deskcam_accel as da


def test_zero_copy_python_buffer_protocol():
    h, w = 137, 93
    src = np.zeros((h, w, 4), dtype=np.uint8)
    src[:, :, 0] = 200
    src[:, :, 1] = 100
    src[:, :, 2] = 50
    src[:, :, 3] = 255

    dst = np.empty_like(src)
    dst_ptr_before = dst.__array_interface__["data"][0]

    pipe = da.Pipeline(da.BackendType.AUTO)
    lut = da.Lut3D.preset("cinematic_teal_orange")
    pipe.set_stages([
        da.FilterStage.gaussian(da.GaussianBlurParams(radius=5, sigma=2.5, enabled=True)),
        da.FilterStage.bilateral(da.BilateralParams(radius=2, sigma_space=2.0, sigma_color=20.0, enabled=True)),
        da.FilterStage.color_grade(da.ColorGradeParams(intensity=0.8, exposure=0.1, contrast=1.05, aces_tonemap=True, lut=lut, enabled=True)),
    ])
    pipe.warmup(w, h)
    tel = pipe.process(src, dst)

    assert dst.__array_interface__["data"][0] == dst_ptr_before
    assert tel.width == w
    assert tel.height == h
    assert tel.total_ms > 0.0
    assert tel.fps > 0.0
    assert np.all(dst[:, :, 3] == 255)


def test_non_contiguous_strided_rejected_gracefully():
    src = np.zeros((64, 64, 4), dtype=np.uint8)
    dst = np.zeros((64, 64, 4), dtype=np.uint8)
    pipe = da.Pipeline(da.BackendType.CPU_NAIVE)
    with pytest.raises(Exception):
        pipe.process(src[:, ::2, :], dst[:, ::2, :])
