"""Hardware-convention tagging and which steps the record may drop."""

from unittest.mock import Mock

from ci_selector.codemap.step_refs import _hardware_family_steps, hardware_steps_held

AMD = {"vllm_ci:engine:amd", "vllm_ci:lora:amd"}


def test_xpu_model_python_does_not_select_the_whole_family():
    state = Mock()
    for path in ("qwen3_5/xpu/model.py", "kimi_k3/xpu/ops/attn_res.py"):
        assert _hardware_family_steps(state, f"vllm/models/{path}") == (None, set())


def test_xpu_platform_shared_code_and_native_kernels_keep_family():
    state = Mock()
    steps = {"vllm_intel_ci:engine"}
    state.family_steps.return_value = steps
    for path in (
        "vllm/platforms/xpu.py",
        "vllm/models/common/xpu/ops.py",
        "vllm/models/qwen3_5/xpu/kernel.cpp",
    ):
        assert _hardware_family_steps(state, path) == ("xpu", steps)


def test_a_python_model_file_holds_nothing():
    """vllm#58689: a ROCm-only .py rename held all 106 AMD mirror steps. The
    Python record has AMD rows and sees calls into a .py file."""
    assert hardware_steps_held("vllm/models/x/amd/rocm.py", AMD) == set()


def test_compiled_code_holds_every_step():
    """Kernels reach a family's jobs where no recording sees."""
    assert hardware_steps_held("csrc/rocm/attention.cu", AMD) == AMD


def test_a_platform_module_holds_every_step():
    """Loaded by a qualname string the graph cannot follow, and its
    import-time code runs in every job of the family."""
    assert hardware_steps_held("vllm/platforms/rocm.py", AMD) == AMD
