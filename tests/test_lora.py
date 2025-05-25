import torch
import torch.nn as nn

from picovlm.lora import LoRALinear, inject_lora, trainable_params


class Dummy(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(32, 32)
        self.v_proj = nn.Linear(32, 32)
        self.other = nn.Linear(32, 32)


def test_lora_zero_init_is_identity():
    lin = nn.Linear(16, 16)
    wrapped = LoRALinear(lin, r=4, alpha=8)
    x = torch.randn(2, 16)
    # B is zero-initialized, so output should equal base linear output
    torch.testing.assert_close(wrapped(x), lin(x))


def test_lora_inject_replaces_targets():
    m = Dummy()
    n = inject_lora(m, target_modules=["q_proj", "v_proj"], r=2, alpha=4)
    assert n == 2
    assert isinstance(m.q_proj, LoRALinear)
    assert isinstance(m.v_proj, LoRALinear)
    assert isinstance(m.other, nn.Linear)


def test_lora_only_adapter_is_trainable():
    m = Dummy()
    for p in m.parameters():
        p.requires_grad_(False)
    inject_lora(m, target_modules=["q_proj"], r=4, alpha=8)
    # Only A and B should be trainable
    trainable = trainable_params(m)
    assert trainable == 32 * 4 + 4 * 32  # A + B
