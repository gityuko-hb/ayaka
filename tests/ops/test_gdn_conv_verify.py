"""The convolution of a verify window and its delayed commit against decoding row by row."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")

from ayaka.ops.backends.torch.linear_attention import (  # noqa: E402
    causal_conv1d,
    causal_conv1d_commit,
    causal_conv1d_verify,
    verify_graph_safe,
)

_TAPS = 4
_CHANNELS = 300  # more than one block of threads of the native kernel

# Rows per request, their state slots, and how many rows of each are accepted. Slot 0 is padding.
_WINDOWS = (
    ((1, 6, 0, 3, 2), (3, 1, 4, 2, 0), (1, 2, 0, 3, 0)),
    ((5, 2, 0, 0, 5), (1, 2, 0, 0, 0), (5, 1, 0, 0, 0)),
)


def _int32(values: Any, device: str) -> Any:
    return torch.tensor(values, dtype=torch.int32, device=device)


class _Window:
    """One verify step over fixed buffers, so that a graph can replay another layout."""

    def __init__(self, device: str, dtype: Any, *, seed: int = 5) -> None:
        generator = torch.Generator().manual_seed(seed)

        def draw(*shape: int) -> Any:
            return torch.randn(shape, generator=generator).to(device, dtype)

        self.x = draw(12, _CHANNELS)
        self.weight = draw(_CHANNELS, _TAPS)
        self.state = draw(5, _CHANNELS, _TAPS)
        self.stash = torch.zeros_like(self.x)
        self.out = torch.zeros_like(self.x)
        self.slots = torch.zeros(5, dtype=torch.int32, device=device)
        self.offsets = torch.zeros(6, dtype=torch.int32, device=device)
        self.counts = torch.zeros(5, dtype=torch.int32, device=device)
        self.rows = torch.zeros((5, 6), dtype=torch.int32, device=device)

    def lay_out(self, rows: tuple[int, ...], slots: tuple[int, ...], accepted: tuple[int, ...]):
        device = str(self.x.device)
        offsets = [0]
        for count in rows:
            offsets.append(offsets[-1] + count)
        self.offsets.copy_(_int32(offsets, device))
        self.slots.copy_(_int32(slots, device))
        self.counts.copy_(_int32(accepted, device))
        chosen = [[start + i if i < n else 0 for i in range(6)] for start, n in
                  zip(offsets[:-1], accepted, strict=True)]  # fmt: skip
        self.rows.copy_(_int32(chosen, device))
        return offsets

    def verify(self) -> None:
        causal_conv1d_verify(
            self.x,
            self.weight,
            self.state,
            self.slots,
            self.offsets,
            stash_x=self.stash,
            out=self.out,
        )

    def commit(self) -> None:
        causal_conv1d_commit(self.state, self.slots, self.counts, self.rows, self.stash)

    def decoded(self, offsets: list[int], slots: tuple[int, ...], accepted: tuple[int, ...]):
        """Outputs of every row, and the state after the accepted ones, decoded one at a time."""
        out, final = torch.zeros_like(self.x), self.state.clone()
        for index, slot in enumerate(slots):
            state = self.state.clone()
            for step, row in enumerate(range(offsets[index], offsets[index + 1])):
                causal_conv1d(
                    self.x[row : row + 1],
                    self.weight,
                    state,
                    _int32([slot], str(self.x.device)),
                    _int32([0, 1], str(self.x.device)),
                    is_prefill=False,
                    out=out[row : row + 1],
                )
                if step + 1 == accepted[index]:
                    final[slot] = state[slot]
        return out, final


def _check(window: _Window, layout: Any, verify: Any, commit: Any, *, rtol: float) -> None:
    rows, slots, accepted = layout
    offsets = window.lay_out(rows, slots, accepted)
    out, final = window.decoded(offsets, slots, accepted)
    before = window.state.clone()
    verify()
    torch.testing.assert_close(window.out, out, atol=rtol, rtol=rtol)
    assert torch.equal(window.state, before)  # only a commit changes it
    commit()
    assert torch.equal(window.state, final)


@pytest.mark.unit
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_the_reference_matches_decoding_row_by_row(dtype: str) -> None:
    window = _Window("cpu", getattr(torch, dtype))
    rtol = 1e-5 if dtype == "float32" else 1e-2
    with torch.inference_mode():
        for layout in _WINDOWS:
            _check(window, layout, window.verify, window.commit, rtol=rtol)


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_the_native_kernels_replay_any_layout_in_a_graph(dtype: str) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if not verify_graph_safe():
        pytest.skip("ayaka_cuda_kernels not built")
    window = _Window("cuda", getattr(torch, dtype))
    verify, commit = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.inference_mode():
        # Captured on a step that is all padding; reading a layout on the host would fail here.
        with torch.cuda.graph(verify):
            window.verify()
        with torch.cuda.graph(commit):
            window.commit()
        for layout in _WINDOWS * 2:
            _check(
                window,
                layout,
                verify.replay,
                commit.replay,
                rtol=1e-5 if dtype == "float32" else 1e-2,
            )
