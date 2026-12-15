"""Budgeted uploads and a local, single-prefix check of the paper's relation."""
from fractions import Fraction
import math

import torch

from . import _budget_math as B
from ._clip import clip_prepared_in_place
from ._codec import Codec
from ._ledger import UploadBudget, calibration, canonical, identity, validate_layout
from ._private_noise import PrivateGaussian


def _encode(codec, delta, eps, clip_norm, cr):
    eps = B.bounded(eps, 1, 9, "Noise control")
    clip_norm = B.bounded(clip_norm, .25, 7, "Clipping threshold")
    cr = B.bounded(cr, .05, 1, "Compression ratio")
    if not isinstance(delta, dict) or not delta:
        raise ValueError("Expected a nonempty ordered layer mapping")
    layout = []
    for name, tensor in delta.items():
        if (not torch.is_tensor(tensor) or tensor.dtype != torch.float32
                or tensor.layout != torch.strided or tensor.numel() == 0):
            raise ValueError("Expected nonempty dense float32 updates")
        layout.append([name, list(tensor.shape)])
    m = validate_layout(layout, cr)
    if m > B.MAX_ELEMENTS:
        raise ValueError("Encoded dimension outside the registered range")
    prepared = {k: v.detach().to(codec.config["device"], copy=True).contiguous()
                for k, v in delta.items()}
    clip = clip_prepared_in_place(prepared, clip_norm)
    meta = dict(eps=eps, clip_norm=clip_norm, cr=cr, raw_norm=clip["reliable_raw_norm"],
                clipped_norm=clip["actual_clipped_norm"], clip_ratio=clip["clip_ratio"],
                layout=layout, basis_sha256=codec.basis_sha256)
    mean = torch.cat([codec.compress_layer(v, cr)[0] for v in prepared.values()])
    if mean.numel() != m or mean.dtype != torch.float32 or not torch.isfinite(mean).all():
        raise ValueError("Invalid encoded mean")
    return meta, mean


class UploadChannel:
    """One persistent budgeted session for honest clients admitted before encoding."""

    def __init__(self, path, *, session_id, epsilon, create=False, device="cpu"):
        self._device = torch.device(device)
        self._codec = Codec(self._device)
        self._noise = PrivateGaussian()
        self.budget = UploadBudget(path, session_id=session_id, epsilon=epsilon, create=create)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.budget.close()

    @torch.no_grad()
    def protect(self, client_id, delta, *, round_id, eps, clip_norm, cr):
        """Call only for admitted clients. Expose the returned packet only once."""
        identity(client_id, round_id)
        with torch.autocast(device_type=self._device.type, enabled=False):
            meta, mean = _encode(self._codec, delta, eps, clip_norm, cr)
            # Conditions for allocation are the common pre-upload metadata only.
            receipt = self.budget._reserve(client_id, round_id, meta)
            upload = self._noise(mean, receipt["sigma"])
            if (upload.shape != mean.shape or upload.dtype != mean.dtype
                    or not torch.isfinite(upload).all()):
                raise RuntimeError("Invalid perturbed upload, reservation retained")
            self.budget._issue(receipt)
            return {"upload": upload, "receipt": receipt}

    @torch.no_grad()
    def reconstruct(self, packet):
        """Post-process the noisy vector using only the matching public layout."""
        receipt = packet["receipt"]
        meta, upload = receipt["metadata"], packet["upload"]
        if meta["basis_sha256"] != self._codec.basis_sha256:
            raise ValueError("Projection basis mismatch")
        m = validate_layout(meta["layout"], meta["cr"])
        if (m > B.MAX_ELEMENTS or upload.shape != (m,) or upload.dtype != torch.float32
                or receipt["elements"] != m or not torch.isfinite(upload).all()):
            raise ValueError("Upload and layout disagree")
        offset, out = 0, {}
        cr = meta["cr"]
        upload = upload.to(self._device)
        with torch.autocast(device_type=self._device.type, enabled=False):
            for name, shape in meta["layout"]:
                length = math.prod(shape)
                span = int(256 * cr) * ((length + 255) // 256)
                out[name] = self._codec.decompress_layer(
                    upload[offset:offset + span], length, shape, cr)
                offset += span
        return out


@torch.no_grad()
def verify_pair(left, right, *, eps, clip_norm, cr, epsilon, device="cpu"):
    """Local witness at one common prefix only. Never send this result to a server.

    The two inputs share the same controls, identity, history and participation by
    construction of the comparison. External conditional kernels remain assumptions.
    """
    codec = Codec(device)
    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        a, u = _encode(codec, left, eps, clip_norm, cr)
        b, v = _encode(codec, right, eps, clip_norm, cr)
    if canonical(a) != canonical(b):
        raise ValueError("Different exposed metadata or layouts")
    terms = calibration(a, epsilon)
    # Float32 coordinates are dyadic rationals. This offline check makes no
    # tolerance concession at the boundary and is never called by protect().
    dist2 = sum((Fraction(x) - Fraction(y))**2 for x, y in zip(u.tolist(), v.tolist()))
    radius2 = B.radius_squared(a["clip_norm"], a["clipped_norm"], a["cr"])
    if dist2 > radius2:
        raise ValueError("Encoded means exceed the declared comparison radius")
    return dict(encoded_distance=math.sqrt(dist2), sensitivity=terms["sensitivity"],
                rho_pair=float(dist2 / (2 * Fraction(terms["sigma"])**2)),
                charge_units=terms["charge_units"])
