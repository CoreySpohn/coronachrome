# Moving from 2.0 to 3.0

coronachrome 3.0 changes two things that a stored object or a hand-built intermediate
representation can depend on.

## What changed

- `IFSRenderer` no longer stores `H_mono`. It is a read-only property built from
  `ir.det_vals` on access, so the leaf `H_mono.data` and its index leaf no longer exist in
  the pytree. Code that replaces or differentiates through those leaves reads or replaces
  `ir.det_vals` instead.
- `SpatialChannelIR` records the quadrature digest of the rule it was built with and refuses a
  different rule. It takes a required `quadrature_digest` field, the full 64-hex
  `Quadrature.digest`. Build the intermediate representation with `build_ir`, which fills it,
  or pass the digest of the rule you built it from.

## Before and after

```text
# 2.0
leaves = renderer.H_mono.data
ir = SpatialChannelIR(det_vals=..., ...)

# 3.0
op = renderer.H_mono            # built from ir.det_vals on access
ir = SpatialChannelIR(det_vals=..., ..., quadrature_digest=quadrature.digest)
```

## Dependency floors

coronachrome 3.0 requires `hwoutils>=4.0.0` and `optixstuff>=8.0.0`. The test extra
requires `physicaloptix>=5.0.0`.
