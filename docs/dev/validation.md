# Validation and regression evidence

**Status:** Active
**Last updated:** 2026-12-13
**Scope:** Release validation, semantic audit findings, language-neutral conformance and benchmarks.

## Context

Tests are the behavioral evidence; this note records what they cannot: which
configurations a release was validated on, the shared conformance contract, and
how performance is measured. Results are dated and describe one commit. Rerun
them on the actual release commit; commands live in the
[release checklist](release_checklist.md).

## Current Decision

### Release validation

| Release | Commit | Platform / Python | Pint / NumPy | Result |
| --- | --- | --- | --- | --- |
| 0.1.0b1 | `350e0d6` (pre-publication history) | macOS arm64 / 3.12.12 | 0.25.3 / 2.5.2 | Installed wheel: 834 passed, 0 skipped, 91.77% coverage; strict mypy, Twine, minimal install passed |
| 0.1.0b1 | `350e0d6` | macOS arm64 / 3.13.14 | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b1 | `350e0d6` | macOS arm64 / 3.14.6 (free-threaded build) | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b1 | `a23e0f1` (tag `v0.1.0b1`) | hosted Ubuntu 24.04 / 3.12.15, 3.13.16, 3.14.8 | 0.25.3 / locked | `publish.yml` run 38838972361, installed wheel: 837 passed per job; minimal install passed |
| 0.1.0b1 | PyPI upload | macOS arm64 / 3.12.12 | 0.25.3 / — | Fresh `pip install xpint==0.1.0b1` from PyPI; minimal install passed |
| 0.1.0b2 | `44406f4` | macOS arm64 / 3.12.12 | 0.25.3 / 2.5.2 | Installed wheel: 843 passed, 0 skipped, 92% coverage; strict mypy, Twine, minimal install passed |
| 0.1.0b2 | `44406f4` | macOS arm64 / 3.13.14 | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b2 | `44406f4` | macOS arm64 / 3.14.6 (free-threaded build) | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b3 | `2e7ee0f` | macOS arm64 / 3.12.12 | 0.25.3 / 2.5.2 | Installed wheel: 871 passed, 0 skipped, 91.91% coverage; strict mypy, Twine, minimal install passed |
| 0.1.0b3 | `2e7ee0f` | macOS arm64 / 3.13.14 | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b3 | `2e7ee0f` | macOS arm64 / 3.14.6 (free-threaded build, GIL disabled) | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b3 | `193dec0` | hosted Ubuntu / 3.12, 3.13, 3.14 | 0.25.3 / locked | `ci.yml` run 39309970283: 871 passed per job |
| 0.1.0b3 | `193dec0` (tag `v0.1.0b3`) | hosted Ubuntu / 3.12.15, 3.13.16, 3.14.8 | 0.25.3 / locked | `publish.yml` run 39311796932, installed wheel: 871 passed per job; minimal install passed |
| 0.1.0b3 | PyPI upload | macOS arm64 / 3.12.12, 3.13.14, 3.14.6 (free-threaded) | 0.25.3 / — | Fresh no-cache `pip install xpint==0.1.0b3` from PyPI outside any checkout; minimal install passed |
| 0.1.0b4 | `cbb05c3` | macOS arm64 / 3.12.12 | 0.25.3 / 2.5.2 | Installed wheel: 1,026 passed, 0 skipped, 92.38% coverage; strict mypy, Twine, minimal install passed |
| 0.1.0b4 | `cbb05c3` | macOS arm64 / 3.13.14 | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b4 | `cbb05c3` | macOS arm64 / 3.14.6 (free-threaded build, GIL disabled) | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b4 | `a680e79` | hosted Ubuntu / 3.12, 3.13, 3.14 | 0.25.3 / locked | `ci.yml` run 39379428932: 1,026 passed per job |
| 0.1.0b4 | `a680e79` (tag `v0.1.0b4`) | hosted Ubuntu / 3.12.15, 3.13.16, 3.14.8 | 0.25.3 / locked | `publish.yml` run 39379661679, installed wheel: 1,026 passed per job; minimal install passed |
| 0.1.0b4 | PyPI upload | macOS arm64 / 3.12.12, 3.13.14, 3.14.6 (free-threaded) | 0.25.3 / — | Fresh no-cache `pip install xpint==0.1.0b4` from PyPI outside any checkout; minimal install passed |
| 0.1.0b5 | `95c8613` | macOS arm64 / 3.12.12 | 0.25.3 / 2.5.2 | Installed wheel: 1,077 passed, 0 skipped, 92.51% coverage; strict mypy, Twine, minimal install passed |
| 0.1.0b5 | `95c8613` | macOS arm64 / 3.13.14 | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b5 | `95c8613` | macOS arm64 / 3.14.6 (free-threaded build, GIL disabled) | 0.25.3 / 2.5.2 | Same results |
| 0.1.0b5 | `36cee92` | hosted Ubuntu / 3.12, 3.13, 3.14 | 0.25.3 / locked | `ci.yml` run 39448066389: 1,077 passed per job |
| 0.1.0b5 | `36cee92` (tag `v0.1.0b5`) | hosted Ubuntu / 3.12.15, 3.13.16, 3.14.8 | 0.25.3 / locked | `publish.yml` run 39448707095, installed wheel: 1,077 passed per job; minimal install passed |
| 0.1.0b5 | PyPI upload | macOS arm64 / 3.12.12, 3.13.14, 3.14.6 (free-threaded) | 0.25.3 / — | Fresh no-cache `pip install xpint==0.1.0b5` from PyPI outside any checkout; minimal install passed |
| 0.1.0b6 | `d82e838` | macOS arm64 / 3.12.12, 3.13.14, 3.14.6 (free-threaded) | 0.25.3 / 2.5.2 | Installed wheel passed 1,297 tests with 93.30% coverage on each interpreter. All 19 standalone audit cases, Ruff, strict mypy, Twine and the minimal installation check passed. |
| 0.1.0b6 | `0acd625` | hosted Ubuntu / 3.12, 3.13, 3.14 | 0.25.3 / locked | [CI run 49139256168](https://github.com/matthiasschabel/python-xpint/actions/runs/49139256168) passed on all three interpreters. |
| 0.1.0b6 | `0acd625` (tag `v0.1.0b6`) | hosted Ubuntu / 3.12.16, 3.13.18, 3.14.10 | 0.25.3 / locked | [Publish run 49139592738](https://github.com/matthiasschabel/python-xpint/actions/runs/49139592738) passed 1,297 tests and the minimal installation check per interpreter. |
| 0.1.0b6 | PyPI upload | macOS arm64 / 3.12.12, 3.13.14, 3.14.6 (free-threaded) | 0.25.3 / — | Fresh uncached installs of `xpint==0.1.0b6` from PyPI outside the checkout passed the minimal installation check. |

The three local 0.1.0b6 builds of `d82e838` produced identical files. The
package sources, metadata, README and license matched the release commit.

| Artifact | SHA-256 |
| --- | --- |
| `xpint-0.1.0b6-py3-none-any.whl` | `e2fc062e793e74f625acdfeda2723970ebb1b92cb47eaeb90f3df987debae9cf` |
| `xpint-0.1.0b6.tar.gz` | `855aa52b6d35d5ae0081ab86b29dbf6a715f259ea6c4d2a97306add78ea5781a` |

The tag adds only the validation record to `d82e838`. Both files downloaded
from [PyPI](https://pypi.org/project/xpint/0.1.0b6/) after publication on
2026-12-13 at 17:41 UTC matched the approved workflow artifacts and local
builds byte for byte. The [GitHub prerelease](https://github.com/matthiasschabel/python-xpint/releases/tag/v0.1.0b6)
links to PyPI. The published README matched the repository, rendered locally
with `readme_renderer`, and all its links worked without authentication.
PyPI served a browser challenge during the direct page check.

The three local 0.1.0b5 builds of `95c8613` produced identical artifacts:
`xpint-0.1.0b5-py3-none-any.whl` SHA-256 `062cea4a3e64c3e9889dc3a6094148a1174ddd269d06d1bace19aa1c6fa531ba`,
`xpint-0.1.0b5.tar.gz` SHA-256 `f2206eb2bee8126a5f425b1e1d7cfa924f5e0d1f80e397effd62a00be0486e21`.
`36cee92` differs from `95c8613` only in maintainer docs, which neither artifact
contains; `publish.yml` run 39448707095 built the same two hashes from the tag.
Published 2026-10-20 17:18 UTC from that run; PyPI's SHA-256 digests match.

The three local 0.1.0b4 builds of `cbb05c3` produced identical artifacts:
`xpint-0.1.0b4-py3-none-any.whl` SHA-256 `5d54d063665d67c18787b09ad38de7a3d66f9154b816aa29abfd820fbf898f03`,
`xpint-0.1.0b4.tar.gz` SHA-256 `09d70f6b6f00bb90d5b7bd64f315871aeabce11b8828469f873dd697c99c597c`.
`a680e79` differs from `cbb05c3` only in maintainer docs, which neither artifact
contains; `publish.yml` run 39379661679 built the same two hashes from the tag.
Published 2026-10-20 06:22 UTC from that run; PyPI's SHA-256 digests match.

The three local 0.1.0b3 builds of `2e7ee0f` produced identical artifacts:
`xpint-0.1.0b3-py3-none-any.whl` SHA-256 `92ad77e2f324ba02c855bc8cd1f416bd992cf26a5aab3c3c40959326639005a0`,
`xpint-0.1.0b3.tar.gz` SHA-256 `9e8618a419aa3aab68d67a714678df81edd79044429c90a36e737ad740d32ec7`.
`193dec0` differs from `2e7ee0f` only in maintainer docs, which neither artifact
contains; `publish.yml` run 39311796932 built the same two hashes from the tag.
Published 2026-10-19 19:51 UTC from that run; PyPI's SHA-256 digests match.

The three local 0.1.0b2 builds of `44406f4` produced identical artifacts:
`xpint-0.1.0b2-py3-none-any.whl` SHA-256 `b6ca5818f44a67859225fa64e4c5b371476e723705f2039961510f886eb472d0`,
`xpint-0.1.0b2.tar.gz` SHA-256 `65a4dfdc9b3b7d14d3add92e69630bed246eb85ae7c24b40491a57481cfd97a3`.

The three local 0.1.0b1 builds produced identical artifacts:
`xpint-0.1.0b1-py3-none-any.whl` SHA-256 `79d96702ada720c746caa986ad81aa83e82738cee60b98dfbdf2125441deac78`,
`xpint-0.1.0b1.tar.gz` SHA-256 `c72b60b015dd942cce3a5004d34448588909f522aede3b71089b29e3747d3af3`.
The public root commit differs from `350e0d6` only by dropping agent guidance,
which is not packaged, and by `.gitignore`, which the sdist includes, so its
sdist hash will differ. The uploaded artifacts are the ones built by
`publish.yml` and are checked against that run's manifest.

Published 2026-10-16 02:13 UTC from run 38838972361. PyPI SHA-256 digests match
that run's manifest: wheel `851a93c97bb8952c551f0251471a96b2139b41e907bb17d7f8ef79078b1bf487`,
sdist `9fbd7806077dc6eb85bf3ef054d046217c712bc046ab186ddcf8badd32ee28ea`. The wheel's
file contents equal a local build of the tag; the sdist files equal the tagged tree.

Record one row per configuration once the release commit is validated: test
count, coverage, and whether the run used the installed wheel
(`XPINT_REQUIRE_WHEEL=1`) or the source tree. Local macOS results and hosted
Linux CI are separate evidence; neither substitutes for the other.

What the release checks establish:

- The wheel contains `xpint/`, `py.typed`, and the license; the sdist adds the
  examples and CHANGELOG. Tests, fixtures, maintainer docs, and agent guidance are
  excluded from both.
- Pint is the only runtime dependency. `tools/check_minimal_install.py` verifies
  that optional packages are absent and refuses to run under `python -O`, which
  would strip its assertions.
- The development dependency group installs every optional dependency the suite
  uses. A few tests still use `pytest.importorskip` (xarray, pint-xarray), so check
  the skip count in release runs; it should be zero.
- Inside pytest, `XPINT_REQUIRE_WHEEL=1` asserts that `xpint` was imported from
  site-packages, so a path override cannot test the source tree by accident.

### Semantic audit at 24cfecc

On 2026-12-12, the audit compared the documented beta contracts with installed
wheels built from [24cfecc](https://github.com/matthiasschabel/python-xpint/commit/24cfeccb9996dfbe76eb661359ab4f9ac69ee00d).
The numbered findings describe that revision. The follow-up below records
the fixes and the remaining limitations.

- On macOS arm64 with Python 3.12.12, Pint 0.25.3 and NumPy 2.5.2, all 1,083
  existing tests passed with 92.52% combined statement and branch coverage.
  Ruff lint and format checks, strict mypy, Twine and the minimal wheel check passed.
- All [19 proposed regression cases](../../tests/audit_24cfecc.py) failed on
  Python 3.12.12, 3.13.14 and free-threaded 3.14.6 with the same Pint and
  NumPy versions. Only these cases ran on the latter two builds. Cases 11
  and 12 below propose improved behavior for calls that already raise.
- The probes cover selected public operations. They do not establish compatibility
  with arbitrary backends, custom contexts or a MATLAB implementation.

Run the original cases explicitly from the repository root to compare a
checkout with the audit baseline. Their filename keeps this historical
snapshot outside default pytest discovery.

```bash
uv run pytest -o addopts= -q tests/audit_24cfecc.py
```

#### Follow-up verification · 2026-12-12

The unreleased fixes cover all twelve findings. Routine regression coverage
now lives in the [NumPy](../../tests/test_numpy.py),
[temperature](../../tests/test_affine_temperature.py),
[designation](../../tests/test_designations.py), [registry](../../tests/test_registry.py),
[angle](../../tests/test_angle_dimension.py), [kind](../../tests/test_kinds.py)
and [adapter](../../tests/test_adapters.py) suites.

- The installed wheel passed 1,290 tests on macOS arm64 with Python 3.12.12,
  Pint 0.25.3 and NumPy 2.5.2. Combined statement and branch coverage reached
  93.08%. Ruff, strict mypy, Twine and the minimal installation checks passed.
- All 19 original audit cases passed against that wheel on Python 3.12.12,
  3.13.14 and free-threaded 3.14.6. The wheel SHA-256 was
  `14ffc1bef8967ecdf5d42ebd62140b04bc37b0d6a42d6e6f2e972fb5af5c8f09`.
- The review found no blocking issues. Follow-up tests confirmed that
  `Quantity.clip` rejects positional and keyword output buffers before writing
  and that labeled Kelvin conversions diagnose incompatible temperature roles.
  Pint's [mixed-scale comparisons](../compatibility.md#comparison-and-extraction)
  remain unchanged. Ordinary and delta indexed assignments into unmasked arrays
  can still drop input masks, as described in the [README](../../README.md#numpy-arrays).
- All 85 semantic safety benchmarks completed. In the same local development
  environment, median designated `m_as` time fell from 100.6 to 50.5 µs
  across five batches of 500 calls. Profiling 1,000 calls counted 1,000 xpint
  target parses, down from 2,000. Parsing a product of 64 separately labeled
  metres fell from 4.44 to 1.37 ms per call across three batches of ten.
  These local timings are workload-specific.

#### QA review · 2026-12-12

- **Problem** — Comparing the candidate with `24cfecc` exposed two regressions.
  Plain `Measurement` fills tried to read quantity-only metadata. Masked array
  methods inherited the top-level NumPy signatures, which misidentified a
  positional fill value as an output buffer and rejected valid sort options.
  Invalid fill sources also leaked attribute errors.
- **Resolution** — Normalize fill inputs through the existing quantity and
  measurement checks before mutating the destination. Bind masked methods
  against their own signatures so that positional options work and output
  buffers still reject before a write. Seven regression cases failed on the
  candidate and passed after correction.
- **Files affected** — `src/xpint/registry.py`, `tests/test_measurement.py`,
  `tests/test_numpy.py`, `README.md`, `CHANGELOG.md` and this validation record.
- **Reviewed by** — Codex (GPT-6).

The revised wheel passed all 1,297 routine tests and all 19 original audit
cases on macOS arm64 with Python 3.12.12, 3.13.14 and free-threaded 3.14.6,
Pint 0.25.3 and NumPy 2.5.2. Each full run reached 93.30% combined coverage.
The wheel SHA-256 was
`e9f24f25e5e64e8ad4c3bba46b14a1d62a7e39484bc679fa81d507802f7466ae`.
Ruff, strict mypy, Twine and the minimal installation check passed. The
wheel and sdist excluded the audit evidence and local review logs.

#### Original findings at 24cfecc

In the examples, `u` is a `SemanticRegistry` and `Q` is `u.Quantity`.
Line references refer to `src/xpint/registry.py` at the audited revision
unless otherwise indicated.

#### High priority · Silent changes and lost safeguards

##### 1. A rejected fill can rescale existing data · lines 1793–1814

Filling a read-only Energy array containing [1, 2] J with 3 kJ raises ValueError. The original array now claims to contain [1, 2] kJ. Reading it back in joules returns [1000, 2000]. A nonscalar fill also fails after changing units, leaving designated text inconsistent with physical conversion.

Pint replaces the unit container before the magnitude write. xpint refreshes the other fields only on success. Validate the replacement and prepare metadata first, fill the magnitude, then commit units, factors, kind and dimensionality together. Preserve Pint's unit replacement on successful fills. Check rejected writes against a snapshot of magnitudes, aliases, units and designations.

##### 2. A plain fill accepts foreign definitions · lines 1794–1800

The receiving registry defined a unit as 2 m and the source registry defined it as 3 m. Filling with one source unit silently yielded 2 m per element. The unclassified path skips registry ownership checks. Check ownership before branching on classification. Reject foreign sources even when their definitions currently agree.

##### 3. Temperature arithmetic can display the wrong unit · lines 499–513, 707–726, 1122–1139

Adding `9 delta_degF[bath]` on the left to an absolute `300 K[bath]` on the right yields the correct physical 305 K. Its printed unit is `delta_degree_Fahrenheit[bath]`. Reversing the operands gives `kelvin[bath]`. Labeling the result of 20 °C minus 10 °C similarly prints an absolute Celsius unit. Such text can mislead a reader or fail on import.

The common result helper inherits the left factors even when the output scale changes. Use the absolute operand's factors for Delta + Absolute and rebuild the difference factors on Absolute − Absolute. Follow the existing `np.diff` approach. Check both operand orders, later labeling, in-place variants and text round trips.

Converting a labeled absolute Kelvin value to Celsius also produces `degree_Celsius[bath]`, which the parser forbids. The fallback after failed designation adoption can manufacture this representation. Given the current ban on designated absolute units, reject that target explicitly or define a reversible representation before permitting it.

##### 4. In-place temperature arithmetic loses masks · lines 830–850

For Celsius [10, 20] and a delta [1, masked], ordinary addition gives [11, masked]. In-place addition gives [11, 20]. Subtraction has the same issue. The staged `np.copyto` transfers the data while ignoring the computed mask. Preserve data and mask together, including any new mask on the right. Reject an unrepresentable result before mutation. Test against the out-of-place result and inspect mask and values independently.

##### 5. Checked extraction can discard a designation · lines 1191–1217

Inside `with u.context("sp")`, `Q(500, "nm[light]").m_as("Hz")` returns approximately 5.996 × 10¹⁴. The corresponding `to("Hz")` still has a designation. The plain-target guard only runs for identical dimensionalities. A working context bypasses it.

Preserve the original target before adoption. For different dimensions, allow physical conversion to raise the appropriate error if impossible. If it succeeds, require the explicit matching signature before returning a number. Test inactive and active contexts, mismatched labels and ordinary physical incompatibility. Reuse the resolved target as described under performance.

##### 6. Pickling changes fractional dimensions · lines 3305–3309, 3340–3344

Both reconstruction functions format the saved physical container as text. A floating exponent of 1/3 becomes 0.333333 after a pickle round trip, even with the same application registry. The restored quantity cannot convert to the original unit. Its designation can still display 1/3. This also affects ordinary units and results of `np.cbrt`.

Validate each unit name against the selected registry and reconstruct from the original name/exponent mapping, retaining exponent types and precision. Keep unknown-unit diagnostics and mode selection. Check exact dimensional structures, equality and conversion after round trips.

##### 7. NumPy zeros_like drops every unit and classification · lines 2156–2164

For Energy, designated metres and absolute Celsius, `np.zeros_like(q)` returns an ndarray. The current branch only attaches state if Pint already returned a quantity. Pint 0.25.3 returns a bare array here. For classified inputs, create zeros from the magnitude and explicitly reconstruct the result with the source units and state. Test dtype and shape overrides, zero-length inputs and masked arrays. Preserve the ordinary Pint path.

#### Medium priority · Equality, output handling and incomplete operations

##### 8. Unit and quantity equality depends on order · lines 1375–1406, 2395–2410

For `x = Q(1, "m[x]")`, `x.units == x` is true and `x == x.units` is false. The same happens with ordinary metres. Dictionary lookups can depend on which object was stored. The quantity comparison creates a normalized quantity for semantic checks, then passes the original Unit to Pint. Use the normalized operand through the physical comparison. Retain structural Unit-to-Unit equality and test both lookup directions. The test at `tests/test_designations.py:729` checks only the Unit-left case.

##### 9. Equal quantities can hash differently · lines 1409–1423

In default angle mode, an AngularVelocity of 1 rad/s and its conversion to Hz compare equal in both directions. Their hashes differ and dictionary lookup fails. Physical base units can retain a dimensionless radian. Use a canonical physical key consistent with equality, including normalized dimensions and magnitude, registry and semantic state. Preserve distinct dimensions in angle mode. Include regression cases for dimensionless factors, mixed scales and both dictionary insertion orders.

A separate probe found that ordinary 0 m compares equal to integer zero and hashes differently. Decide explicitly how to reconcile Pint's zero shortcut with the dictionary contract. A change to zero equality may affect callers. Document the choice and test it alongside angle cases.

##### 10. Positional outputs bypass the keyword guard · lines 1702–1729, 2092–2105

`np.stack((x, x), 0, out)`, `np.concatenate((x, x), 0, out)`, `x.round(0, out)` and `x.take([0, 1], None, out)` all wrote Energy magnitudes to bare arrays. Keyword output targets are rejected. Only reductions and certain index functions receive positional normalization. Normalize all supported output-bearing calls before either fast path. Use explicit argument positions for builtins without inspectable signatures. Check that a sentinel output remains unchanged on rejection.

##### 11. Compatible offset assignment fails · lines 1825–1830

Assigning 32 °F to an element of a Celsius array raises DimensionalityError for the quotient °F/°C. The delegated assignment assumes multiplicative conversion. For compatible absolute quantities, convert to the destination scale first and assign its magnitude. Keep the existing role, kind, designation and registry checks. Cover both scales, slices, masks and invalid mixed roles.

##### 12. A designated wraps declaration leaks a Pint assertion · _adapters.py lines 34–39, 61–72

`u.wraps(None, "m[x]")(lambda x: x)(Q(1, "m"))` raises an internal AssertionError. String declarations containing brackets skip validation. Recognize a designated unit token separately from a dimension expression or relative-unit declaration. Reject unsupported declarations before invoking Pint with an actionable TypeError. Apply the same rule to return specifications. Preserve valid `=A` expressions.

#### Simplification and test design

- Keep the dynamically bound classes together. Extract the repeated dimension, designation, role and kind checks shared by ordinary and in-place addition. Keep mutation and numerical execution separate. Maintain physical error precedence and the logarithmic exception.
- Consolidate the identical contribution accumulation in `designations.py:170` and `:206`. Keep zero totals available for cancellation and filter them only when emitting a signature. Avoid a global cache keyed by arbitrary user labels.
- Centralize NumPy argument validation and result wrapping. Explicitly state which operations return bare indices, physical quantities or preserved semantic quantities. Exercise each allowlisted operation on one kind, designation and affine input through public APIs. Use paired checks for operation order, method and function forms, positional and keyword options, failures and round trips.
- Align the broad staging language in `docs/architecture.md` with the narrower README guarantee. Ordinary kinded += already has a documented partial-write limitation. The fill and mask problems above have distinct causes.

#### Performance priorities

Warm local medians in microseconds from `benchmarks/benchmark_semantic_safety.py`, five batches per case, target 0.012 seconds, sizes 0 (scalar), 4 and 1,000,000. Both backends completed all 85 cases. Pint supplies the corresponding physical arithmetic. These are local comparisons, sensitive to allocator, hardware and workload. See [xpint data](../../benchmarks/results/24cfecc/xpint.json) and [Pint data](../../benchmarks/results/24cfecc/pint.json).

| Operation | xpint µs | Pint µs |
|---|---:|---:|
| Plain scalar addition | 3.32 | 2.24 |
| Kinded scalar conversion to Unit | 10.10 | 3.37 |
| Designated scalar division with automatic reduction | 60.05 | 10.36 |
| Kinded addition, one million elements | 448 | 461 |
| Kinded in-place multiplication by one, one million elements | 691 | 110 |
| Kinded in-place conversion pair, one million elements | 1,623 | 245 |

1. **Resolve a designated extraction target once.** In a separate cProfile run, 1,000 calls to `Q(5, "mmol[O2]/L").m_as("mol[O2]/L")` with the source constructed once made 2,000 xpint unit parses. The method resolves the target, then calls `to` with the original string. Reuse the resolved object after validating explicit designations. In five batches of 500 calls, the median per call was 99.7 µs with the string, 55.0 µs for `to` with the string, and 14.8 µs for `m_as` with a prebuilt target. Those times measure current alternatives. Benchmark the actual change separately.
2. **Keep staging safety.** The million-element in-place operations took about six times the Pint time and roughly 8 MB of extra traced memory. The buffer protects aliasing and failure behavior. First profile a representative workload. Any faster path should pass read-only, casting, mask, view, alias and failure tests before adoption.
3. **Only optimize long expressions if workloads warrant it.** The parser merges and sorts the entire accumulated factor list per token. A local probe with 4, 16 and 64 distinct labels took roughly 109, 556 and 4,427 µs per parse. Consider collecting powered factors and merging once. Verify cancellation, slot powers and offset handling against the current parser.

#### Original suggested sequence

First repair fill and affine mutation, then reconcile output factors and checked conversions. Next address pickle fidelity, NumPy results and equality. Complete the remaining input guards and refactors behind the regression cases. Repeat the installed-wheel checks and measure designated extraction again. Keep each behavior change and its tests together.

### Language-neutral conformance

[semantic_conformance.json](../../tests/fixtures/semantic_conformance.json) is
schema version 1 with scalar cases. Its [Python consumer](../../tests/test_conformance.py)
uses public APIs and the default (dimensionless-angle) registry. No MATLAB
consumer has run, so the fixture is a contract candidate, not evidence of parity.
Parse cases hold only behavior meant to be shared: registry designation slots
(`mM[Fe]`, prefixed molar units) are xpint-specific and tested in the Python
suite instead, as is plain-target designation adoption.

- Operands give a magnitude, a unit name, an optional kind, and an optional
  factor designation. Unit names may map to each library's spelling.
- Operations are `add`, `subtract`, `multiply`, and `divide`; consumers map them
  to native APIs without evaluating source text.
- A successful expectation gives the reporting unit, magnitude, kind,
  temperature role, and sorted designation signature. Signature rows hold a
  physical dimension name, an opaque label, and a rational exponent as text; a
  volume label contributes exponent 3 to length. Conversion to the reporting
  unit must preserve the signature.
- The error category `semantic_mismatch` means rejection, not a sentinel value;
  each consumer maps it to its own exception type.
- Both tolerances are 1e-12, sized for scale and offset rounding in these short
  expressions, not as a general scientific tolerance.

Extend the cases only together with the other consumer's owner.

### Performance

```bash
uv run python benchmarks/benchmark_pint_passthrough.py
uv run python benchmarks/benchmark_semantic_safety.py --backend pint
uv run python benchmarks/benchmark_semantic_safety.py --backend xpint
uv run python benchmarks/benchmark_semantic_safety.py --source-root /path/to/other/src
```

Run source variants in fresh processes, rotate their order, and record Python,
Pint, NumPy, hardware, and source revisions. The safety harness writes JSON to
stdout and diagnostics to stderr, and reports timings and traced allocations
separately. Compare equal dtype, alias, shape, and failure contracts. Ratios are
diagnostics, not CI assertions.

Indicative ratios to Pint on 1,000-element arrays and scalars (Python 3.12, Pint
0.25.3, NumPy 2.5.2, Apple silicon, 2026-10-15): unclassified arithmetic about
1.4–1.5×, kinded addition about 1.5×, kinded multiplication about 3×, `to()`
about 1.35×. The cost is the classification checks and result construction.
Staged in-place NumPy operations (powers, `ito()`, temperature-role addition and
subtraction, classified multiplication and division) also copy the buffer so
that a failure leaves values and metadata unchanged; that copy grows with array
size and is deliberate. Temperature-role `+=` and `-=` commit their computed
result directly when its shape and dtype match a writable destination, so they
hold one temporary buffer rather than two (at 1M float64 elements: 0.81 ms
versus 1.34 ms before, Pint 0.17 ms).

## Alternatives Considered

Editable-install tests do not establish wheel correctness. Silently skipped
optional tests hide adapter gaps. Microbenchmark ratios without controlled
variance cannot support performance-neutrality claims.

## Deferred Work

Hosted Windows CI, a broader dependency matrix, and the MATLAB conformance
consumer.

## Next Steps

Fill in the release row from the validated release commit. Keep changed
contracts in [architecture](../architecture.md) and
[compatibility](../compatibility.md), and public behavior changes in the root
CHANGELOG.
