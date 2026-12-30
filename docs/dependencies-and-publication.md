# Dependencies and publication readiness

**Status: source-only candidate; publication and license choice not approved.** This is a local evidence inventory, not legal clearance or a new license grant. The controller's API, configuration, local UI, and process management can be reviewed and released separately from model weights and inference engines. A release must not describe Volt as an independent Gemma computation engine if it delegates inference to llama.cpp/ggml.

No external source, package registry, or license website was consulted. The evidence below describes only the particular locally examined artifacts, not every upstream version. `RUNTIME_ROOT`, `ASSET_ROOT`, and `PROJECT_ROOT` denote operator-selected locations; the release must contain no machine-specific absolute paths.

## llama.cpp / ggml / Unsloth: mixed-license build

- The older local trees `RUNTIME_ROOT/llama-b13638/LICENSE`, `RUNTIME_ROOT/llama-b13638-cuda-vulkan/LICENSE`, and `RUNTIME_ROOT/unsloth-b13559-79559e3/LICENSE` contain the MIT notice for the ggml authors. This is evidence for those copies, **not** a blanket MIT designation for every fork or binary.
- The exact accelerated-profile backend is `RUNTIME_ROOT/unsloth-b13729-cuda13-older/`. Its `BUILD_INFO.txt` and `UNSLOTH_PREBUILT_INFO.json` identify `unslothai/llama.cpp`, ref `b13729-mix-2232914`, commit `e555b548a7eff0d99e43a1360e3987d3497a4c02`, Linux x64 CUDA 13.3, shared libraries, dynamic OpenSSL and C++ runtime. A provenance record identifies the build; it does not itself grant redistribution rights.
- The same build's `THIRD_PARTY_LICENSES.txt` explicitly includes **both llama.cpp MIT and `LICENSE-Unsloth-AGPL-3.0`**. Its embedded README says unmarked llama.cpp files are MIT, files by Unsloth AI marked `AGPL-3.0-only` are AGPLv3-only, and other projects retain their named licenses. Thus the exact build is **not established to be MIT-only**. The notice also covers glimmer-turbo, nlohmann/json (MIT), Shaderc/SPIRV-Tools-related notices, GCC's OpenMP runtime (`libgomp.so.1`, GPL-3.0 with GCC Runtime Library Exception), and other license texts.
- No exact corresponding source tree and per-file license mapping for this mixed prebuilt were verified locally. Do not copy the bundle, any of its shared libraries, or its code into a Volt release before establishing the actual covered files, applicable obligations, notices, build provenance, and source provision (including any applicable AGPL network-use obligation). The GCC runtime exception is not a blanket exception for other dependencies. A separate local subprocess is an architecture boundary, not a legal determination or an automatic AGPL exemption.

**Portable approach:** support a user-selected, compatible local runtime executable, not a bundled one. Keep exact-build checks for fingerprint-pinned features and fail closed on mismatches. Users obtain and use their runtime under its own applicable terms. Document tested runtime/version, without claiming external “MIT only” status or distributing its bits. If a binary package or internet-facing hosted offering is considered later, conduct a new specific dependency and license review first.

Local evidence fingerprints (SHA-256; optional reproducibility identifiers, not license grants):

- b13729 `BUILD_INFO.txt`: `dcec8cbd74d1122b601964fbcdf5db594a1b1595fac6dc803b55e11fe17b4b40`
- b13729 `THIRD_PARTY_LICENSES.txt`: `84ada6e9086628adaba7943003f227d7a8d8b0923e13737ab07e77870fa302d6`

## NVIDIA CUDA and other system libraries

The b13729 build information says the CUDA runtime is **not included** in the prebuilt and requires `libcudart.so.13`, `libcublas.so.13`, and `libcublasLt.so.13`. The examined local setup resolves these through links to another existing CUDA bundle. That other directory has a llama.cpp MIT license; no applicable NVIDIA CUDA redistributable terms or component-specific grant was verified there. NVIDIA-related text in the Shaderc notices is not evidence that CUDA runtime binaries are redistributable under that notice.

Require operator-installed CUDA libraries and driver for GPU use. Do not ship their files or machine-specific symlinks, nor copy OpenSSL, libc++, libstdc++, glibc, OpenMP runtime, or other system shared libraries. A binary release would need a separate exact component/license/provenance inventory; verify NVIDIA's applicable redistribution terms before copying any GPU library. The source-only project should work with explicit operator configuration, and explain when required runtime components are missing.

## Python / browser dependencies

The examined local environment was Python 3.14.8 with aiohttp 3.14.5. The controller imports aiohttp and the Python standard library. The following **version-specific** declarations and license files were observed using installed distribution metadata. They are not a license grant for Volt or for other package versions.

| Local dependency | Version | Declared license | Local license evidence (distribution-relative) |
|---|---:|---|---|
| aiohttp | 3.14.5 | Apache-2.0 AND MIT | `dist-info/licenses/LICENSE.txt`; `dist-info/licenses/vendor/llhttp/LICENSE` |
| aiohappyeyeballs | 2.7.1 | PSF-2.0 | `dist-info/licenses/LICENSE` |
| aiosignal | 1.4.0 | Apache 2.0 | `dist-info/licenses/LICENSE` |
| attrs | 26.1.0 | MIT | `dist-info/licenses/LICENSE` |
| frozenlist | 1.8.0 | Apache-2.0 | `dist-info/licenses/LICENSE` |
| multidict | 7.3.0 | Apache-2.0 | `dist-info/licenses/LICENSE` |
| propcache | 0.5.4 | Apache-2.0 | `dist-info/licenses/LICENSE` and `NOTICE` |
| yarl | 1.25.1 | Apache-2.0 | `dist-info/licenses/LICENSE` and `NOTICE` |
| idna | 3.22 | BSD-3-Clause | `dist-info/licenses/LICENSE.md` |

aiohttp additionally declares conditional `async-timeout` (Python <3.11) and `typing_extensions` (Python <3.13); neither was present in the inspected environment. Its optional speedups have further dependency conditions. Do not assume license/version approval for these absent or optional packages; inventory them if supported or bundled. Python itself is operator-supplied. Keep dependency declarations/pins in the project instead of distributing a virtual environment, interpreter, or wheels. If any dependency is vendored later, preserve its full applicable license/NOTICE and copyright attribution, including nested vendored code, and audit the exact distribution.

The examined UI entry point references project-local CSS/JS (`web/styles.css`, `web/app.js`). Before release verify all UI assets and snippets (including icons, fonts, and images), not just these two references, are redistributable. Do not copy external artwork, model cards, or logos to make a release appear affiliated with upstream projects.

## Basalt Ampere

Basalt's local `LICENSE` contains an MIT notice; its separate `THIRD_PARTY_LICENSES` must accompany any applicable code distribution. The native-hybrid tree has analogous notices. Basalt's independent Gemma adapter expects a different packed representation, not the current GGUF. Volt's portable controller should **not require Basalt or native-hybrid** to manage a compatible llama.cpp backend. Do not copy these source trees, packs, binaries, assets, or converter code into the release.

## Model checkpoint and assistant

The target checkpoint is `ASSET_ROOT/Jumping-Omni-Gemma-4-26B-A4B-Uncensored.i1-IQ4_XS.gguf`. A header-only examination of its actual GGUF metadata established:

- `general.license = apache-2.0`
- base model: Google Gemma 4 26B A4B It
- source: `master-is-six/Jumping-Omni-Gemma-4-26B-A4B-Uncensored`
- quantized publication: `mradermacher/Jumping-Omni-Gemma-4-26B-A4B-Uncensored-i1-GGUF`

This is a derivative checkpoint; an embedded metadata field is not full license/NOTICE provenance, nor did the local audit establish all rights of each conversion or modification. No matching standalone target license/notice/source artifact was found beside the inspected target. Do not ship weights, redistribute them, alter their licensing claims, or present the metadata as verified permission for every portion of the derivative.

The local `gemma-4-26B-A4B-it-assistant.Q4_K_M.gguf` header identifies Apache-2.0. Its local `.source.md` model card identifies Google's original assistant and AtomicChat's quantized conversion as Apache-2.0; `.LICENSE` contains Apache-2.0. The local `gemma-4-26B-A4B-it-assistant.head-Q4_0.gguf.NOTICE` identifies the upstream conversion revision `eeebdeea5340e5d184ca4140ec7e7e371e0fe761` and the local modification of the tied proposal-head tensor from Q6_K to Q4_0 using llama.cpp b13638. The target model did not change. These are stronger local provenance records than a filename alone, but no model release is needed or authorized for Volt. If anyone proposes distributing the assistant derivative later, verify the upstream revision/license, retain all applicable notices/attribution, describe modifications, and resolve any remaining rights questions. Its local license text SHA-256 is `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`.

**Default policy: neither GGUF model nor assistant is included.** The operator supplies legitimately obtained local files. Volt must not fetch weights silently, substitute checkpoints, or offer any download that the controller does not actually provide.

## Native acceleration module: provenance review required

The experimental native module family (`libgemma-decode.so`, `libgemma-stable-tuned.so`, `libgemma-stable-max.so`) originated as local optimization work. That provenance does not by itself establish public redistribution clearance for every embedded implementation fragment or linked dependency.

- `gemma-decode/README.md` states that its `include/` holds ggml headers from a local llama source tree under MIT. The accompanying `include/LICENSE` is indeed MIT (SHA-256 `94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d`). This copied-header notice must stay intact if those headers are ever distributed; it does not license the entire module or the linked runtime.
- The stable-max module's source contains a manually represented pinned graph ABI in `src/reserve.hpp` (size/layout assertions), C/C++ symbol interposition and runtime lookups in `src/continuation/maxround/packed.cpp`, low-level quantized structures, codebook and VNNI kernel implementation in `packed.hpp`, and imported header copies in `src/base/include/`. These are version-specific local experiments involving external ABI details and quantization formats. The audit did not establish the upstream origin/license of each table, structure, or implementation fragment, nor did it establish a complete source-only provenance record proving that the rest is clean-room. No independent file-level SPDX/copyright grant for these native implementations was found.
- `stable-max/build.sh` links to the exact mixed Unsloth/ggml prebuilt; ELF inspection confirms dependencies including `libggml-base.so.1` and `libgomp.so.1`. Its dynamic interposition and linkage must be evaluated together with the actual upstream source/license split before deciding how a module can be conveyed. Do not copy or claim a public license for it merely because its benchmark or ABI was locally verified.

**Omit this native source and all native acceleration binaries by default** from a clean public Volt distribution. A separately supplied/pinned stable module may be referenced as an optional local integration only where genuinely configured/validated; no module or speed claim is inherited by a clean install. At minimum any future native-source release needs exact file-by-file provenance, contributor authorization, applicable upstream notices, corresponding-source/build record, and a conscious compatibility/license decision. Keep private experiment archives and raw benchmark artifacts private unless separately reviewed and approved for release.

## Release checklist

- [x] Owner authorized the public `rostersdom/volt-local-inference` repository and selected MIT for original Volt controller/UI source, docs and tests. External runtime, model weights and optional native modules remain excluded.
- [ ] Confirm controller-only source provenance and review all files for copied snippets, third-party notices, and UI asset rights. A local modification or a lack of copyright headers is not a public license.
- [ ] Use a strict release-file allowlist: controller source, approved UI, documentation, tests, and dependency declarations. Exclude all GGUF/.basalt/checkpoints, runtime and native binaries, build folders, .venv, linked CUDA/system files, copied external headers/source, private configuration/history/logs/reports, credentials and identifiers.
- [ ] Make configuration portable with explicit runtime/model locations and clean imports rather than executing a private existing project or relying on personal absolute paths. Remove personal data and developer-path examples from the release. Test a new checkout with only supplied dependencies, and clear failures if they are missing or incompatible.
- [ ] State the supported upstream runtime versions, separate local optional stable profile, and truthful measured performance; do not imply independence from llama.cpp or bundled acceleration if not present.
- [ ] Produce a dependency manifest/SBOM for the actual release, including optional extras if enabled. Verify the exact dependency license/source obligations and NOTICE inclusion if redistributing anything. Recheck when versions or distribution method change.
- [ ] If distributing binaries, runtime forks, native modules, models, or deploying a hosted service, request a specific further license/provenance assessment. The mixed MIT/AGPL runtime, NVIDIA redistribution terms, and native module provenance remain unresolved.

The audit originally ran before the publication decision. The owner subsequently selected MIT for the original Volt controller/UI, documentation and tests, and approved publication of this source-only tree on GitHub. All third-party redistribution exclusions remain in effect.
