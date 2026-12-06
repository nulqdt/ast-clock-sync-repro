# License Scope and Third-Party Notices

This repository uses different licenses for different classes of material.

## Copyright

Copyright (c) 2026 The Authors.

This copyright notice applies to the original source code, the original aggregate summary
datasets, and the original manuscript figures in this repository. Third-party GNSS products
(IGS, CODE/AIUB, GFZ) and publisher PDFs are not covered by this notice or by the MIT /
CC BY 4.0 licenses above.

| Material | License | Location |
|---|---|---|
| Original source code (Python/MATLAB scripts, configs, manifests) | MIT | `LICENSE` |
| Original aggregate summary datasets | CC BY 4.0 | `results/`, `results_summary/` |
| Original manuscript figures | CC BY 4.0 | `figures/Fig1.pdf`–`Fig9.pdf` |
| Third-party GNSS products (IGS, CODE/AIUB, GFZ) | Provider terms; not redistributed | downloaded inputs only |
| Publisher PDFs / externally sourced literature | Provider terms; not included | — |

The root `LICENSE` file contains the MIT text and applies to the original source code only. It does not apply to the original summary datasets or figures, which are released under CC BY 4.0, nor to any third-party material.

CC BY 4.0: https://creativecommons.org/licenses/by/4.0/

Third-party GNSS products are not redistributed in this repository. See README Part B for the official download and preparation workflow.

## Verification scope

The release audit verified (i) file integrity and absence of restricted third-party data, (ii) statistical reproduction from the shipped summary tables (9 Table S18 contrasts, 10,000-draw cluster bootstrap, Holm-Bonferroni, exact 2^20 sign-flip checks), and (iii) the observer code path via a bounded smoke replay. It did not execute the full public download → prepare → replay chain end-to-end; readers should follow README Part B to obtain and prepare the third-party inputs.
