# Third-Party Code, Permissions, and License Notices

## Scope of the repository license

The root `LICENSE` file applies the MIT License only to original software
contributions authored by Qianglin Wen, to the extent that he holds or has
obtained the rights necessary to license those contributions.

The repository also contains third-party-derived components. Those components
are excluded from the root MIT grant and remain subject to the upstream
licenses or separate permissions identified below. The presence of a component
in this repository does not imply that it is relicensed under MIT.

## MDPOD-derived public-grid simulator

Source: [MDPOD](https://github.com/callmespring/MDPOD).

The public-grid experiment adapts the ride-hailing simulation associated with
MDPOD. The upstream demonstration notebook implements a synthetic grid setting
inspired by *Large-Scale Order Dispatch in On-Demand Ride-Hailing Platforms:
A Learning and Planning Approach*.

The adapted simulator is included in this artifact under separate permission
reported by the project maintainer. The local implementation adds batched
simulation, city-time calibration, and a controlled subsidy data-generating
process. It is an adaptation, not an unmodified upstream implementation.

This separate permission is not a repository-wide MIT license. The permission
record is described in [LICENSES/MDPOD-PERMISSION.md](LICENSES/MDPOD-PERMISSION.md).
Downstream users should not assume that the MDPOD-derived files are covered by
the root MIT license.

## Conservative Q-Learning (CQL)

Source: [CQL](https://github.com/aviralkumar2907/CQL).

The CQL baseline is adapted to the budget-constrained subsidy allocation
setting and this project's experimental protocol. The upstream repository
does not expose a repository-level LICENSE file at the referenced source.

The project maintainer reports that separate permission is available for
including the adapted CQL component in this artifact. This permission is not
a general MIT license and does not imply that downstream users may reuse,
modify, or redistribute the CQL-derived component beyond the permission
actually granted. See [LICENSES/CQL-PERMISSION.md](LICENSES/CQL-PERMISSION.md).

## Model-Based Offline Policy Optimization (MOPO)

Source: [MOPO](https://github.com/tianheyu927/mopo).

The upstream MOPO repository provides an MIT License. The upstream copyright
and license notice are reproduced in
[LICENSES/MOPO-MIT.txt](LICENSES/MOPO-MIT.txt). Local adaptations for this
project remain identified as adaptations.

## PiNet

Source: [PiNet](https://github.com/antonioterpin/pinet).

The upstream PiNet repository provides the Apache License, Version 2.0.
The upstream license text and copyright notice are reproduced in
[LICENSES/PINET-APACHE-2.0.txt](LICENSES/PINET-APACHE-2.0.txt).

## HardNet

Source: [HardNet](https://github.com/azizanlab/hardnet).

The upstream HardNet repository provides the Apache License, Version 2.0.
The upstream license text is reproduced in
[LICENSES/HARDNET-APACHE-2.0.txt](LICENSES/HARDNET-APACHE-2.0.txt).
Retain any applicable upstream copyright and attribution notices in files
derived from this project.

## Other dependencies

External Python packages listed in the requirements files are installed
separately and remain subject to their respective licenses and terms.

## Data availability

The confidential A/A marketplace records and derived calibration files are
not included in this repository. See [DATA_AVAILABILITY.md](DATA_AVAILABILITY.md)
for the public and restricted data scope.
