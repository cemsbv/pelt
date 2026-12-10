[![Crates.io][ci]][cl] [![pypi][pi]][pl] ![MPL-2.0][li] [![docs.rs][di]][dl] ![ci][bci]

[ci]: https://img.shields.io/crates/v/pelt.svg
[cl]: https://crates.io/crates/pelt/
[pi]: https://badge.fury.io/py/pelt.svg
[pl]: https://pypi.org/project/pelt
[li]: https://img.shields.io/crates/l/pelt.svg?maxAge=2592000
[di]: https://docs.rs/pelt/badge.svg
[dl]: https://docs.rs/pelt/
[bci]: https://github.com/cemsbv/pelt/workflows/ci/badge.svg

Changepoint detection with Pruned Exact Linear Time.

## Usage

### Python

```python
from pelt import predict

predict(signal, penalty=20, segment_cost_function="l1", jump=10, minimum_segment_length=2)
```

### Rust

```rust
use std::num::NonZero;
use pelt::{Pelt, SegmentCostFunction};

// Setup the structure for calculating changepoints
let pelt = Pelt::new()
  .with_jump(NonZero::new(5).expect("Invalid number"))
  .with_minimum_segment_length(NonZero::new(2).expect("Invalid number"))
  .with_segment_cost_function(SegmentCostFunction::L1);

// Do the calculation on a data set
let penalty = 10.0;
let result = pelt.predict(&signal[..], penalty)?;
```

## Run locally

```sh
# Install maturin inside a Python environment
python3 -m venv .env
source .env/bin/activate
pip install maturin numpy

# Create a Python package from the Rust code
maturin develop

# Open an interpreter
python

>>> from pelt import predict
>>> import numpy as np
>>> signal = np.array([np.sin(np.arange(0, 1000, 10))]).transpose()
>>> predict(signal, penalty=20)
```

## Benchmarks

> [!WARNING]
> Like all benchmarks, take these with a grain of salt.

### Python

Comparison with [ruptures](https://centre-borelli.github.io/ruptures-docs/code-reference/detection/pelt-reference/):

| Cost Function | Data Points | Data Dimension | Mean `pelt` | Mean `ruptures` | Times Faster |
| -- | -- | -- | -- | -- | -- |
| _L2_ | _100_ | _1D_ | 1.813 μs | 2.535 ms | **1397.9x** |
| _L2_ | _100_ | _2D_ | 2.174 μs | 2.540 ms | **1168.3x** |
| _L2_ | _1000_ | _1D_ | 80.893 μs | 154.335 ms | **1907.9x** |
| _L2_ | _1000_ | _2D_ | 44.111 μs | 79.310 ms | **1798.0x** |
| _L2_ | _10000_ | _1D_ | 45.847 ms | 10.518 s | 229.4x |
| _L2_ | _10000_ | _2D_ | 2.441 ms | 1.438 s | 588.9x |
| _L1_ | _100_ | _1D_ | 8.898 μs | 4.089 ms | 459.5x |
| _L1_ | _100_ | _2D_ | 19.306 μs | 4.328 ms | 224.2x |
| _L1_ | _1000_ | _1D_ | 188.143 μs | 146.811 ms | 780.3x |
| _L1_ | _1000_ | _2D_ | 2.959 ms | 509.883 ms | 172.3x |
| _L1_ | _10000_ | _1D_ | 6.313 ms | 13.758 s | **2179.5x** |
| _L1_ | _10000_ | _2D_ | 121.859 ms | 25.323 s | 207.8x |

<details>

<summary>Command</summary>

```sh
maturin develop
python benches/bench_compare.py
```

</details>

## Profile

<details>

<summary>Command</summary>

```sh
cargo build --example simple --profile profiling \
 && samply record target/profiling/examples/simple tests/signals-large.csv
```

</details>

## Credits

- [fastpelt](https://github.com/ritchie46/fastpelt)
- [ruptures](https://centre-borelli.github.io/ruptures-docs/code-reference/detection/pelt-reference/)
