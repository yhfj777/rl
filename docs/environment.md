# Environment

The retained-data evaluation used:

| Component | Version |
|---|---|
| Python | 3.10.20 |
| PyTorch | 2.5.1+cu124 |
| NumPy | 2.2.6 |
| pandas | 2.3.3 |
| SciPy | 1.15.3 |
| pytest | 8.4.2 |
| CUDA runtime | 12.4 |
| GPU | NVIDIA L20 |

The four-method Hard comparison ran on CPU. The GRU-MT validation also included
CUDA inference. These versions describe the evaluated environment.
`requirements.txt` contains broader supported package ranges.

For a CPU environment, create a Python 3.10 virtual environment and install:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 pytest==8.4.2
```

For CUDA, select the matching wheel using the
[official PyTorch instructions](https://pytorch.org/get-started/previous-versions/).
