# FlexSpGEMM

CUDA implementation of *FlexSpGEMM: Adaptive Tiling and Hybrid Execution for SpGEMM on Modern GPUs*.

FlexSpGEMM computes sparse matrix products $C = AB$ on NVIDIA GPUs. A LightGBM model selects the tile shape and density threshold for each product. FlexSpGEMM assigns output tiles to CUDA cores or Tensor cores based on their density.

## Build and run

Tested on Linux with an NVIDIA A100, CUDA 11.8 and GCC 11.

```bash
export PATH=/usr/local/cuda-11.8/bin:$PATH
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11"
make -j8
bin/flexspgemm --tile 16 16 -d 0 -aat 0 -tau 0.25 -csr2tile gpu data/test/bundle1.mtx
```

The example computes $A^2$ for [bundle1](data/test/bundle1.mtx) in double precision and compares the result with cuSPARSE.

| Option | Description |
| --- | --- |
| `--tile M N` | Tile dimensions, each 8, 16 or 32 |
| `-d` | GPU ID |
| `-aat` | `0` for $A^2$, `1` for $AA^T$ |
| `-tau` | Density threshold in $[0, 1]$ |
| `-csr2tile` | Format conversion on `gpu` or `cpu` |

## Tile selection

LightGBM, SVM and LLM extract features and run inference on the GPU. Use `--gpu` to select the device (default 0).

```bash
conda env create -f environment.yml
conda activate FlexSpGEMM
python ML_method/LightGBM/run.py data/test/bundle1.mtx

python data/download.py --names m_t1
conda create -n FlexSpGEMM-SVM python=3.9 pip -y
conda run -n FlexSpGEMM-SVM python -m pip install scikit-learn==0.24.2 numpy==1.23.5 scipy==1.9.3 joblib==1.2.0 setuptools==72.1.0
python ML_method/SVM/run.py --names m_t1

python -m pip install transformers==5.8.1 torch psutil requests
python ML_method/LLM/run.py --names m_t1
```

The first LLM run downloads the [LLM weights from Hugging Face](https://huggingface.co/MayerJones/LLM_checkpoint/tree/main/checkpoint).

## Performance evaluation

The [test set](data/matrices.csv) contains 142 matrices from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/) in Matrix Market format.

Run a single case from Figure 8 with cuSPARSE, spECK and TileSpGEMM.

```bash
python data/download.py --names m_t1
python scripts/run.py --figure 8 --names m_t1 --baselines
```

Run all experiments on GPU 0.

```bash
python data/download.py
python scripts/run.py --all --baselines --gpus 0
```

| Figure | Experiment |
| --- | --- |
| 6 | Matrix characteristics, tile shape and density threshold |
| 7 | $A^2$ throughput and compression rate |
| 8 | $A^2$ performance on representative matrices |
| 9 | $AB$ performance with G500, P and TS as right operands |
| 12 | Pre-processing time, breakdown and end-to-end latency |
| 13 | Normalized performance of Base, AT+C, AT+T and FlexSpGEMM |
| 15(b) | Accuracy of LightGBM, LLM and SVM |

Each `results/figure_<number>/` contains the CSV, `run.log` and `raw_logs/`. Previous runs are kept in `results/archive/`. Throughput is in GFLOPS, time in milliseconds and accuracy in percent.

The MOSparse authors do not wish to make their code public, so we exclude it from this repository. You can contact the authors of MOSparse to request access to their code.
