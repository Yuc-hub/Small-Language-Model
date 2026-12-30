# Causal language model pretraining with SwiGLU and Muon

**DASE7506 · MP1** — How do architecture and optimizer choices affect next-token prediction? This project trains a causal Transformer from scratch on WikiText-2, using SwiGLU layers and separate Muon and AdamW parameter groups. Test loss fell from 2.10127 to 1.72883 bits per byte, a **17.72% reduction** relative to the baseline.

## Reproduce the results

Use Python 3.12. The repository includes the data, tokenizer and both checkpoints. Run the following in a POSIX shell. On Linux CPU, install PyTorch first with `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu` in the activated environment.

```bash
git clone https://github.com/Yuc-hub/Small-Language-Model.git
cd Small-Language-Model
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v

for run in baseline student; do
  python evaluate.py --checkpoint "runs/$run/checkpoint.pt" \
    --device cpu --precision fp32 --threads 4 --split test \
    --output "repro/$run.json"
done
```

Compare the `bpb` fields in `repro/baseline.json` and `repro/student.json`. The evaluator also saves per-window losses. Use `--split validation` and a different output name to score validation.

<details>
<summary>Train both models from scratch</summary>

Use fresh run directories. The training script refuses to overwrite a nonempty directory.

```bash
python train.py --implementation model --device cpu --threads 4 --seed 17 \
  --steps 1200 --batch-size 32 --run-dir repro/train-baseline
python train.py --implementation student --device cpu --threads 4 --seed 17 \
  --steps 1600 --batch-size 32 --run-dir repro/train-student
```

Evaluate the resulting `checkpoint.pt` files with the same command as above. Hardware and library versions can affect retraining.

</details>

## What the model learns

Given up to 256 preceding tokens, the model predicts the next token. Both models use the same WikiText-2 splits, 2,048-entry BPE vocabulary and evaluation windows. Bits per byte (BPB) measures how many bits the model needs on average to encode one byte of the original text. Lower is better.

## What changed

- **Architecture.** [The final model](student.py) expands the [baseline](model.py) from four to eight Transformer blocks and from width 128 to 160. It uses four attention heads, SwiGLU feed-forward layers and tied input and output embeddings. The model factory overrides the depth and width in the shared configuration.
- **Optimization.** [The training loop](train.py) applies Muon to the 2D weight matrices inside Transformer blocks and AdamW to embeddings, normalization parameters and biases. Both groups use warmup followed by cosine decay.

## Results

| Checkpoint | Parameters | Training targets | Validation BPB | Test BPB ↓ | Test perplexity ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Baseline](runs/baseline/test_cpu_fp32.json) | 1,088,256 | 9,830,400 | 2.07109 | 2.10127 | 80.85 |
| [Final](runs/student/test_cpu_fp32.json) | 2,834,240 | 13,107,200 | 1.70371 | **1.72883** | **37.12** |

The two runs scored the same 428,405 test targets. The final model used more parameters and training steps, so the improvement reflects the complete training recipe. The comparison cannot isolate the effect of Muon or SwiGLU alone.

The [baseline log](runs/baseline/metrics.json) and [final log](runs/student/metrics.json) record the training budgets and validation scores. The [project report](report.pdf) describes earlier experiments. The table above uses the checkpoints and score files in this repository.
