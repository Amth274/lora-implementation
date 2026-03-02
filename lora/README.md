# LoRA From Scratch: C + Python + BERT Fine-tuning

This project includes:

- A LoRA adapter implementation from scratch in C (`c_lora/`)
- A Python wrapper around the C library using `ctypes` (`python/lora_c.py`)
- A PyTorch LoRA module for training and a BERT-style fine-tuning script (`train_bert_lora.py`)
- A Jupyter notebook that benchmarks custom LoRA vs Hugging Face PEFT LoRA (`notebooks/lora_hf_benchmark.ipynb`)

## 1) Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make
```

This builds `build/liblora.so`.

## 2) Train BERT with LoRA

Example run on a small subset of GLUE SST-2:

```bash
python train_bert_lora.py \
  --model-name bert-base-uncased \
  --dataset-name glue \
  --dataset-config sst2 \
  --max-train-samples 2000 \
  --max-eval-samples 500 \
  --epochs 1 \
  --batch-size 8 \
  --lr 2e-4 \
  --rank 8 \
  --alpha 16 \
  --target-modules query,value
```

## 3) Optional: Use C LoRA Adapter Wrapper

The C wrapper is demonstrated in:

```bash
python tests/test_c_wrapper.py
```

## 4) Notebook Benchmark (Custom vs HF/PEFT)

Run:

```bash
jupyter notebook notebooks/lora_hf_benchmark.ipynb
```

The notebook benchmarks:

- Custom LoRA injection (`python/lora_torch.py`)
- Hugging Face PEFT LoRA baseline (`peft.get_peft_model`)

It reports trainable parameter counts and train-step throughput/latency.

It compares C forward output to NumPy reference output.

## Notes

- Training uses PyTorch autograd LoRA (`python/lora_torch.py`) for gradients.
- The C implementation is wrapped and can be used for custom runtime/inference flows.
- The training script avoids external PEFT libraries and injects LoRA directly.
- Adapter tensors are named with PEFT-style keys (`*.lora_A.weight`, `*.lora_B.weight`) for easier HF/PyTorch interoperability.
