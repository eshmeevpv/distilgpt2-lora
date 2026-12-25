# LoRA and full fine-tuning on DistilGPT2

[Experiment notebook](nlp-hw4-v2.ipynb) · [Report in Russian](report.pdf)

The most surprising result of this experiment was the memory measurement. Low-rank adaptation (LoRA) reduced the number of trainable parameters by a factor of almost 139, yet the LoRA run recorded a higher peak GPU memory allocation. The notebook and report examine why these two measurements can move in opposite directions.

## Adapting DistilGPT2

DistilGPT2 uses `Conv1D` modules for projections in both the attention and feed-forward blocks. The custom `LoRAConv1D` layer keeps the original weights fixed and learns an update expressed as the product of two smaller matrices. The experiment used rank 8 and a scaling coefficient of α = 16.

Both runs started from pretrained DistilGPT2 weights and used WikiText-2, AdamW and an initial learning rate of 0.0005. Each ran for 100 optimization steps.

| Measurement | Full fine-tuning | LoRA |
| --- | ---: | ---: |
| Trainable parameters | 81,912,576 | 589,824 |
| Share of trainable parameters | 100% | 0.71% |
| Mean training loss | 4.225 | 4.096 |
| Peak GPU memory allocated (MiB) | 2,509 | 2,963 |

## Interpreting the measurements

Both runs took place in the same Python session. The notebook deleted the first model before loading the second, but the first optimizer may still have held references to its parameters. Running each experiment in a separate process would help isolate the memory cost of each method.

The loss values describe the first 100 training steps. A comparison of language modeling quality on unseen text would require a separate evaluation.

## Scope of the notebook

The table reports Task 1 of Assignment 4 from *Deep Learning for Text Data* at HSE University's Faculty of Computer Science. The Low-Rank Adaptation section runs independently of the later tasks. It uses PyTorch with CUDA, Transformers and Datasets, with the model and corpus available through Hugging Face.

The remaining sections explore supervised fine-tuning (SFT) and direct preference optimization (DPO) with Pythia-1.4B and response pairs from Anthropic HH-RLHF. The SFT run ended early, and the DPO run exhausted GPU memory. The notebook preserves the intermediate outputs, and the report discusses both attempts.
