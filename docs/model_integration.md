# AI Sentinel - Model Integration

## Objective

Generate actual language model responses for subsequent
failure detection, investigation and correction.

## Integrated Models

1. Google FLAN-T5 Base
   - Model ID: google/flan-t5-base
   - Architecture: Encoder-decoder

2. Qwen2.5-0.5B-Instruct
   - Model ID: Qwen/Qwen2.5-0.5B-Instruct
   - Architecture: Decoder-only

## Experimental Design

- Up to 20 unique validation questions.
- Identical questions are provided to both models.
- Reference passages are included where available.
- Reference answer fields are not explicitly given
  to the models.
- Test questions are reserved for later evaluation.
- Deterministic question selection using seed 42.
- Greedy decoding with up to 64 new tokens.
- Models are loaded sequentially to conserve memory.

## Collected Metrics

- Model-generated responses
- Response generation latency
- Input and output token counts
- Execution device
- Model version
- Successful and unsuccessful generation attempts

## Computing Environment

Google Colab free runtime, using GPU when available.
CPU execution is supported as a fallback.

No paid model inference APIs are required.

## Reproduction

Prepare the datasets:

    python main.py prepare
    python main.py validate

Install dependencies in Google Colab:

    pip install -r requirements-colab.txt

Run inference:

    python -m src.response_generator --limit 20

## Limitations

Successful generation does not imply factual accuracy.

Latency measurements exclude model loading,
tokenization and response decoding.

Different tokenizer architectures mean token counts
are not directly equivalent across models.

Long inputs may be truncated at 512 tokens.
Evidence may therefore be incomplete.

The public benchmark questions may overlap with
language model pretraining data.

This is a small validation experiment rather than a
production-scale performance benchmark.

Raw datasets and individual model responses are
excluded from version control.

Model accuracy will be investigated in later phases.

## Model Sources

- https://huggingface.co/google/flan-t5-base
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
