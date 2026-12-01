# Architecture and preprocessing sources

`decision_head.py` adapts the JointSchemaHead and EvidenceRoutingLayer architecture
from Cloudflare's CLEF implementation, distributed under Apache-2.0:
https://huggingface.co/Cloudflare/clef/blob/main/joint_schema_model.py

The adaptation retains option evidence routing, attention-weighted question
summaries, a joint Transformer decoder, type embeddings, and prior/joint/residual
scoring. MRI patch tokens replace LLM memory. Frozen MiniLM sentence embeddings
replace the LLM's contextual and lexical option representations. The MRI global
vector is a masked mean, replacing the LLM's final sequence position. Projection
dimensions therefore differ from the original LLM integration. No CLEF backbone
or pretrained decision-head weights are redistributed or loaded.

New heads use CLEF's final formula, `prior + sigmoid(gate) * (scaled_cosine + residual)`.
The prior still uses trainable projections of frozen MRI and MiniLM representations.
Earlier checkpoints used a residual-only tanh gate. Their original scoring is
preserved when loaded for inference.

The default head width, routing layers, decoder layers, heads and feedforward size
match `joint_head_config.json`: 1024 / 2 / 4 / 16 / 4096. An override is an explicit
experiment configuration, recorded in the checkpoint and metrics.

Neuro-JEPA is loaded through its official local checkpoint loader and transforms:
https://github.com/NYUMedML/Neuro-JEPA
https://huggingface.co/NYUMedML/Neuro-JEPA

The separate frozen text encoder uses the model-card mean pooling and normalization:
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2

All pretrained weights remain in the user's model/cache directories and are not
part of this repository. Retain the upstream licenses and notices when distributing
the respective source packages.
