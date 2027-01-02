# Models

## Classifier models

`OpenVoiceOS/ovos-m2v-intents-multilingual` is the default for every
language with no `models` override. It is a `StaticModelPipeline`: an
embedding model plus a trained classifier head, distilled from a
multilingual base and fit on the OVOS skill intent corpus (see
[Training](training.md)).

`OpenVoiceOS/ovos-m2v-intents-en` is an English-only alternative. It holds
one model per potion English base: potion-base-32M at the root (126 MB),
with `fp16`, `int8` and `onnx` copies beside it, and `potion-base-8M`,
`potion-base-4M` and `potion-base-2M` folders down to 8 MB. Its model card
lists each one's gold accuracy on English next to the multilingual
model's. It is not the default for any language; opt in with
`models["en"]` (or `model`). Both repositories load their `int8` copy
unless `subfolder` names another folder (`""` for the root) or `revision`
pins a commit; the int8 copies score within a few tenths of a point of
the float32 root. To pick a folder:

```json
{
  "intents": {
    "ovos-m2v-pipeline": {
      "models": {"en": "OpenVoiceOS/ovos-m2v-intents-en"},
      "subfolder": "int8"
    }
  }
}
```

`subfolder` applies to every model the plugin loads, so set it only when
each of them has that folder; a `models` entry with its own `subfolder`
overrides it for that language. Both repositories carry `fp16` and `int8`.
The English models are measured in classifier mode only.

For devices with little memory, such as a Raspberry Pi, the multilingual
repository also holds one folder per language: `pt`, `es`, `ca`, `da`, `de`,
`nl`, `sv`, `gl` and `eu`. Each is an int8 copy of the multilingual model with
its vocabulary cut to that language, 2.4 to 13 MB against 148 MB for `int8`,
and scores within about one point of the full model on that language's gold
rows (the model card has the table). A `models` entry names the folder for
its language. The plugin loads one model, chosen by the install's `lang`, so
every utterance that install hears goes through that folder, whatever its
language; a cut folder can misread words of another language, such as an
English request on a Spanish install:

```json
{
  "intents": {
    "ovos-m2v-pipeline": {
      "models": {
        "pt": {"model": "OpenVoiceOS/ovos-m2v-intents-multilingual", "subfolder": "pt"}
      }
    }
  }
}
```

Check each repo's model card on Hugging Face for its exact size, language
list and accuracy.

## Prototype mode

Prototype mode needs no classifier head: any Model2Vec `StaticModel` works
as the embedding backbone, including the base a classifier model was
distilled from. `train/distill.py` lists the base models this repo
distills; a base's own model card names its source Sentence Transformer and
language coverage.

## Pointing at another model

```json
{
  "intents": {
    "ovos-m2v-pipeline": {
      "model": "/path/to/my_custom_model"
    }
  }
}
```

A classifier model saved by an old model2vec release has a `pipeline.skops`
file and no `head.safetensors`. It needs scikit-learn and skops, which the
`legacy` extra installs:

```bash
uv pip install --prerelease=allow 'ovos-m2v-pipeline[legacy]'
```

Without the extra, the classifier does not load and the log has an error that
names the extra. The published default models do not need it. To drop the need,
convert the model once with `model2vec.inference.model.convert_legacy_pipeline`
and save it with `save_pretrained`.

The legacy models also match far less. This table compares the largest of them,
`OpenVoiceOS/ovos-model2vec-intents-LaBSE`, with the current model of each
language, on the golden sentences of 38 skills with all 172 intents registered.
An answer counts from the confidence `conf_high`, 0.7. Sentences that the corpus
of the current models holds are left out. Sentences with no answer make up the
rest.

| Language | Sentences | LaBSE right | LaBSE wrong | Current right | Current wrong |
| --- | --- | --- | --- | --- | --- |
| en-US | 1475 | 3.9% | 3.2% | 78.0% | 5.2% |
| pt-PT | 684 | 4.2% | 3.2% | 78.1% | 5.4% |
| pt-BR | 721 | 4.0% | 3.5% | 77.8% | 5.0% |
| es-ES | 682 | 4.4% | 2.8% | 74.5% | 6.3% |
| ca-ES | 641 | 5.0% | 2.3% | 73.3% | 7.2% |
| gl-ES | 645 | 3.4% | 2.5% | 71.3% | 8.2% |
| eu-ES | 644 | 2.2% | 2.0% | 74.5% | 6.5% |
| da-DK | 705 | 1.7% | 0.9% | 73.6% | 7.5% |
| de-DE | 683 | 3.1% | 1.6% | 74.2% | 8.1% |
| nl-NL | 709 | 3.0% | 3.4% | 72.6% | 7.1% |
| it-IT | 677 | 3.7% | 1.8% | 75.6% | 6.4% |
| fr-FR | 667 | 4.5% | 3.3% | 72.0% | 9.4% |

Most LaBSE labels end in `.intent`, which the plugin does not match. Without
that ending, LaBSE gets 19% to 25% right. A language model wrote most of the
sentences. `tests/bench/compare_models.py` makes the table, and
`tests/bench/results/legacy_vs_current.tsv` holds each prediction.

`model` accepts a Hugging Face repo id or a local directory holding a
`StaticModelPipeline` checkpoint (classifier mode) or a bare `StaticModel`
(prototype mode). `models` sets a different `model` per language. See
[Configuration](configuration.md) for both keys, and
[Training](training.md) to produce a model of your own.

---
[← Configuration](configuration.md) · [Home](../README.md) · [Training →](training.md)
