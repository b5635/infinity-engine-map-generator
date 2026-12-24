# About the models

## What gets used

| Part | File | Size |
|---|---|---|
| Klein 9B Fast | `unsloth/FLUX.2-klein-9B-GGUF` | 3.4 to 10.2 GB |
| Klein 9B Base | `unsloth/FLUX.2-klein-base-9B-GGUF` | 3.4 to 10.0 GB |
| Text encoder | `unsloth/Qwen3-8B-GGUF`, Q4_K_M | 5.0 GB |
| Small parts (VAE, tokenizer, scheduler) | `unsloth/FLUX.2-klein-base-9B` | 0.2 GB |
| Sigil style | `pokcx/pst-sigil-klein9b` | 0.17 GB |

Fast makes a 1024 x 768 map in 4 steps, about 12 seconds on an RTX 4060 Ti. Base needs 20 or more and takes nearly two minutes. Training only works with Base, and styles trained on it work on both.

Fast and Base share everything except the big file, so the second one is a smaller download.

## Which size

The app picks the biggest one that fits your card well.

| Name in the app | File | Card |
|---|---|---|
| Low | Q2_K | 6 GB |
| Fair | Q3_K_M | 8 GB |
| Good | Q4_K_M | 10 GB |
| Very good | Q5_K_M | 12 GB |
| Excellent | Q6_K | 12 to 16 GB |
| Nearly the original | Q8_0 | 20 GB or more |

On small cards the text encoder and the model take turns on the card, which costs a few seconds per map.

## The trigger word

The model card says `pst-sigil`. All 487 training captions start with `pstsigil`, so the app uses that. In a side by side test there was almost no difference.

## Swapping models

Everything is in `config/model.json`: the style's repo, its trigger word, and the list of models with their sizes. No code has to change for another Klein 9B style.

Styles from ai-toolkit, kohya and diffusers all load. A style for another model is spotted by its layer sizes and greyed out.

## License

FLUX.2 Klein 9B comes under the FLUX Non-Commercial License. The text encoder is Apache 2.0 and the Sigil style is MIT.
