# Walk map guess

The network behind "Guess from the picture". It has 2.7 million weights and looks at each walk map cell as 4 x 4 pixels.

It learned from 546 areas of Planescape: Torment, Baldur's Gate II and Icewind Dale, using their own search maps. Another 82 whole areas were kept aside for the score.

| Game | Cells right | Always guessing the same | Overlap |
|---|---|---|---|
| Planescape: Torment | 91% | 80% | 0.64 |
| Baldur's Gate II | 89% | 75% | 0.66 |
| Icewind Dale | 86% | 78% | 0.54 |

Overlap is shared walkable area divided by total walkable area.

Only the weights are in this repo (`assets/walk_guess.safetensors`), no game data. `train.py` makes them again from your own games in about 10 minutes on an RTX 4060 Ti.
