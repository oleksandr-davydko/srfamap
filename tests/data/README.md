# Test data

A handful of individual images, so the texture tests run in any checkout without the
datasets.

`kermany_samples.npz` -- three 64x64 chest X-rays from the Kermany/Zhang pediatric
chest X-ray collection (Kermany et al., *Cell* 2018; Mendeley Data, CC BY 4.0),
centre-cropped and resized exactly as PneumoniaMNIST's 64px release
(`experiments/common/build_kermany_pneumonia.py`). Key `images`, shape (3, 64, 64), uint8.

| index | source | why |
|---|---|---|
| 0 | test/NORMAL/NORMAL-1608079-0001.jpeg | 47% black border (background handling, `omit_zeros`) |
| 1 | test/NORMAL/NORMAL-1049278-0001.jpeg | two zones larger than 64 pixels (GLSZM clipping) |
| 2 | train/NORMAL/NORMAL-1014768-0001.jpeg | typical image |

`liver_samples.npz` -- two 256x256 masked B-mode liver ultrasound frames (zero outside
the liver mask, 57% of the frame), as produced by `data.datasets.load_liver_masked` from
`liver.mat`. Key `images`, shape (2, 256, 256), uint8. They cover the 256px size and a
large masked background on real tissue texture.
