# Fashion-MNIST in bytes

Complete image classifiers in a few hundred bytes of Python. Code, import and weights are all counted.

On the official Fashion-MNIST test set: **86.07 % in 275 bytes** and **90.10 % in 995 bytes**.

| Program | Bytes | Test accuracy | 95 % interval |
|---|---|---|---|
| `programs/fashion227.py` | 227 | 84.28 % | 83.6 to 85.0 |
| `programs/fashion275.py` | 275 | **86.07 %** | 85.4 to 86.7 |
| `programs/fashion380.py` | 380 | 86.98 % | 86.3 to 87.6 |
| `programs/fashion995.py` | 995 | **90.10 %** | 89.5 to 90.7 |
| `programs/fashion256_v0.py` (first attempt) | 256 | 82.72 % | |

For scale, one raw image is 784 bytes, and the Fashion-MNIST authors list 83.5 % for untrained human raters.

## Rules

- Input `X`: a 28x28 float array in [0, 1]. Output `p`: the class index.
- Size is the file length in bytes. Python and NumPy are not counted.
- The score is that of the file executed as is, one image at a time.

## Check it

Download the two official `t10k` files into `data/`, then:

    pip install numpy
    python verify.py data programs/fashion275.py

The 275 and 995-byte programs give the same score with NumPy 2.3.5, 2.5.3 and 2.5.4. The programs contain control characters: use the files, do not copy and paste their text.

## How it works

    argmax([*b"..."]**c_[12:22] @ irfftn(cbrt([X*4, *fabs(gradient(X*4)), sort(X*4)])).T[:8,:5].flat)

1. Four maps: the image, its absolute vertical and horizontal gradients, and each row with its pixels sorted.
2. A cube root evens out the values.
3. An inverse real FFT mixes the maps. The 160 lowest-frequency values are kept.
4. Each value has one stored byte. Raised to the powers 12 to 21, with 64-bit overflow, it becomes ten pseudo-random weights, one per class.
5. The highest score wins.

The bytes are found by gradient descent on a relaxed mixture over all 123 usable characters, gradually hardened, followed by coordinate descent and iterated local search on a 6 GB consumer GPU. An evolutionary search over 315 programs chose the formula.

The 995-byte program keeps the same recipe with 792 stored bytes and richer fixed maps: gradients of the gradients, vertical and horizontal symmetry products and a running sum. A second evolutionary search over 147 programs chose it.

## What the ablations say

- Relaxation beats random starts by 7.6 points at equal time (4 seeds).
- Allowing control characters adds 0.4 point for no extra byte (12 paired runs).
- With the same 144 features, unconstrained weights reach 87.5 % against about 83.7 % for one byte per feature. Better features also helped a lot, so we cannot say which limit matters more.

## What did not work

All in short pilot runs, so these are not verdicts on the methods:

- A small ternary convolutional network under 1 KB: about 85 % on held-out training images.
- A one-hidden-layer network whose weights all come from the byte-to-powers trick: 84 % at best.
- Scaling the 275-byte recipe to about 900 bytes without new maps: about 86.5 %.
- 85 % in 250 bytes was a stated goal and was missed (84.28 %).

## Limits

- The test set was read three times in total: for the first attempt, for the three small frozen programs, and for the 995-byte one. No program was tuned after its reading.
- 90 % was the goal at 1 KB. The score is 90.10 %, but the 95 % interval goes down to 89.5 %.
- The 995-byte program starts to overfit: 91.6 % on training images.
- The selection split had been used by the first attempt and by two short rehearsals. See the deviations in `docs/` (in French).
- Shirts are the weak spot: 62.5 % at 275 bytes, 71.4 % at 995.
- We found no other Fashion-MNIST program under 1 KB, but we do not claim a world record.

## Credits

Author: David Garson. The search, code and experiments were carried out with Claude (Anthropic).
The byte-to-powers weight trick comes from Miles Cranmer's 154-byte MNIST classifier. Dataset: Zalando Research (MIT licence).
## Licence

MIT, see `LICENSE`.
