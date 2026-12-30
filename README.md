# Fashion-MNIST in bytes

Complete Fashion-MNIST classifiers in 227 to 1,009 bytes of Python. The import, the code and the weights all count.

**[Try the demo in your browser](https://huggingface.co/spaces/DijoSwiki/fashion-mnist-bytes).** It runs the programs from 227 to 995 bytes on the official test images, and shows their weights.

The core idea is not ours. It comes from [Miles Cranmer's 154-byte MNIST classifier](https://x.com/MilesCranmer/status/2137236204248764563). See [Origin of the idea](#origin-of-the-idea).

| Program | Bytes | Test accuracy | 95% interval |
|---|---|---|---|
| [`fashion227.py`](programs/fashion227.py) | 227 | 84.28% | 83.6 to 85.0 |
| [`fashion269.py`](programs/fashion269.py) | 269 | **86.07%** | 85.4 to 86.7 |
| [`fashion374.py`](programs/fashion374.py) | 374 | 86.98% | 86.3 to 87.6 |
| [`fashion995.py`](programs/fashion995.py) | 995 | 90.10% | 89.5 to 90.7 |
| [`fashion1009.py`](programs/fashion1009.py) | 1,009 | **90.48%** | 89.9 to 91.0 |

The 269- and 374-byte files are shorter rewrites of our first 275- and 380-byte programs, with the same weights and the same answers. The originals are still in [`programs/`](programs). [Why six bytes could go](#six-bytes-that-did-nothing).

For scale, one raw image is 784 bytes, and the dataset's authors list 83.5% for people with no fashion expertise.

## Check it yourself

You need Python 3.8 or later and NumPy. `fashion1009.py` and `fashion248.py` need NumPy 2 or later. From the root of this repository:

    mkdir -p data
    for f in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
      curl -L -o data/$f https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/$f
    done
    python verify.py data programs/fashion*.py

The programs contain control characters, and two of them contain Latin-1 bytes. Use the files as they are: copying and pasting their text breaks them.

**Rules.** `X` is a 28x28 float array in [0, 1], and the program sets `p` to the class index. Size is the length of the file. Python and NumPy are not counted. Each file is executed as is, one image at a time.

## How it works

This is `fashion269.py`, with its 160 weight bytes hidden:

```python
from numpy import*;p=argmax([*b"..."]**c_[12:22]@fft.irfftn(cbrt([X,*fabs(gradient(X)),sort(X)])).T[:8,:5].flat)
```

1. **Maps.** Start from four 28x28 maps: the image, the absolute value of its two gradients, and the image with each row sorted.
2. **Cube root.** It lifts faint values, so weak edges count too.
3. **Fourier.** An inverse real FFT mixes the maps, and the 160 lowest-frequency values are kept as features.
4. **Weights.** Each feature has one stored byte. Raised to the powers 12 to 21, it overflows 64-bit integers and gives ten pseudo-random weights, one per class.
5. **Decision.** The class with the highest score wins.

There is no hidden layer: it is a linear classifier on fixed features. The two largest programs follow the same recipe with more maps and more weight bytes: 792 and 756. `fashion995.py` mainly adds gradients of the gradients. `fashion1009.py` also sorts the edges, compares them with their mirror image, and gives bright-to-dark and dark-to-bright edges different maps.

### Where are the weights?

They are the characters between the quotes. To a computer, `K` is the number 75. The program computes 75^12, 75^13 and so on up to 75^21. These numbers are too large for 64-bit integers, so they wrap around, like an odometer passing zero, and look random. Those are the ten weights, one per class. For `K`, in units of 10^18:

| T-shirt | Trousers | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Ankle boot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| +3.3 | +7.1 | −0.5 | −0.8 | −4.2 | −4.4 | +0.9 | −9.1 | −2.9 | +2.1 |

So one byte gives ten weights, and the 792 characters of `fashion995.py` give 7,920. The price is that weights cannot be set one by one. For each position, training picks the character whose ten weights help most, among 123 usable ones. `fashion1009.py` declares the Latin-1 encoding, which costs 19 bytes and raises the choice to 251.

### Six bytes that did nothing

The first versions multiplied the image by 4 or by 9 before the cube root. That changes nothing. Gradients and sorting keep the factor, the cube root turns it into another constant, and the Fourier transform keeps that constant too. All ten scores are multiplied by the same positive number, so the highest one stays the highest.

Rounding could still have changed a close call, so we compared the answers. They are identical on the 10,000 test images with NumPy 2.3.5, 2.5.3 and the browser build of 2.6.0. `fashion227.py` keeps its factor, because it uses `tanh`, where scale matters.

### Finding the bytes

Each byte starts as a soft mixture of all usable characters. Gradient descent trains the mixtures while they gradually harden into single characters. Coordinate descent and local search then refine the result. Evolutionary searches chose the feature formulas, over 315 candidate programs for the small sizes, 147 for `fashion995.py` and 1,369 for `fashion1009.py`. Everything ran in two days on a 6 GB consumer GPU.

## What we learned

Measured on held-out training images:

- **The soft start matters most.** It beats random starts by 7.6 points at equal time (4 seeds).
- **Control characters are free accuracy.** Allowing them adds 0.4 points (12 paired runs).
- **One byte per ten weights has a cost.** With the same 144 features, unconstrained weights reach 87.5%, against about 83.7%.
- **At 1 KB, better maps beat more frequencies.** Enlarging the small recipe gave about 86.5%. Adding gradients of gradients gave about 89% in the same short test.

### What did not work

- **Oriented edges.** Separate maps for up to eight edge directions work well on MNIST digits. Here, none of the eight best 1 KB recipes used them.
- **Fewer bytes at equal accuracy.** We aimed for 86.07% in 255 bytes or less. The best program, [`fashion248.py`](programs/fashion248.py), reached 85.83% and missed the target.
- **More training signal.** Images shifted by one pixel, and soft labels from a convolutional network, brought no reliable gain (4 paired seeds).
- **Other architectures.** A small ternary convolutional network (about 85%) and a one-hidden-layer network with weights made from powers (84% at best) failed in short pilot runs. That is not a verdict on the methods.

## Limits

- **Test set.** It was read four times in total: for a first 256-byte attempt (82.72%), for the first three small programs together, for the 995-byte program, and for the 248- and 1,009-byte programs together. No weight was changed after its program's reading. The 269- and 374-byte rewrites came later and have no reading of their own: they inherit the scores of the originals because their answers are identical.
- **Small gain at 1 KB.** The 1,009-byte program beats the 995-byte one by 38 images out of 10,000, which is not conclusive alone (McNemar p = 0.12). Against the same 995-byte recipe retrained on the same images, it gains 0.78 points on 5,000 held-out images (p = 0.013).
- **Overfitting.** The 995-byte program scores 91.6% on training images, against 90.1% on the test set.
- **Selection data.** In the first two rounds, the split used to choose the finalists had already been seen by the first attempt and by two short rehearsals. The third round, which gave the 1,009-byte program, used images that had never served to choose anything, except that a tiny rehearsal scored its own discarded programs on them once.
- **Shirts.** They remain the hardest class: 62.5% at 269 bytes and 71.4% at 995.
- **No record claimed.** Smaller programs exist: [CrumbForge](https://github.com/joe10897/Crumbforge) reports 65.95% on Fashion-MNIST in 154 bytes. An earlier version of this page said that we had found no other program under 1 KB, which was wrong. There may be more.

## What is in this repository

| Folder | Content |
|---|---|
| `programs/` | The classifiers and their SHA-256 sums |
| `docs/` | The three protocols, written before the searches, with their deviations (in French) |
| `logs/` | The search logs, including the failed pilots |
| `search/` | The search code, kept as it was run. It needs PyTorch and a CUDA GPU, and is not packaged for reuse |

## Origin of the idea

On 27 December 2026, Miles Cranmer published a 154-byte Python program that reads MNIST digits with 95.11% accuracy, found with Astra and PySR [1]. This project applies his recipe to a harder dataset.

**Taken from his program:** weights made by raising the bytes of a string to ten powers with 64-bit overflow, features from image gradients mixed by an inverse real FFT, and a single linear decision.

**Taken from the community that followed:** the shorter form `argmax([*b"..."]**c_[12:22]@...)`. We saw it in the ByteDigits [2] and byte-sized-classifiers [3] projects, and do not know who wrote it first. The MNIST byte golf bench [4] collects these programs.

**Added here:** the Fashion-MNIST programs, maps with sorted rows and gradients of gradients, the search by gradually hardened mixtures of characters, and a protocol that keeps the test set apart.

Storing weights as raw Latin-1 bytes is not new either. A [979-byte MNIST classifier without neural nets](https://github.com/CoreSheep/MNIST-Under-1KB-Without-Neural-Nets) already did it.

Storing something small and generating many weights from it is an older idea in model compression. Two examples are HashedNets, where a hash function decides which connections share a weight [5], and Minimal Random Code Learning, which encodes a random set of weights [6]. We cite them as related work, not as sources of Cranmer's program.

1. Miles Cranmer, [original post](https://x.com/MilesCranmer/status/2137236204248764563), 27 December 2026. Independent analysis by Teo Zeng: [Two typos in a 154-byte digit reader](https://teozeng.dev/blogs/2026/12/27/two-typos-in-154-bytes.html).
2. [ByteDigits](https://github.com/Kane1440/ByteDigits), GitHub.
3. [byte-sized-classifiers](https://github.com/elcronos/byte-sized-classifiers), GitHub.
4. [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench), GitHub.
5. W. Chen, J. T. Wilson, S. Tyree, K. Q. Weinberger and Y. Chen, [Compressing Neural Networks with the Hashing Trick](https://arxiv.org/abs/1504.04788), 2015.
6. M. Havasi, R. Peharz and J. M. Hernández-Lobato, [Minimal Random Code Learning: Getting Bits Back from Compressed Model Parameters](https://arxiv.org/abs/1810.00440), 2018.

## Credits

By David Garson. The search, code and experiments were carried out with Claude (Anthropic).

The data is [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) by Zalando Research.

MIT licence, see [`LICENSE`](LICENSE).
