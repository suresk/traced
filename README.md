# Deep Learning, Traced: the code

The companion repository for the book *Deep Learning, Traced: One image and one sentence
followed through a CNN and a transformer, from the arithmetic to the PyTorch*.
The book, with a free sample of Chapter 1, is at
[uresk.net/workbooks/deep-learning-traced](https://uresk.net/workbooks/deep-learning-traced).

Every listing in the book is a region of a script here, and the block marked *prints* under a
listing is that script's output.

```
chapters/chNN.py     one script per chapter; run it and it prints what the chapter prints
chapters/cnn.py      the convolutional network (Chapter 10)
chapters/gpt.py      the transformer (Chapters 19 to 21)
chapters/gpt2.py     loads GPT-2's weights into it (Chapter 23)
chapters/words.py    the small model's 55-word vocabulary and tokenizer (Chapter 16)
weights/             trained weights the book uses, and the recorded training runs
images/              the photograph the book uses
figures/chNN.py      draws each chapter's figures, into figures/out/
train_*.py           the scripts that produced weights/ (you do not need to run them)
expected/, tests/    what each listing prints, and the check that it still does
```

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python chapters/ch01.py          # run a chapter from this directory
python tools/run.py              # check every chapter against the book's printed output
```

Chapter 23 needs GPT-2's weights (548 MB), which are not in this repository:

```bash
curl -L -o weights/gpt2.safetensors \
    https://huggingface.co/openai-community/gpt2/resolve/main/model.safetensors
```

The MNIST digits (Chapters 1 to 15) and ResNet-18's weights (Chapter 22) are downloaded by
torchvision on first use.

You need Python 3.12 or later. Everything runs on a laptop CPU in seconds.

`python tools/run.py` prints one line when every listing prints what the book prints, and
the differences when one does not. A value can differ from the page in its last digit
between processors; the check allows for that.

## The photograph

`images/strawberries.jpg` is cropped from a photograph by Brian Prechtel, US Department of
Agriculture, Agricultural Research Service (image K9189-1), which is in the public domain.

## Found a mistake?

Please open an issue, whether it is a bug in the code or a place where the book and the
repository disagree.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option. The license covers the code and the trained
weights in this repository. The text of the book is not part of it. GPT-2's and ResNet-18's
weights are downloaded from their publishers and are not part of this repository.
