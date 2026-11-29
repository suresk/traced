"""The 55-word vocabulary of the small language model and its tokenizer (Chapter 16)."""
import re

# @listing vocab
NAMES = "Mary John Anna Tom Lucy Sam Kate Ben Nina Paul Emma Jack Rosa Omar Lily Finn"
PLACES = "store park school beach market library station garden"
THINGS = "drink book ball key letter coin map apple"
OTHER = ("When After While The a and arrived at found gave handed in passed sat "
         "showed the to was went were when , .")
VOCAB = sorted((NAMES + " " + PLACES + " " + THINGS + " " + OTHER).split())
ID = {word: i for i, word in enumerate(VOCAB)}
# @end
NAMES, PLACES, THINGS = NAMES.split(), PLACES.split(), THINGS.split()


# @listing tokenizer
def encode(text):
    return [ID[word] for word in re.findall(r"\w+|[.,]", text)]


def decode(ids):
    return " ".join(VOCAB[i] for i in ids)
# @end
