# Colored Noise

A minimal implementation of colored noise variants with PyTorch. 

## Usage

```py
from colornoise import white_noise
from colornoise import blue_noise
from colornoise import pink_noise
from colornoise import violet_noise
from colornoise import brown_noise

# all of the noises are used in the same fashion

x = x + white_noise(x)
x = x + blue_noise(x)
x = x + pink_noise(x)
x = x + violet_noise(x)
x = x + brown_noise(x)

# alternatively, you can use a custom beta

from colornoise import colored_noise

x = x + colored_noise(x, 3.0)
```

### Installation

Use PyPI:

```bash
pip install colornoise
```