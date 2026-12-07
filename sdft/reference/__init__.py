"""The trainer released with the paper (Shenfeld et al., 2026).

`distil_trainer.py` and `distil_config.py` are the authors' files. One line differs from the
release: `distil_trainer.py` imports `DistilConfig` with a relative import. The loss and the
generation loop are used as released.
"""

from .distil_config import DistilConfig
from .distil_trainer import DistilTrainer

__all__ = ["DistilConfig", "DistilTrainer"]
