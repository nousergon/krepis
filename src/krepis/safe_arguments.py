"""An ``ArgumentParser`` that never repeats what was typed.

``argparse`` quotes a refused value, an unknown option and a surplus word in its error, which a
unit's journal keeps. A value on a command line can be a credential in the wrong place.
"""
from __future__ import annotations

import argparse
import re
from typing import NoReturn

# argparse's two forms that hold only names the program declared, once the first is cut at its colon.
_REFUSED = re.compile(r"(argument [^:]+): ")
_MISSING = "the following arguments are required: "


class ArgumentParser(argparse.ArgumentParser):
    """Subcommands use this class too: ``add_subparsers`` creates parsers of its owner's type."""

    def error(self, message: str) -> NoReturn:
        """What argparse calls on refused input: exit 2 with the usage and the argument's name."""
        if message.startswith(_MISSING):
            self.refuse(message)
        refused = _REFUSED.match(message)
        self.refuse(f"{refused[1] if refused else 'the command line'} was refused")

    def refuse(self, message: str) -> NoReturn:
        """Exit 2 with the usage and the caller's own message, which must hold no input."""
        super().error(message)
