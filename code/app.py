import sys

import arabic  # noqa: F401  adds the Arabic words
from calcsheet.gui import launch
from ode import CALCULATORS

if __name__ == "__main__":
    sys.exit(launch("ODEssey", CALCULATORS, tagline="Type an equation and watch what it does.", accent="#5b45b0", side="#251c4d"))
