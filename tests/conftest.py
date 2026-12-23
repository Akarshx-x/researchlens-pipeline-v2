import os
import sys

# The app's modules live in the repository root, not in a package.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
