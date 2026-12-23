"""Shared and private parts of the error, competing methods and datasets."""
import os

# folder for the numerical results that the scripts write
os.makedirs(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"), exist_ok=True)
