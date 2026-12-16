"""ShiftProbe: does a detector notice changed physics, or only unfamiliar states?"""
from .data import TASKS, SEEDS, load, available
from .score import evaluate, score_embeddings, summarize, auroc, MEASURES
__version__ = '0.1.0'
