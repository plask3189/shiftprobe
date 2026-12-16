"""ShiftProbe: does a detector notice changed physics, or only unfamiliar states?"""
from .data import TASKS, SEEDS, load, available
from .score import evaluate, score_embeddings, summarize, meets_target, auroc, MEASURES
__version__ = '0.2.0'
