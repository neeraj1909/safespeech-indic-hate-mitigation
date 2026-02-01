"""
SafeSpeech: A three-module pipeline for hate intensity mitigation.

This package implements the SafeSpeech system for:
1. Hate Speech Classification (MHSC)
2. Hate Intensity Identification (MHII) 
3. Hate Intensity Mitigation (MHIM)

Reference:
    Ghosh, K., Singh, N.K., et al. (2024). SafeSpeech: a three-module pipeline 
    for hate intensity mitigation of social media texts in Indic languages.
    Social Network Analysis and Mining, 14:245.
"""

__version__ = "0.1.0"
__author__ = "Koyel Ghosh, Neeraj Kumar Singh"

from safespeech.pipeline.safespeech import SafeSpeechPipeline

__all__ = ["SafeSpeechPipeline"]
