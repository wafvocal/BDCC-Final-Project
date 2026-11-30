"""Spark pipeline for the BDCC final project on Deadlock playstyles.

Modules, in the order the pipeline runs them:

- ``config``: shared settings (time windows, feature list, k range)
- ``assets``: hero and item metadata from the Deadlock API
- ``prepare``: raw-data profile, null report and the filtering funnel
- ``features``: early-game features for each player in each match
- ``archetypes``: per-hero K-means archetypes with GMM checks
- ``outcomes``: win and pick rates per archetype with confidence intervals
- ``predict``: match-outcome models with and without archetypes
"""
