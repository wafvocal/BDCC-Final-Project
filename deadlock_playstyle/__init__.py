"""Spark pipeline for the BDCC final project on Deadlock playstyles.

Modules, in the order the pipeline runs them:

- ``config``: shared settings (time windows, feature list, k range)
- ``assets``: hero and item metadata from the Deadlock API
- ``prepare``: raw-data profile, null report and the filtering funnel
- ``features``: early-game features for each player in each match
- ``archetypes``: per-hero K-means archetypes with GMM checks
- ``outcomes``: win and pick rates per archetype with confidence intervals
- ``predict``: match-outcome models with and without archetypes

Modules used by the report notebook (pandas only, no Spark):

- ``notebook``: where the results live, and table and figure display
- ``report``: loading results and naming archetypes
- ``analysis``: the report's tables and statistical checks
- ``figures``: every figure of the report
- ``tables``: the report's tables, with readable columns and formats
- ``summaries``: the short text summaries printed under the figures
- ``style``: fonts, colors and layout shared by the figures
"""
