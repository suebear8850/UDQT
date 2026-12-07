# Databricks notebook source
# MAGIC %sh
# MAGIC
# MAGIC pip install build

# COMMAND ----------

# MAGIC %sh
# MAGIC
# MAGIC python setup.py sdist

# COMMAND ----------

pip install /Workspace/Users/nohcs@state.gov/udqt_sdk/dist/udqt_sdk-0.1.4.tar.gz

# COMMAND ----------

import udqt