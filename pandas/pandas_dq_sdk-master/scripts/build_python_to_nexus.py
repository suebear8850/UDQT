# Databricks notebook source
# MAGIC %run /setup_python

# COMMAND ----------

nexus_pip_install("pip install setuptools>74.1.1")

# COMMAND ----------

from funhouse.config import FunhouseConfig

from funhouse.admin import NexusPackageManager

# ————————————————————————————
# 3. Upload to Nexus
# ————————————————————————————

config = FunhouseConfig.get_instance()
config.set("services.nexus.token_username", fh_secrets.get_secret("nexus_username"))
config.set("services.nexus.token_password", fh_secrets.get_secret("nexus_password"))
config.set("services.nexus.base_nexus_url", "https://packages.cfa.state.sbu")

nexus_manager = NexusPackageManager()
target_repo = "pypi"

# === CONFIGURE FILE PATH HERE ===
package_path = "/Workspace/Users/nohcs@state.gov/udqt_sdk-master/dist/udqt_sdk-0.1.3.tar.gz"

print(f"Uploading {package_path} to Nexus repository '{target_repo}'...")

upload_result = nexus_manager.upload_package(
    str(package_path),
    overwrite=True,
    repo=target_repo
)

print(f"Upload Result: {upload_result.get('status')} — {upload_result.get('message')}")

if upload_result.get('status') == 'success':
    print("🎉 Package successfully uploaded to Nexus!")
else:
    print("❌ Upload failed.")

# COMMAND ----------

!pip install udqt_sdk

# COMMAND ----------

!pip install  --no-build-isolation udqt_sdk

# COMMAND ----------

# !pip install --no-build-isolation --force-reinstall "/Workspace/Users/nohcs@state.gov/udqt_sdk-master/dist/udqt_sdk-0.1.0.tar.gz"

# COMMAND ----------

import udqt

print("Version:", getattr(udqt, '__version__', 'Unknown'))
print("Available attributes:", dir(udqt))

# Try to find main classes or functions
for attr in dir(udqt):
    if not attr.startswith('_'):
        print(f"  → {attr}")

# COMMAND ----------

