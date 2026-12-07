from setuptools import setup, find_packages

setup(
    name="udqt-sdk",
    version="0.1.4",
    description="Data quality expectations and reporting for pandas DataFrames",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.0",
        "numpy>=1.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0"],
    },
    packages=find_packages(where=".", include=["udqt*", "_html_preview*"]),
)