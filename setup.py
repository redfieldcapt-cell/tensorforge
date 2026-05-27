from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="tensorforge",
    version="0.1.0",
    author="redfieldcapt-cell",
    description="Open-source GPU inference platform for AI model deployment",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/redfieldcapt-cell/tensorforge",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0", "numpy>=1.24.0", "click>=8.1.0",
        "rich>=13.0.0", "pyyaml>=6.0", "prometheus-client>=0.19.0",
    ],
    extras_require={
        "serve": ["uvicorn>=0.24.0", "fastapi>=0.104.0"],
        "dev": ["pytest>=7.4.0", "pytest-cov", "ruff"],
    },
    entry_points={"console_scripts": ["forge=tensorforge.cli:main"]},
)
