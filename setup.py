from setuptools import setup, find_packages

setup(
    name="tqmsh",
    version="0.1.0",
    description="Topological Quantization via Morse-Smale-Homology for LLMs",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.1.0",
        "transformers>=4.38.0",
        "datasets>=2.14.0",
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "scikit-image>=0.21.0",
        "ripser>=0.6.4",
        "persim>=0.3.3",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "accelerate>=0.24.0",
    ],
)
