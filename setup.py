import setuptools
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
long_description = (BASE_DIR / "README.md").read_text(encoding="utf-8")

requirements = [
    line.strip()
    for line in (BASE_DIR / "requirements.txt").read_text().splitlines()
    if line.strip() and not line.strip().startswith("#")
]

setuptools.setup(
    name="clumPyLib",
    version="0.0.1",
    author="Irene Mini",
    author_email="irene.mini2@unibo.it",
    description="Library for simulating clumpy high-redshift galaxies with lensing effects",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/irenemini/clumPyLen",
    packages=setuptools.find_packages(),
    install_requires=requirements,
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Astronomy"
    ],
)
