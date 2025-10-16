import setuptools

with open("README.md", "r") as fh:
    long_description = fh.read()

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
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Astronomy"
    ],
)
