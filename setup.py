#!/usr/bin/env python

"""The setup script."""

from setuptools import setup, find_packages

setup(
    author="Gaopeng Ren",
    description="Diffusion model for molecules",
    name='dimo',
    packages=find_packages(include=['dimo', 'dimo.*', 'dimo.*.*']),
    package_data={'': ['*.yml']},
    include_package_data=True,
    version='0.0.1',
)