# Copyright 2022 Bed Bath & Beyond Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#            http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()
    
VERSION = 'v0.2'

REQUIRED_PACKAGES = [
    # Core data science packages
    'pandas>=1.3.5,<3.0.0',
    'numpy>=1.21.0,<2.0.0',
    'scikit-learn>=1.0.0,<2.0.0',
    'xgboost>=1.7.0,<3.0.0',

    # Google Cloud packages
    'google-cloud-bigquery>=3.0.0,<4.0.0',
    'google-cloud-bigquery-storage>=2.16.0,<3.0.0',
    'google-cloud-storage>=2.0.0,<3.0.0',
    'pandas-gbq>=0.17.0,<1.0.0',

    # Utilities
    'importlib-resources>=5.4.0',
    'cloudml-hypertune>=0.1.0.dev6'
]

setup(
    name='prop-trainer',
    version=VERSION,
    author="Simeon Thomas",
    author_email="simeon.thomas@bedbath.com",
    description="A Python trainer package for Propensity modeling",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.bedbath.com/Advanced-Analytics/propensity_training_pipeline",
    project_urls={
        "Project": "https://github.bedbath.com/orgs/Advanced-Analytics/projects/2",
        "Bug Tracker": "https://github.bedbath.com/Advanced-Analytics/propensity_training_pipeline/issues",
    },
    license="Apache2",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: BBBY Data Science",
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: Apache License",
        "Operating System :: OS Independent",
    ],
    packages=find_packages(),
    include_package_data=True,
    package_data={'proptrainer': ['key/datakey.json']},
    python_requires=">=3.8",
    install_requires=REQUIRED_PACKAGES,
    zip_safe=True)