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
"""
A utility to build Google Cloud service clients.

https://github.bedbath.com/Advanced-Analytics/propensity_training_pipeline

Author: Simeon Thomas
"""

def get_credentials():
    """
    Function to load GCP service account credentials
    using package key file.
    """
    from importlib_resources import files
    from google.oauth2 import service_account
    from proptrainer import key
    
    datakey = files(key).joinpath('datakey.json')
    credentials = service_account.Credentials.from_service_account_file(
        datakey,
        scopes=["https://www.googleapis.com/auth/cloud-platform"],
    )

    return credentials


def get_bq_clients():
    """
    Function to instantiate BQ & BQ storage client.

    Returns
    -------
    bq_client: bigquery.Client
    bqstorageclient: bigquery_storage.BigQueryReadClient
    """
    from google.cloud import bigquery
    from google.cloud import bigquery_storage
    
    credentials = get_credentials()
    bq_client = bigquery.Client(credentials=credentials,
                                project=credentials.project_id)
    bqstorageclient = bigquery_storage.BigQueryReadClient(
        credentials=credentials)

    return bq_client, bqstorageclient