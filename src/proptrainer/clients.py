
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
