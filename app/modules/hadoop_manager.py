import os
try:
    from hdfs import InsecureClient
except ImportError:
    InsecureClient = None


class HadoopManager:
    def __init__(self, config):
        self.config = config
        self.host = config.get('HADOOP_HOST', 'localhost')
        self.port = config.get('HADOOP_WEBHDFS_PORT', 50070)
        self.client = None
        
        if InsecureClient:
            try:
                self.client = InsecureClient(
                    f'http://{self.host}:{self.port}',
                    user='hadoop'
                )
            except Exception as e:
                print(f"Warning: Could not connect to Hadoop: {e}")
    
    def upload_file(self, local_path, hdfs_path):
        if self.client:
            try:
                self.client.upload(hdfs_path, local_path, overwrite=True)
                return True
            except Exception as e:
                raise Exception(f"Failed to upload file to HDFS: {e}")
        else:
            print(f"Warning: Hadoop client not available. File stored locally: {local_path}")
            return True
    
    def download_file(self, hdfs_path, local_path):
        if self.client:
            try:
                self.client.download(hdfs_path, local_path, overwrite=True)
                return True
            except Exception as e:
                raise Exception(f"Failed to download file from HDFS: {e}")
        else:
            print(f"Warning: Hadoop client not available.")
            return False
    
    def list_files(self, hdfs_path='/weather_data'):
        if self.client:
            try:
                return self.client.list(hdfs_path)
            except Exception as e:
                raise Exception(f"Failed to list files in HDFS: {e}")
        else:
            return []
    
    def delete_file(self, hdfs_path):
        if self.client:
            try:
                self.client.delete(hdfs_path, recursive=True)
                return True
            except Exception as e:
                raise Exception(f"Failed to delete file from HDFS: {e}")
        else:
            return False
    
    def file_exists(self, hdfs_path):
        if self.client:
            try:
                return self.client.status(hdfs_path, strict=False) is not None
            except Exception:
                return False
        else:
            return False
