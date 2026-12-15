import pandas as pd  

def load(path: str) -> pd.DataFrame:
    """
    Load the data from a csv file.
    returns a dataframe"""
    return pd.read_csv(path)