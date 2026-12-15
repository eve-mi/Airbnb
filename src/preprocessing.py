import pandas as pd
import json
from pathlib import Path
from sklearn.preprocessing import LabelEncoder


def preprocessing_LR(raw: pd.DataFrame) -> pd.DataFrame:

    # copy the dataframe so that the original doesn't change
    df = raw.copy()

    #the rows without any price don't have any availability so they're not available, 
    #we shouldn't consider them (and not replace the values bc they are missing for a reason)
    df = df.dropna(subset=['price'], ignore_index =True)

    #remove price related columns from the dataset since could leak price info
    df = df.drop(columns=['price_quote_checkin_date', 'price_quote_checkout_date', 'price_quote_price_per_night', 'price_quote_total_price', 'price_quote_raw', 'estimated_revenue_l365d'])

    #replace the missing values
    #for columns with description/text, replace by 'unknown
    df['source'] = df['source'].fillna('unknown')
    df['host_about'] = df['host_about'].fillna('unknown')
    df['license'] = df['license'].fillna('unknown')
    df['description'] = df['description'].fillna('unknown')
    df['host_location'] = df['host_location'].fillna('unknown')
    #use median if numeric and missing less than 10%
    for col in df.select_dtypes(include=['number']).columns:
        if df[col].isna().sum() < len(df) * 0.1:
            df[col] = df[col].fillna(df[col].median())
    #for reviews_per_month, replace by 0 if missing bc if reviews_per_month is missing, it alsways means n° of reviews is 0
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)

    return df


def preprocessing_Cluster(raw: pd.DataFrame) -> pd.DataFrame:

    # copy the dataframe so that the original doesn't change
    df = raw.copy()



    #replace the missing values
    #for columns with description/text, replace by 'unknown
    df['source'] = df['source'].fillna('unknown')
    df['host_about'] = df['host_about'].fillna('unknown')
    df['license'] = df['license'].fillna('unknown')
    df['description'] = df['description'].fillna('unknown')
    df['host_location'] = df['host_location'].fillna('unknown')
    #use median if numeric and missing less than 10%
    for col in df.select_dtypes(include=['number']).columns:
        if df[col].isna().sum() < len(df) * 0.1:
            df[col] = df[col].fillna(df[col].median())
    #for reviews_per_month, replace by 0 if missing bc if reviews_per_month is missing, it alsways means n° of reviews is 0
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
    #for license_type, create a new column based on the license
    df['license_type'] = 'numeric_or_other'
    df.loc[df['license'].str.contains('mobility lease', case=False, na=False),'license_type'] = 'mobility_lease_only'
    df.loc[df['license'].str.contains('hotel-type', case=False, na=False),'license_type'] = 'hotel_type_exempt'


    return df