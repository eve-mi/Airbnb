import pandas as pd
import json
from pathlib import Path

def clean(raw: pd.DataFrame) -> pd.DataFrame:

    # copy the dataframe so that the original doesn't change
    df = raw.copy()

    #remove the dollar sign in the price and ùake it type float
    df['price'] = pd.to_numeric(df['price'].str.replace(r'[$,]', '', regex=True),errors='coerce')    
    

    #5.1 Check column consistency (boolean, dates, int)
    #dates
    df['price_quote_checkin_date'] = pd.to_datetime(df['price_quote_checkin_date'])
    df['price_quote_checkout_date'] = pd.to_datetime(df['price_quote_checkout_date'])
    df['calendar_last_scraped'] = pd.to_datetime(df['calendar_last_scraped'])
    df['first_review'] = pd.to_datetime(df['first_review'])
    df['last_review'] = pd.to_datetime(df['last_review'])
    df['last_scraped'] = pd.to_datetime(df['last_scraped'])
    #booleans
    df['host_is_superhost'] = df['host_is_superhost'].map(lambda x: True if x=='t' else False)
    df['host_has_profile_pic'] = df['host_has_profile_pic'].map(lambda x: True if x=='t' else False)
    df['host_identity_verified'] = df['host_identity_verified'].map(lambda x: True if x=='t' else False)
    df['has_availability'] = df['has_availability'].map(lambda x: True if x=='t' else False)

    # 2. Dealing with empty columns
    #drop the neughborhood_overview col bc there are no equivalence
    df = df.drop(columns=['neighborhood_overview'])
    df['host_since'] = df.apply(lambda row: row['last_scraped'] - pd.DateOffset(years=int(row['hosts_time_as_host_years']), months=int(row['hosts_time_as_host_months'])), axis=1).dt.to_period("M")
    # drop the col related to host reponse
    df = df.drop(columns=['host_response_time', 'host_response_rate', 'host_acceptance_rate', 'host_thumbnail_url', 'host_neighbourhood', 'neighbourhood_group_cleansed', 'calendar_updated', 'instant_bookable'])
    # host verified if identity is verified and they have a profile pic
    mask = df['host_identity_verified'] & df['host_has_profile_pic']
    df['host_verifications'] = mask
    #take the number of district 
    df['neighbourhood'] = pd.to_numeric(df['neighbourhood_cleansed'].str.extract(r'(\d+)')[0])
    #should we keep the half bathrroms?
    df['bathrooms'] = pd.to_numeric(df['bathrooms_text'].str.extract(r'(\d+(?:\.\d+)?)')[0])


    #3. amenities
    # extract the json data
    df['amenities'] = df['amenities'].fillna('[]').map(json.loads)
    #normalize amenities
    df['amenities'] = df['amenities'].map(lambda x: (pd.Series(x,dtype='string').str.replace(r'\s+', ' ').str.lower().str.strip().tolist()))
    #find 17 most popular amenities (where frequency is above 50%)
    top_amenities = df["amenities"].explode().value_counts()[:16].index
    #add columns for the top 17 amenities, with 1 if the listing has it and 0 if not
    temp_df = df["amenities"].apply(lambda x: pd.Series({'amenity_'+amenity: 1 if amenity in x else 0 for amenity in top_amenities}))
    df = pd.concat([df, temp_df], axis=1)

    # 4. shared bathrooms
    df['shared_bathrooms'] = df['bathrooms_text'].str.contains('shared', case=False, na=False)
    
    #5.2. recency review feature
    df['days_since_last_review'] = (df['last_scraped'] - df['last_review']).dt.days.astype('Int64')

    #6. remove implausible vales
    df = df[df['price'] > 10]#too low prices
    df = df[df['minimum_nights'] < df['maximum_nights']]#if minimum nights is higher than maximum nights, it's an error
    df =df[(df['license'] != 'mobility_lease_only') | (df['minimum_nights']<90)] #law in Lyon, mobility lease can't rent for more than 90 consecutive nights to same guests

    #7. merge
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    reviews = pd.read_csv(PROJECT_ROOT / 'data/reviews.csv.gz')
    df = add_review_features(df, reviews)
 
    #8. validation checks
    #ID should not be null and should be unique
    assert df['id'].notna().all()
    assert df['id'].is_unique

   #price should be numeric,not null and greater than 10
    assert pd.api.types.is_numeric_dtype(df['price'])
    assert df['price'].notna().all() 
    assert (df['price'] > 10).all() 

    #Minimum and max nights
    assert (df['minimum_nights'] > 0).all()
    assert (df['minimum_nights'] < df['maximum_nights']).all()

    # Check availability ranges
    assert df['availability_30'].between(0, 30).all()
    assert df['availability_60'].between(0, 60).all()
    assert df['availability_90'].between(0, 90).all()
    assert df['availability_365'].between(0, 365).all()

    #other data consistency
    mask = df['first_review'].notna() & df['last_review'].notna()
    assert (df.loc[mask, 'first_review'] <= df.loc[mask, 'last_review']).all()
    mask = df['last_review'].notna()
    assert (df.loc[mask, 'last_review'] <= df.loc[mask, 'last_scraped']).all()
    mask = df['last_review_from_reviews'].notna()
    assert (df.loc[mask, 'last_review_from_reviews'] <= df.loc[mask, 'last_scraped']).all()

    #review count not negative, recency not negative
    assert (df['number_of_reviews'] >= 0).all()
    assert (df['reviews_last_12_months'] >= 0).all()
    assert (df['days_since_last_review'].dropna() >= 0).all()
    assert (df['days_since_last_review_from_reviews'].dropna() >= 0).all()

    #neighbourhood numbers are between 1 & 9.Lyon has 9 arrondisements
    assert df['neighbourhood'].between(1, 9).all()
    #The number of bathrooms is non-negative
    assert (df['bathrooms'].dropna() >= 0).all()

    #check for valid boolean columns
        
    boolean_columns = [
        'host_is_superhost',
        'host_has_profile_pic',
        'host_identity_verified',
        'has_availability',
        'host_verifications',
        'shared_bathrooms'
    ]

    for col in boolean_columns:
        assert pd.api.types.is_bool_dtype(df[col]), f"Invalid boolean type: {col}"

    ## Check numerical data types
    numerical_columns = [
    'price',
    'minimum_nights',
    'maximum_nights',
    'bathrooms',
    'neighbourhood',
    'number_of_reviews',
    'reviews_per_month',
    'reviews_last_12_months',
    'days_since_last_review',
    'days_since_last_review_from_reviews',
    'availability_30',
    'availability_60',
    'availability_90',
    'availability_365'
    ]
    for col in numerical_columns:
        assert pd.api.types.is_numeric_dtype(df[col]), f"Invalid numerical type: {col}"

    # Amenity indicators
    amenity_columns = df.filter(like='amenity_').columns
    assert len(amenity_columns) == 20
    for col in amenity_columns:
        assert df[col].isin([0, 1]).all(), f"Invalid amenity values: {col}"
    
    ## Check datetime data types
    date_columns = [
    'price_quote_checkin_date',
    'price_quote_checkout_date',
    'calendar_last_scraped',
    'first_review',
    'last_review',
    'last_scraped',
    'last_review_from_reviews'
    ]
    for col in date_columns:
        assert pd.api.types.is_datetime64_any_dtype(df[col]), f"Invalid datetime type: {col}"

    #Check mobility lease listings
    mask = df['license'] == 'mobility_lease_only'
    assert (df.loc[mask, 'minimum_nights'] < 90).all()
    
    return df


def add_review_features(listings, reviews):

    rev = reviews[['listing_id', 'date']].copy()

    rev['date'] = pd.to_datetime(rev['date'], errors='coerce')

    # Join listing scrape dates to reviews
    rev = rev.merge(
        listings[['id', 'last_scraped']],
        left_on='listing_id',
        right_on='id',
        how='left'
    )

    # Reviews in the last 12 months
    recent = rev[
        (rev['date'] >= rev['last_scraped'] - pd.DateOffset(years=1)) &
        (rev['date'] <= rev['last_scraped'])
    ]

    recent_counts = recent.groupby('listing_id').size()

    # Last review date
    last_reviews = rev.groupby('listing_id')['date'].max()

    # Add features
    listings['reviews_last_12_months'] = (
        listings['id'].map(recent_counts).fillna(0)
    )

    listings['last_review_from_reviews'] = listings['id'].map(last_reviews)

    listings['days_since_last_review_from_reviews'] = (
        listings['last_scraped'] -
        listings['last_review_from_reviews']
    ).dt.days

    return listings

