import pandas as pd
import json
from pathlib import Path

def clean(raw: pd.DataFrame) -> pd.DataFrame:

    # copy the dataframe so that the original doesn't change
    df = raw.copy()

    #remove the dollar sign in the price and ùake it type float
    df['price'] = pd.to_numeric(df['price'].str.replace(r'[$,]', '', regex=True),errors='coerce')    
    #the rows without any price don't have any availability so they're not available, 
    #we shouldn't consider them (and not replace the values bc they are missing for a reason)
    df = df.dropna(subset=['price'], ignore_index =True)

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
    df = df.drop(columns=['host_response_time', 'host_response_rate', 'host_acceptance_rate', 'host_thumbnail_url', 'host_neighbourhood', 'host_total_listings_count', 'neighbourhood_group_cleansed', 'calendar_updated', 'instant_bookable'])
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
    #find 20 most popular amenities
    top_amenities = df["amenities"].explode().value_counts()[:20].index
    #add columns for the top 20 amenities, with 1 if the listing has it and 0 if not
    temp_df = df["amenities"].apply(lambda x: pd.Series({'amenity_'+amenity: 1 if amenity in x else 0 for amenity in top_amenities}))
    df = pd.concat([df, temp_df], axis=1)

    # 4. shared bathrooms
    df['shared_bathrooms'] = df['bathrooms_text'].str.contains('shared', case=False, na=False)
    
    #5.2. recency review feature
    df['days_since_last_review'] = (df['last_scraped'] - df['last_review']).dt.days.astype('Int64')

    #8. remove price related columns from the dataset since could leak price info
    #df = df.drop(columns=['price_quote_checkin_date', 'price_quote_checkout_date', 'price_quote_price_per_night', 'price_quote_total_price', 'price_quote_raw', 'estimated_revenue_l365d'])

    #9. replace the missing values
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

    #6. remove implausible vales
    df = df[df['price'] > 10]#too low prices
    df = df[df['minimum_nights'] < df['maximum_nights']]#if minimum nights is higher than maximum nights, it's an error
    df =df[(df['license'] != 'mobility_lease_only') | (df['minimum_nights']<90)] #law in Lyon, mobility lease can't rent for more than 90 consecutive nights to same guests

    #7. merge
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    reviews = pd.read_csv(PROJECT_ROOT / 'data/reviews.csv.gz')
    df = add_review_features(df, reviews)


    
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

