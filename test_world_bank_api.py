import wbgapi as wb
import pandas as pd

# Define the indicators we want to fetch
# NY.GDP.PCAP.CD = GDP per capita (current US$)
# SP.DYN.LE00.IN = Life expectancy at birth, total (years)
# EN.POP.DNST = Population density (people per sq. km of land area)
indicators = {
    'NY.GDP.PCAP.CD': 'GDP per Capita',
    'SP.DYN.LE00.IN': 'Life Expectancy',
    'EN.POP.DNST': 'Population Density'
}

print("Fetching data from World Bank API...")
# Fetch data for the most recent available year (e.g., 2022)
df = wb.data.DataFrame(indicators.keys(), time=2022, labels=True)

# Rename columns for clarity based on our dictionary
df = df.rename(columns=indicators)

# Display the first few rows
print("\nSample Data:")
print(df.head())
print(f"\nTotal countries/regions fetched: {len(df)}")
