import pandas as pd
import os


data_dir = "./"  


years = range(2025, 2026)
parts = ['A', 'B']

# Columns to extract (all in lowercase for matching)
columns_to_use = ['demand (mw)', 'local time at end of hour', 'hour number']

# Container for all data
merged_data = []

# Loop through each file and read
for year in years:
    for part in parts:
        filename = f"{year}{part}.csv"
        filepath = os.path.join(data_dir, filename)

        try:
            # Read the file
            df = pd.read_csv(filepath)
            df.columns = df.columns.str.lower()  # standardize column names to lowercase

            # Filter rows for AECI
            if 'balancing authority' not in df.columns:
                raise ValueError(f"'Balancing Authority' column not found in {filename}")
            df = df[df['balancing authority'].str.strip().str.upper() == 'CHPD']

            # Check if all required columns are present
            missing_cols = [col for col in columns_to_use if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing columns in {filename}: {missing_cols}")

            # Extract only the required columns
            df = df[columns_to_use]

            # Add year and part info for tracking
            df['year'] = year
            df['part'] = part

            merged_data.append(df)
            print(f" Loaded & filtered: {filename}")

        except Exception as e:
            print(f"Failed to load {filename}: {e}")

# Combine all data into one DataFrame
if merged_data:
    final_df = pd.concat(merged_data, ignore_index=True)

    # Save as CSV
    output_path = os.path.join(data_dir, "2025_CHPD.csv")
    final_df.to_csv(output_path, index=False)
    print(f"\n2025_CHPD.csv saved to: {output_path}")
else:
    print("\n No data was loaded.")
