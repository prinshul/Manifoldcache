import pandas as pd
from pymatgen.core.structure import Structure
from pyxtal import pyxtal
import json
import argparse
from tqdm import tqdm
import os

def extract_queries(csv_path, num_samples, out_path):
    print(f"Reading first {num_samples} rows from {csv_path}...")
    df = pd.read_csv(csv_path, nrows=num_samples)
    queries = []
    
    for i, row in tqdm(df.iterrows(), total=len(df)):
        cif_str = row['cif']
        struct = Structure.from_str(cif_str, fmt='cif')
        
        c = pyxtal()
        try:
            c.from_seed(struct, tol=0.01)
        except Exception:
            try:
                c.from_seed(struct, tol=0.0001)
            except Exception as e:
                print(f"Skipping row {i} due to pyxtal error: {e}")
                continue
        
        spacegroup_number = c.group.number
        wyckoff_letters = []
        atom_types = []
        
        for site in c.atom_sites:
             wyckoff_letters.append(f"{site.wp.multiplicity}{site.wp.letter}")
             atom_types.append(site.specie)
        
        queries.append({
            "spacegroup_number": spacegroup_number,
            "wyckoff_letters": wyckoff_letters,
            "atom_types": atom_types
        })
        
    with open(out_path, 'w') as f:
        json.dump(queries, f, indent=4)
        
    print(f"\nSaved {len(queries)} queries to {out_path}")
    print("\nYou can now run DiffCSP-PP with these queries:")
    print(f"python scripts/sample.py --model_path <your_model_path> --save_path <your_save_path> --json_file {out_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Extract spacegroup, wyckoff letters and atom types from a DiffCSP CSV to a JSON file.")
    parser.add_argument('--csv_path', default='data/mp_20/test.csv', help='Path to the dataset csv file (e.g., data/mp_20/test.csv)')
    parser.add_argument('--num_samples', default=50, type=int, help='Number of types/structures to extract')
    parser.add_argument('--out_path', default='queries.json', help='Output JSON file path')
    args = parser.parse_args()
    
    # Check if file exists relative to cwd
    if not os.path.exists(args.csv_path):
        print(f"Error: Could not find {args.csv_path}.")
        print("Please ensure you're running from the root repository directly.")
        exit(1)
        
    extract_queries(args.csv_path, args.num_samples, args.out_path)

